"""Reconciler: per-plan isolation, delayed reporting while the daemon is down, revival, loop."""

from __future__ import annotations

import threading
import time

import pytest
from core_stubs import MakeTask, build_core, close_harness, si_cubic

from aiida_tasks.models import PlanSpec, StepSpec
from aiida_tasks.reconciler import Reconciler

MP = {"mp-1": si_cubic()}


@pytest.fixture
def harness_factory(aiida_profile, tmp_path, monkeypatch):
    made = []

    def factory(**kwargs):
        harness = build_core(tmp_path, monkeypatch, [MakeTask], mp=MP, **kwargs)
        made.append(harness)
        return harness

    yield factory
    for harness in made:
        close_harness(harness)


def _approved_plan(harness):
    proposed = harness.core.propose_run(
        PlanSpec(steps=[StepSpec(task_id="stub.make.v1", inputs={"structure": {"mp_id": "mp-1"}})])
    )
    harness.core.approve(proposed.plan_id)
    return proposed.plan_id


def test_daemon_down_reports_processes_as_delayed(harness_factory):
    harness = harness_factory(settings_overrides={"daemon_check": True}, daemon_probe=lambda: False)
    plan_id = _approved_plan(harness)

    summary = harness.core.reconcile()
    assert summary["daemon_running"] is False
    assert summary["delayed"] == [plan_id]
    assert summary["revived"] == []
    assert harness.core.check(plan_id).delayed is True


def test_daemon_check_disabled_reports_nothing_delayed(harness_factory):
    harness = harness_factory(daemon_probe=lambda: False)
    _approved_plan(harness)

    summary = harness.core.reconcile()
    assert summary["daemon_running"] is None
    assert summary["delayed"] == []


def test_old_processes_are_revived_only_while_the_daemon_runs(harness_factory):
    running = {"value": False}
    revived: list[list[str]] = []

    harness = harness_factory(
        settings_overrides={"daemon_check": True}, daemon_probe=lambda: running["value"]
    )
    plan_id = _approved_plan(harness)
    harness.core.reconciler = Reconciler(
        harness.core,
        reviver=lambda nodes: revived.append([n.uuid for n in nodes]),
        revive_after_seconds=0,
    )

    harness.core.reconcile()
    assert revived == []

    running["value"] = True
    summary = harness.core.reconcile()
    assert revived == [[harness.submitter.calls[0].uuid]]
    assert summary["revived"] == [harness.submitter.calls[0].uuid]
    assert harness.core.store.get(plan_id).state == "running"


def test_fresh_processes_are_not_revived(harness_factory):
    revived = []
    harness = harness_factory(settings_overrides={"daemon_check": True}, daemon_probe=lambda: True)
    _approved_plan(harness)
    harness.core.reconciler = Reconciler(
        harness.core, reviver=lambda nodes: revived.append(nodes), revive_after_seconds=3600
    )
    assert harness.core.reconcile()["revived"] == []
    assert revived == []


def test_a_failing_plan_does_not_stop_the_others(harness_factory, monkeypatch):
    harness = harness_factory()
    broken = _approved_plan(harness)
    healthy = _approved_plan(harness)

    original = harness.core._advance

    def advance(plan_id):
        if plan_id == broken:
            raise RuntimeError("corrupt plan row")
        return original(plan_id)

    monkeypatch.setattr(harness.core, "_advance", advance)
    summary = harness.core.reconcile()

    assert summary["errors"] == {broken: "corrupt plan row"}
    assert healthy in summary["advanced"]


def test_background_loop_calls_reconcile_and_survives_errors(harness_factory):
    harness = harness_factory()
    calls = []

    def flaky_reconcile():
        calls.append(time.monotonic())
        if len(calls) == 1:
            raise RuntimeError("first pass fails")
        return {}

    harness.core.reconcile = flaky_reconcile
    reconciler = Reconciler(harness.core, interval_seconds=0.01)
    reconciler.start()
    try:
        deadline = time.monotonic() + 10
        while len(calls) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        reconciler.stop()
    assert len(calls) >= 3
    assert reconciler._thread is None


def test_reconcile_on_the_core_uses_the_worker_thread(harness_factory):
    harness = harness_factory()
    _approved_plan(harness)
    threads = []
    original = harness.core.reconciler._reconcile

    def record():
        threads.append(threading.current_thread().name)
        return original()

    harness.core.reconciler._reconcile = record
    harness.core.reconcile()
    assert threads == ["aiida-worker"]
