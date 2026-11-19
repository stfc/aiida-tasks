"""Reconciler: per-plan isolation, delayed reporting while the daemon is down, revival, the loop."""

from __future__ import annotations

import threading
import time

import pytest
from stubs import INVESTIGATION, NoopTask, build_execution_harness, close_harness, si_cubic

from aiida_tasks.models import PlanSpec, StepSpec
from aiida_tasks.reconciler import Reconciler

MP = {"mp-1": si_cubic()}


@pytest.fixture
def harness_factory(aiida_profile, tmp_path):
    made = []

    def factory(**kwargs):
        subdir = tmp_path / f"rec{len(made)}"
        subdir.mkdir()
        kwargs.setdefault("mp", MP)
        harness = build_execution_harness(subdir, [NoopTask], **kwargs)
        made.append(harness)
        return harness

    yield factory
    for harness in made:
        close_harness(harness)


def _approved_plan(harness) -> str:
    proposed = harness.api.propose_run(
        PlanSpec(
            investigation=INVESTIGATION,
            steps=[StepSpec(task_id="stub.noop.v1", version=1, inputs={"value": 1})],
        )
    )
    harness.api.approve(proposed.plan_id)
    return proposed.plan_id


def test_daemon_down_reports_processes_as_delayed(harness_factory):
    harness = harness_factory(settings_overrides={"daemon_check": True}, daemon_probe=lambda: False)
    plan_id = _approved_plan(harness)

    summary = harness.api.reconcile()
    assert summary["daemon_running"] is False
    assert summary["delayed"] == [plan_id]
    assert summary["revived"] == []
    assert harness.api.check(plan_id).delayed is True


def test_daemon_check_disabled_reports_nothing_delayed(harness_factory):
    harness = harness_factory(daemon_probe=lambda: False)
    _approved_plan(harness)

    summary = harness.api.reconcile()
    assert summary["daemon_running"] is None
    assert summary["delayed"] == []


def test_old_processes_are_revived_only_while_the_daemon_runs(harness_factory):
    running = {"value": False}
    revived: list[list[str]] = []
    harness = harness_factory(
        settings_overrides={"daemon_check": True},
        daemon_probe=lambda: running["value"],
        reviver=lambda nodes: revived.append([n.uuid for n in nodes]),
        revive_after_s=0,
    )
    plan_id = _approved_plan(harness)

    harness.api.reconcile()
    assert revived == []

    running["value"] = True
    summary = harness.api.reconcile()
    assert revived == [[harness.submitter.calls[0].uuid]]
    assert summary["revived"] == [harness.submitter.calls[0].uuid]
    assert harness.plans.get(plan_id).state == "running"


def test_fresh_processes_are_not_revived(harness_factory):
    revived = []
    harness = harness_factory(
        settings_overrides={"daemon_check": True},
        daemon_probe=lambda: True,
        reviver=lambda nodes: revived.append(nodes),
        revive_after_s=3600,
    )
    _approved_plan(harness)

    assert harness.api.reconcile()["revived"] == []
    assert revived == []


def test_a_failing_plan_does_not_stop_the_others(harness_factory, monkeypatch):
    harness = harness_factory()
    broken = _approved_plan(harness)
    healthy = _approved_plan(harness)

    original = harness.execution.advance

    def advance(plan_id):
        if plan_id == broken:
            raise RuntimeError("corrupt plan row")
        return original(plan_id)

    monkeypatch.setattr(harness.execution, "advance", advance)
    summary = harness.api.reconcile()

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

    harness.api.reconcile = flaky_reconcile
    reconciler = Reconciler(harness.api, interval_seconds=0.01)
    reconciler.start()
    try:
        deadline = time.monotonic() + 10
        while len(calls) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        reconciler.stop()
    assert len(calls) >= 3
    assert reconciler._thread is None


def test_a_reconcile_pass_runs_on_the_worker_thread(harness_factory, monkeypatch):
    harness = harness_factory()
    _approved_plan(harness)
    threads = []
    original = harness.execution.advance

    def advance(plan_id):
        threads.append(threading.current_thread().name)
        return original(plan_id)

    monkeypatch.setattr(harness.execution, "advance", advance)
    Reconciler(harness.api).reconcile()
    assert threads == ["aiida-worker"]
