"""Observation: `state_changed` is recorded once per transition; the events feed pages."""

from __future__ import annotations

import pytest
from aiida import orm
from stubs import INVESTIGATION, NoopTask, build_execution_harness, close_harness, finish

from aiida_tasks.models import PlanSpec, StepSpec, TaskError


@pytest.fixture
def harness_factory(aiida_profile, tmp_path):
    made = []

    def factory(**kwargs):
        subdir = tmp_path / f"obs{len(made)}"
        subdir.mkdir()
        harness = build_execution_harness(subdir, [NoopTask], **kwargs)
        made.append(harness)
        return harness

    yield factory
    for harness in made:
        close_harness(harness)


def two_step_plan(harness) -> str:
    return harness.api.propose_run(
        PlanSpec(
            investigation=INVESTIGATION,
            steps=[
                StepSpec(task_id="stub.noop.v1", version=1, inputs={"value": 1}),
                StepSpec(
                    task_id="stub.noop.v1",
                    version=1,
                    inputs={"value": 2, "reference": {"step": 0, "output": "result"}},
                ),
            ],
        )
    ).plan_id


def one_step_plan(harness) -> str:
    return harness.api.propose_run(
        PlanSpec(
            investigation=INVESTIGATION,
            steps=[StepSpec(task_id="stub.noop.v1", version=1, inputs={"value": 1})],
        )
    ).plan_id


def finish_step(harness, plan_id: str, index: int, *, exit_status=0, flag_ok=True, result=False):
    uuid = harness.plans.get(plan_id).step_refs[index]

    def go():
        outputs = {"result": orm.Int(2)} if result else {}
        finish(orm.load_node(uuid=uuid), exit_status=exit_status, flag_ok=flag_ok, outputs=outputs)

    harness.run(go)


def state_changes(harness, plan_id: str) -> list[dict]:
    """The transitions without their next_actions, which have a test of their own."""
    return [
        {k: v for k, v in e["detail"].items() if k != "next_actions"}
        for e in harness.plans.events(plan_id)
        if e["kind"] == "state_changed"
    ]


def test_proposal_records_no_change_and_approval_records_the_running_transition(harness_factory):
    harness = harness_factory()
    plan_id = two_step_plan(harness)

    assert harness.plans.get(plan_id).observed == {
        "state": "awaiting_approval",
        "steps": ["created", "created"],
        "delayed": False,
        "pause_code": None,
    }
    assert state_changes(harness, plan_id) == []

    harness.api.approve(plan_id)

    assert state_changes(harness, plan_id) == [
        {
            "from": "awaiting_approval",
            "to": "running",
            "steps": [{"index": 0, "from": "created", "to": "waiting"}],
            "delayed": False,
            "pause_code": None,
        }
    ]


def test_each_step_and_plan_transition_is_recorded_once_across_reconciles(harness_factory):
    harness = harness_factory()
    plan_id = two_step_plan(harness)
    harness.api.approve(plan_id)

    finish_step(harness, plan_id, 0, result=True)
    harness.api.reconcile()
    harness.api.reconcile()
    changes = state_changes(harness, plan_id)
    assert len(changes) == 2
    assert changes[1]["from"] == changes[1]["to"] == "running"
    assert changes[1]["steps"] == [
        {"index": 0, "from": "waiting", "to": "finished"},
        {"index": 1, "from": "created", "to": "waiting"},
    ]

    finish_step(harness, plan_id, 1)
    harness.api.reconcile()
    harness.api.reconcile()
    changes = state_changes(harness, plan_id)
    assert len(changes) == 3
    assert changes[2] == {
        "from": "running",
        "to": "finished",
        "steps": [{"index": 1, "from": "waiting", "to": "finished"}],
        "delayed": False,
        "pause_code": None,
    }


def test_a_finished_plan_is_no_longer_observed(harness_factory, monkeypatch):
    harness = harness_factory()
    plan_id = one_step_plan(harness)
    harness.api.approve(plan_id)
    finish_step(harness, plan_id, 0)
    harness.api.reconcile()
    events_at_finish = harness.plans.events(plan_id)

    observed: list[str] = []
    original = harness.execution.observe

    def spy(pid: str) -> None:
        observed.append(pid)
        original(pid)

    monkeypatch.setattr(harness.execution, "observe", spy)
    harness.api.reconcile()
    harness.api.reconcile()

    assert observed == []
    assert harness.plans.events(plan_id) == events_at_finish
    assert harness.plans.get(plan_id).state == "finished"


def test_a_failed_step_is_recorded_as_the_plan_failing(harness_factory):
    harness = harness_factory()
    plan_id = two_step_plan(harness)
    harness.api.approve(plan_id)
    finish_step(harness, plan_id, 0, exit_status=1)

    harness.api.reconcile()

    assert state_changes(harness, plan_id)[-1] == {
        "from": "running",
        "to": "failed",
        "steps": [{"index": 0, "from": "waiting", "to": "failed"}],
        "delayed": False,
        "pause_code": None,
    }


def test_a_pause_and_its_continuation_are_recorded(harness_factory):
    harness = harness_factory()
    plan_id = two_step_plan(harness)
    harness.api.approve(plan_id)
    finish_step(harness, plan_id, 0, flag_ok=False, result=True)

    harness.api.reconcile()
    harness.api.reconcile()
    paused = state_changes(harness, plan_id)[-1]
    assert paused == {
        "from": "running",
        "to": "paused",
        "steps": [{"index": 0, "from": "waiting", "to": "finished"}],
        "delayed": False,
        "pause_code": "flags",
    }

    harness.api.continue_(plan_id, ["value_ok"])

    assert state_changes(harness, plan_id)[-1] == {
        "from": "paused",
        "to": "running",
        "steps": [{"index": 1, "from": "created", "to": "waiting"}],
        "delayed": False,
        "pause_code": None,
    }


def test_each_transition_carries_the_next_actions_of_its_new_state(harness_factory):
    harness = harness_factory()
    plan_id = two_step_plan(harness)
    harness.api.approve(plan_id)
    finish_step(harness, plan_id, 0, flag_ok=False, result=True)
    harness.api.reconcile()
    harness.api.reconcile()

    changes = [e["detail"] for e in harness.plans.events(plan_id) if e["kind"] == "state_changed"]
    assert [a["action"] for a in changes[-1]["next_actions"]] == [
        "check",
        "continue_",
        "propose_run",
        "stop",
    ]
    check = harness.api.check(plan_id)
    assert [a.action for a in check.next_actions] == [
        a["action"] for a in changes[-1]["next_actions"]
    ]


def test_stop_is_recorded_at_once(harness_factory):
    harness = harness_factory()
    plan_id = two_step_plan(harness)
    harness.api.approve(plan_id)

    harness.api.stop(plan_id)

    assert state_changes(harness, plan_id)[-1]["to"] == "stopped"


def test_a_daemon_outage_is_recorded_once_and_its_end_too(harness_factory):
    running = {"up": True}
    harness = harness_factory(
        settings_overrides={"daemon_check": True}, daemon_probe=lambda: running["up"]
    )
    plan_id = one_step_plan(harness)
    harness.api.approve(plan_id)

    running["up"] = False
    harness.api.reconcile()
    harness.api.reconcile()
    running["up"] = True
    harness.api.reconcile()

    changes = state_changes(harness, plan_id)
    assert [(c["from"], c["to"], c["delayed"]) for c in changes] == [
        ("awaiting_approval", "running", False),
        ("running", "running", True),
        ("running", "running", False),
    ]


def test_the_events_feed_pages_across_plans_and_per_plan(harness_factory):
    harness = harness_factory()
    first = two_step_plan(harness)
    harness.api.approve(first)
    second = one_step_plan(harness)
    harness.api.approve(second)

    page = harness.api.events(after=0, limit=2)
    assert len(page.events) == 2
    assert page.next_after == page.events[-1].seq
    rest = harness.api.events(after=page.next_after, limit=100)
    feed = page.events + rest.events
    assert [e.seq for e in feed] == sorted(e.seq for e in feed)
    assert {e.plan_id for e in feed} == {first, second}
    assert len(feed) == len(harness.plans.events_after())

    empty = harness.api.events(after=rest.next_after)
    assert empty.events == []
    assert empty.next_after == rest.next_after

    mine = harness.api.plan_events(second, after=0, limit=100)
    assert {e.plan_id for e in mine.events} == {second}
    assert mine.events[0].kind == "proposed"


def test_the_events_feed_rejects_bad_cursors_and_limits(harness_factory):
    harness = harness_factory()
    for call in (
        lambda: harness.api.events(after=-1),
        lambda: harness.api.events(limit=0),
        lambda: harness.api.plan_events(one_step_plan(harness), limit=10_000),
    ):
        with pytest.raises(TaskError) as excinfo:
            call()
        assert excinfo.value.status == 422


def test_plan_events_for_an_unknown_plan_is_404(harness_factory):
    harness = harness_factory()
    with pytest.raises(TaskError) as excinfo:
        harness.api.plan_events("plan_000000000000")
    assert excinfo.value.status == 404
    assert excinfo.value.issues[0].code == "unknown_plan"
