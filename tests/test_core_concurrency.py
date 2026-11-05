"""The per-target concurrency queue: steps wait for a free slot, FIFO by approval."""

from __future__ import annotations

import pytest
from aiida import orm
from core_stubs import POLICY, MakeTask, build_core, close_harness, finish, si_cubic

from aiida_tasks.models import PlanSpec, StepSpec
from aiida_tasks.policy import Policy

MP = {"mp-1": si_cubic()}
ONE_LOCAL_SLOT = {**POLICY, "concurrency": {"local": 1}}


@pytest.fixture
def harness_factory(aiida_profile, tmp_path, monkeypatch):
    made = []

    def factory(policy=ONE_LOCAL_SLOT):
        harness = build_core(tmp_path, monkeypatch, [MakeTask], mp=MP, policy=policy)
        made.append(harness)
        return harness

    yield factory
    for harness in made:
        close_harness(harness)


def one_step() -> PlanSpec:
    return PlanSpec(
        steps=[StepSpec(task_id="stub.make.v1", inputs={"structure": {"mp_id": "mp-1"}})]
    )


def propose_and_approve(harness, n: int = 1):
    responses = []
    for _ in range(n):
        plan = harness.core.propose_run(one_step())
        responses.append(harness.core.approve(plan.plan_id))
    return responses


def finish_uuid(harness, uuid: str) -> None:
    harness.run(lambda: finish(orm.load_node(uuid=uuid)))


def step_pid(harness, plan_id: str) -> str:
    return harness.core.store.get(plan_id).step_pids[0]


def kinds(harness, plan_id: str) -> list[str]:
    return [e["kind"] for e in harness.core.store.events(plan_id)]


def test_second_plan_on_a_busy_local_slot_is_queued_not_submitted(harness_factory):
    harness = harness_factory()
    first, second = propose_and_approve(harness, 2)

    assert first.queued is False
    assert first.steps[0].state == "waiting"
    assert second.state == "running"
    assert second.steps[0].state == "created"
    assert second.steps[0].process_uuid is None
    assert second.queued is True
    assert second.queued_reason == (
        "waiting for a free local compute slot (1/1 busy); 0 plan(s) ahead"
    )
    assert second.pause_reason is None
    assert len(harness.submitter.calls) == 1


def test_queued_step_is_submitted_once_after_the_slot_frees(harness_factory):
    harness = harness_factory()
    first, second = propose_and_approve(harness, 2)
    finish_uuid(harness, step_pid(harness, first.plan_id))

    summary = harness.core.reconcile()
    assert summary["errors"] == {}
    assert len(harness.submitter.calls) == 2
    assert harness.submitter.calls[1].extras["plan_id"] == second.plan_id

    harness.core.reconcile()
    harness.core.advance(second.plan_id)
    assert len(harness.submitter.calls) == 2
    after = harness.core.check(second.plan_id)
    assert after.queued is False
    assert after.steps[0].state == "waiting"


def test_queued_event_is_recorded_once_however_often_it_is_checked(harness_factory):
    harness = harness_factory()
    _, second = propose_and_approve(harness, 2)
    for _ in range(3):
        harness.core.check(second.plan_id)
        harness.core.reconcile()
    assert kinds(harness, second.plan_id).count("queued") == 1


def test_awaiting_approval_plan_does_not_hold_a_slot(harness_factory):
    harness = harness_factory()
    harness.core.propose_run(one_step())
    (only,) = propose_and_approve(harness, 1)
    assert only.queued is False
    assert len(harness.submitter.calls) == 1


def test_three_plans_run_in_approval_order(harness_factory):
    harness = harness_factory()
    first, second, third = propose_and_approve(harness, 3)
    assert third.queued_reason == (
        "waiting for a free local compute slot (1/1 busy); 1 plan(s) ahead"
    )

    finish_uuid(harness, step_pid(harness, first.plan_id))
    harness.core.reconcile()
    assert [c.extras["plan_id"] for c in harness.submitter.calls] == [
        first.plan_id,
        second.plan_id,
    ]
    assert harness.core.check(third.plan_id).queued is True

    finish_uuid(harness, step_pid(harness, second.plan_id))
    harness.core.reconcile()
    assert [c.extras["plan_id"] for c in harness.submitter.calls] == [
        first.plan_id,
        second.plan_id,
        third.plan_id,
    ]


def test_newer_plan_check_cannot_jump_a_queued_older_plan(harness_factory):
    harness = harness_factory()
    first, second, third = propose_and_approve(harness, 3)
    finish_uuid(harness, step_pid(harness, first.plan_id))

    response = harness.core.check(third.plan_id)
    assert response.queued is True
    assert response.queued_reason == (
        "waiting for a free local compute slot (0/1 busy); 1 plan(s) ahead"
    )
    assert len(harness.submitter.calls) == 1

    harness.core.check(second.plan_id)
    assert [c.extras["plan_id"] for c in harness.submitter.calls] == [
        first.plan_id,
        second.plan_id,
    ]


def test_limit_two_allows_two_active_steps(harness_factory):
    harness = harness_factory({**POLICY, "concurrency": {"local": 2}})
    first, second, third = propose_and_approve(harness, 3)
    assert [s.steps[0].state for s in (first, second)] == ["waiting", "waiting"]
    assert third.queued is True
    assert len(harness.submitter.calls) == 2


def test_unlimited_target_is_never_queued(harness_factory):
    harness = harness_factory({**POLICY, "concurrency": {"local": None}})
    responses = propose_and_approve(harness, 4)
    assert all(r.queued is False for r in responses)
    assert len(harness.submitter.calls) == 4


def test_stop_while_queued_kills_nothing_and_nothing_is_submitted(harness_factory):
    harness = harness_factory()
    first, second = propose_and_approve(harness, 2)

    stopped = harness.core.stop(second.plan_id)
    assert stopped.state == "stopped"
    assert stopped.queued is False
    assert harness.killed == []

    finish_uuid(harness, step_pid(harness, first.plan_id))
    harness.core.reconcile()
    assert len(harness.submitter.calls) == 1


def test_finished_plan_frees_its_slot_for_a_later_check(harness_factory):
    harness = harness_factory()
    first, second = propose_and_approve(harness, 2)
    finish_uuid(harness, step_pid(harness, first.plan_id))
    assert harness.core.check(first.plan_id).state == "finished"
    assert harness.core.check(second.plan_id).queued is False
    assert len(harness.submitter.calls) == 2


def test_policy_limits_default_and_explicit_values():
    absent = Policy.model_validate({"tasks": POLICY["tasks"]})
    assert absent.concurrency_limit("local") == 1
    assert absent.concurrency_limit("scarf") is None

    explicit = Policy.model_validate({"concurrency": {"local": 1, "scarf": 50}})
    assert explicit.concurrency_limit("scarf") == 50
    assert explicit.concurrency_limit("local") == 1
    assert explicit.describe()["concurrency"] == {"local": 1, "scarf": 50}


def test_policy_rejects_a_zero_limit():
    with pytest.raises(ValueError):
        Policy.model_validate({"concurrency": {"local": 0}})
