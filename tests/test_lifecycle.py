"""Plan state transitions as pure functions over PlanRecord: no AiiDA, no database."""

import pytest
from stubs import INVESTIGATION

from aiida_tasks import lifecycle
from aiida_tasks.models import ApprovalRecord, PlanSpec, ResolvedStep, StepSpec, TaskError
from aiida_tasks.plans import PlanRecord


def _step(index: int, fingerprint: str = "fp0") -> ResolvedStep:
    return ResolvedStep(
        index=index,
        task_id=f"stub.t{index}.v1",
        version=1,
        target="local",
        inputs={},
        fingerprint=fingerprint,
    )


def _proposal(*, steps: int = 2, supersedes: str | None = None) -> PlanRecord:
    spec = PlanSpec(
        investigation=INVESTIGATION,
        steps=[StepSpec(task_id=f"stub.t{i}.v1", version=1) for i in range(steps)],
        correlation_id="corr-1",
    )
    structures = {
        "0": {
            "source": {"mp_id": "mp-1"},
            "summary": {"formula": "Si8", "natoms": 8, "derivation": None},
            "node_uuid": None,
        }
    }
    return lifecycle.proposed(
        "plan_000000000001",
        correlation_id="corr-1",
        spec=spec,
        resolved=[_step(i) for i in range(steps)],
        structures=structures,
        taskset_hash="hash",
        supersedes=supersedes,
    )


def _ids(error: TaskError) -> set[str]:
    return {issue.code for issue in error.issues}


def test_proposed_plan_awaits_approval_with_a_slot_per_step():
    plan = _proposal(steps=3)
    assert plan.state == "awaiting_approval"
    assert plan.step_refs == [None, None, None]
    assert plan.approved_at is None
    assert plan.spec["steps"][0] == {
        "task_id": "stub.t0.v1",
        "version": 1,
        "inputs": {},
        "target": None,
        "note": None,
    }
    assert plan.resolved[1]["fingerprint"] == "fp0"


def test_only_an_unapproved_awaiting_plan_can_be_approved():
    plan = _proposal()
    lifecycle.check_approvable(plan)

    running = _proposal()
    running.state = "running"
    with pytest.raises(TaskError) as excinfo:
        lifecycle.check_approvable(running)
    assert _ids(excinfo.value) == {"conflict"}
    assert excinfo.value.status == 409

    approved = _proposal()
    approved.approved_at = "2026-11-10T10:00:00+00:00"
    with pytest.raises(TaskError):
        lifecycle.check_approvable(approved)


def test_fingerprint_issues_name_changed_and_unloaded_steps():
    plan = _proposal()
    assert lifecycle.fingerprint_issues(plan, {0: "fp0", 1: "fp0"}) == []

    issues = lifecycle.fingerprint_issues(plan, {0: "fp0", 1: "other"})
    assert [i.code for i in issues] == ["fingerprint_changed"]
    assert issues[0].field == "steps[1]"
    assert "changed since it was proposed" in issues[0].message

    missing = lifecycle.fingerprint_issues(plan, {0: None, 1: "fp0"})
    assert [i.field for i in missing] == ["steps[0]"]
    assert "no longer loaded" in missing[0].message


def test_approval_records_time_state_and_node_uuids():
    plan = _proposal()
    approval = ApprovalRecord(
        approval_uuid="a1",
        plan_id=plan.plan_id,
        approved_by="Ada",
        approved_via="cli",
        at="2026-11-10T10:00:00+00:00",
        steps=[0],
    )
    updates = lifecycle.approved_updates(
        plan, at="2026-11-10T10:00:00+00:00", node_uuids={"0": "n1"}, approval=approval
    )
    assert updates["approval_uuid"] == "a1"
    assert updates["approved_by"] == "Ada"
    assert updates["state"] == "running"
    assert updates["approved_at"] == "2026-11-10T10:00:00+00:00"
    assert updates["structures"]["0"]["node_uuid"] == "n1"
    assert plan.structures["0"]["node_uuid"] is None


def test_structure_node_is_recorded_for_one_step_later():
    plan = _proposal()
    plan.structures["1"] = {
        "source": {"step": 0, "output": "structure"},
        "summary": None,
        "node_uuid": None,
    }
    updates = lifecycle.structure_node_updates(plan, 1, "node-9")
    assert updates["structures"]["1"]["node_uuid"] == "node-9"
    assert updates["structures"]["0"] == plan.structures["0"]


def test_supersession_needs_an_existing_plan_that_is_not_live():
    with pytest.raises(TaskError) as missing:
        lifecycle.check_supersedable("plan_gone", None, live=False)
    assert _ids(missing.value) == {"unknown_plan"}
    assert missing.value.status == 409

    old = _proposal()
    with pytest.raises(TaskError) as live:
        lifecycle.check_supersedable("plan_000000000001", old, live=True)
    assert _ids(live.value) == {"conflict"}

    lifecycle.check_supersedable("plan_000000000001", old, live=False)
    assert lifecycle.superseded_updates("plan_new") == {
        "state": "superseded",
        "superseded_by": "plan_new",
    }


def test_derived_state_follows_stop_pause_and_approval():
    plan = _proposal()
    assert lifecycle.derived_state(plan, ["created", "created"]) == "awaiting_approval"

    plan.approved_at = "2026-11-10T10:00:00+00:00"
    assert lifecycle.derived_state(plan, ["running", "created"]) == "running"

    plan.pause_reason = "step 0 flags are false"
    assert lifecycle.derived_state(plan, ["finished", "created"]) == "paused"

    plan.pause_reason = None
    plan.stop_requested = True
    assert lifecycle.derived_state(plan, ["running", "created"]) == "stopped"


def test_pause_and_resume_updates():
    plan = _proposal()
    assert lifecycle.paused_updates("step 0 flags are false", "flags") == {
        "pause_reason": "step 0 flags are false",
        "pause_code": "flags",
    }
    plan.approved_flags_overridden = [{"step": 0, "flag": "a"}]
    resumed = lifecycle.resumed_updates(plan, 1, ["b"])
    assert resumed == {
        "approved_flags_overridden": [
            {"step": 0, "flag": "a"},
            {"step": 1, "flag": "b"},
        ],
        "pause_reason": None,
        "pause_code": None,
    }


def test_continue_needs_a_pause_and_a_submitted_step():
    plan = _proposal()
    with pytest.raises(TaskError) as not_paused:
        lifecycle.check_continuable(plan, "running")
    assert _ids(not_paused.value) == {"conflict"}

    with pytest.raises(TaskError) as nothing_submitted:
        lifecycle.check_continuable(plan, "paused")
    assert "no submitted step" in nothing_submitted.value.issues[0].message

    plan.step_refs = ["uuid-0", None]
    lifecycle.check_continuable(plan, "paused")
    assert lifecycle.last_submitted(plan) == 0


def test_overrides_must_match_the_false_flags_exactly():
    with pytest.raises(TaskError) as unknown:
        lifecycle.check_overrides(["a"], ["a", "zz"], 0)
    assert unknown.value.status == 422
    assert unknown.value.issues[0].code == "flag_not_overridable"

    with pytest.raises(TaskError) as missing:
        lifecycle.check_overrides(["a", "b"], ["a"], 0)
    assert missing.value.status == 409
    assert missing.value.issues[0].code == "flags_not_overridden"

    lifecycle.check_overrides(["a", "b"], ["b", "a"], 0)


def test_blocking_flags_skip_flags_already_overridden_for_that_step():
    plan = _proposal()
    plan.approved_flags_overridden = [{"step": 0, "flag": "a"}]
    flags = {"a": False, "b": False, "c": True, "d": None}
    assert lifecycle.blocking_flags(plan, 0, flags) == ["b"]
    assert lifecycle.blocking_flags(plan, 1, flags) == ["a", "b"]


def test_step_verdicts():
    assert lifecycle.step_verdict(0, "running", None, None, []) == ("wait", None)
    assert lifecycle.step_verdict(0, "needs_attention", None, None, []) == (
        "pause",
        "step 0 needs attention: its process is paused",
    )
    assert lifecycle.step_verdict(1, "killed", None, None, []) == ("fail", "step 1 killed")
    assert lifecycle.step_verdict(0, "failed", "failed", 5, []) == (
        "fail",
        "step 0 failed with exit code 5",
    )
    verdict, reason = lifecycle.step_verdict(0, "failed", "partial", 301, ["flag"])
    assert verdict == "pause" and "exit 301" in reason and "['flag']" in reason
    assert lifecycle.step_verdict(0, "finished", "finished", 0, ["flag"]) == (
        "pause",
        "step 0 flags are false: ['flag']",
    )
    assert lifecycle.step_verdict(0, "finished", "finished", 0, []) == ("pass", None)


def test_a_partial_outcome_pauses_until_it_is_overridden():
    plan = _proposal()
    blocking = lifecycle.blocking_flags(plan, 0, {"a": True}, "partial")
    assert blocking == [lifecycle.PARTIAL_FLAG]
    verdict, reason = lifecycle.step_verdict(0, "failed", "partial", 301, blocking)
    assert verdict == "pause"
    assert "partial failure (exit 301)" in reason and "['partial_outcome']" in reason

    plan.approved_flags_overridden = [{"step": 0, "flag": lifecycle.PARTIAL_FLAG}]
    blocking = lifecycle.blocking_flags(plan, 0, {"a": True}, "partial")
    assert blocking == []
    assert lifecycle.step_verdict(0, "failed", "partial", 301, blocking) == ("pass", None)
    assert lifecycle.effective_state("failed", "partial", blocking) == "finished"


def test_a_partial_outcome_and_a_false_flag_block_until_both_are_overridden():
    plan = _proposal()
    assert lifecycle.blocking_flags(plan, 0, {"a": False}, "partial") == [
        lifecycle.PARTIAL_FLAG,
        "a",
    ]
    plan.approved_flags_overridden = [{"step": 0, "flag": lifecycle.PARTIAL_FLAG}]
    assert lifecycle.blocking_flags(plan, 0, {"a": False}, "partial") == ["a"]


def test_effective_state_counts_an_overridden_partial_failure_as_finished():
    assert lifecycle.effective_state("failed", "partial", []) == "finished"
    assert lifecycle.effective_state("failed", "partial", ["flag"]) == "failed"
    assert lifecycle.effective_state("failed", "failed", []) == "failed"
    assert lifecycle.effective_state("finished", "finished", []) == "finished"


def test_advance_stops_at_stop_request_approval_and_pause():
    plan = _proposal()
    assert not lifecycle.advanceable(plan)
    plan.approved_at = "2026-11-10T10:00:00+00:00"
    plan.state = "running"
    assert lifecycle.advanceable(plan)
    plan.pause_reason = "paused"
    assert not lifecycle.advanceable(plan)
    plan.pause_reason = None
    plan.stop_requested = True
    assert not lifecycle.advanceable(plan)


def test_stop_is_refused_for_finished_failed_and_superseded_plans():
    plan = _proposal()
    with pytest.raises(TaskError):
        lifecycle.check_stoppable(plan, "finished")
    with pytest.raises(TaskError):
        lifecycle.check_stoppable(plan, "failed")
    plan.state = "superseded"
    with pytest.raises(TaskError) as excinfo:
        lifecycle.check_stoppable(plan, "running")
    assert "already superseded" in excinfo.value.issues[0].message
    lifecycle.check_stoppable(_proposal(), "running")
    assert lifecycle.stop_updates() == {"stop_requested": True}
