"""Pure plan state transitions over `PlanRecord`. No AiiDA imports.

Each function returns the field updates to pass to `PlanStore.update`, or raises `TaskError`
with model-correctable issues. Callers do the reads, the writes and any AiiDA work.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from aiida_tasks.models import (
    ApprovalRecord,
    Issue,
    PlanSpec,
    PlanState,
    ResolvedStep,
    TaskError,
)
from aiida_tasks.plans import PlanRecord
from aiida_tasks.status import derive_plan_state

Verdict = Literal["wait", "pause", "fail", "pass"]
SKIP_ADVANCE_STATES: tuple[PlanState, ...] = (
    "awaiting_approval",
    "finished",
    "failed",
    "stopped",
    "superseded",
)
# Kernel-owned pseudo flag: a step whose task classified its exit as `partial`.
PARTIAL_FLAG = "partial_outcome"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def proposed(
    plan_id: str,
    *,
    correlation_id: str,
    spec: PlanSpec,
    resolved: list[ResolvedStep],
    structures: dict[str, dict[str, Any]],
    taskset_hash: str,
    supersedes: str | None,
) -> PlanRecord:
    """A new plan awaiting approval, with one empty `step_refs` slot per step."""
    steps = len(spec.steps)
    return PlanRecord(
        plan_id=plan_id,
        state="awaiting_approval",
        correlation_id=correlation_id,
        investigation=spec.investigation,
        session_id=spec.session_id,
        spec=spec.model_dump(mode="json"),
        resolved=[r.model_dump(mode="json") for r in resolved],
        structures=structures,
        taskset_hash=taskset_hash,
        step_refs=[None] * steps,
        supersedes=supersedes,
        observed=observation("awaiting_approval", ["created"] * steps, False, None),
    )


def observation(
    state: str, step_states: list[str], delayed: bool, pause_code: str | None
) -> dict[str, Any]:
    """The derived state of a plan as the service last recorded it. Two observations that compare
    equal produce no event."""
    return {
        "state": state,
        "steps": list(step_states),
        "delayed": delayed,
        "pause_code": pause_code,
    }


def change_detail(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """The detail of a `state_changed` event: the plan state before and after, the steps whose
    state changed (with their index), and the delayed and pause_code values now."""
    steps = [
        {"index": index, "from": before, "to": after}
        for index, (before, after) in enumerate(zip(previous["steps"], current["steps"]))
        if before != after
    ]
    return {
        "from": previous["state"],
        "to": current["state"],
        "steps": steps,
        "delayed": current["delayed"],
        "pause_code": current["pause_code"],
    }


def check_approvable(plan: PlanRecord) -> None:
    if plan.state != "awaiting_approval" or plan.approved_at is not None:
        raise _conflict(
            f"plan {plan.plan_id} is {plan.state}; only awaiting_approval plans can be approved"
        )


def fingerprint_issues(plan: PlanRecord, current: dict[int, str | None]) -> list[Issue]:
    """One issue per step whose task fingerprint now differs from the proposal. `current` maps a
    step index to its present fingerprint, or None when the task is no longer loaded."""
    issues = []
    for step in plan.resolved:
        index = step["index"]
        now_fingerprint = current.get(index)
        if now_fingerprint == step["fingerprint"]:
            continue
        name = f"{step['task_id']} v{step['version']}"
        if now_fingerprint is None:
            message = f"step {index} ({name}) is no longer loaded"
        else:
            message = f"step {index} ({name}) changed since it was proposed"
        issues.append(
            Issue(
                code="fingerprint_changed",
                message=message,
                field=f"steps[{index}]",
                hint="propose_run again so the plan pins the current task",
            )
        )
    return issues


def check_supersedable(supersedes: str, old: PlanRecord | None, *, live: bool) -> None:
    if old is None:
        raise TaskError(
            [
                Issue(
                    code="unknown_plan",
                    message=f"no plan {supersedes!r} to supersede",
                    field="supersedes",
                )
            ],
            status=409,
        )
    if live:
        raise _conflict(
            f"plan {supersedes} still has running steps and cannot be superseded",
            hint="stop it first, or wait for it to finish",
        )


def approved_updates(
    plan: PlanRecord, *, at: str, node_uuids: dict[str, str], approval: ApprovalRecord
) -> dict[str, Any]:
    """Approval sets the time and state, records the uuids of the structures stored for it, and
    the approval node and the approver."""
    structures = {
        key: {**entry, "node_uuid": node_uuids.get(key, entry["node_uuid"])}
        for key, entry in plan.structures.items()
    }
    return {
        "state": "running",
        "approved_at": at,
        "structures": structures,
        "approval_uuid": approval.approval_uuid,
        "approved_by": approval.approved_by,
    }


def reapproved_updates(
    plan: PlanRecord, resolved: list[dict[str, Any]], approval: ApprovalRecord
) -> dict[str, Any]:
    """A re-approval replaces the resolved steps it covers and the current approval node and
    approver. The plan resumes."""
    return {
        "resolved": resolved,
        "approval_uuid": approval.approval_uuid,
        "approved_by": approval.approved_by,
        "pause_reason": None,
        "pause_code": None,
    }


def structure_node_updates(plan: PlanRecord, index: int, node_uuid: str) -> dict[str, Any]:
    """Record the stored structure of step `index`, once it exists (a StepRef at advance)."""
    key = str(index)
    structures = {**plan.structures, key: {**plan.structures[key], "node_uuid": node_uuid}}
    return {"structures": structures}


def superseded_updates(by: str) -> dict[str, Any]:
    return {"state": "superseded", "superseded_by": by}


def paused_updates(reason: str, code: str) -> dict[str, Any]:
    return {"pause_reason": reason, "pause_code": code}


def resumed_updates(plan: PlanRecord, index: int, flags: list[str]) -> dict[str, Any]:
    overridden = [*plan.approved_flags_overridden, *({"step": index, "flag": f} for f in flags)]
    return {"approved_flags_overridden": overridden, "pause_reason": None, "pause_code": None}


def stop_updates() -> dict[str, Any]:
    return {"stop_requested": True}


def derived_state(plan: PlanRecord, step_states: list[str]) -> str:
    return derive_plan_state(
        step_states,
        plan.stop_requested,
        paused=plan.pause_reason is not None,
        approved=plan.approved_at is not None,
    )


def check_continuable(plan: PlanRecord, state: str) -> None:
    """A paused plan can continue. Without a submitted step it can only when it paused because its
    first step differs from what was approved."""
    if state != "paused":
        raise _conflict(
            f"plan {plan.plan_id} is {state}, not paused",
            hint="continue only applies to a paused plan; check reports the pause reason",
        )
    if last_submitted(plan) is None and plan.pause_code != "differs":
        raise _conflict(f"plan {plan.plan_id} has no submitted step to continue from")


def check_stoppable(plan: PlanRecord, state: str) -> None:
    if state in ("finished", "failed") or plan.state == "superseded":
        shown = "superseded" if plan.state == "superseded" else state
        raise _conflict(f"plan {plan.plan_id} is already {shown}")


def check_overrides(blocking: list[str], requested: list[str], index: int) -> None:
    """Every requested flag must be a false flag of step `index`, and every false flag must be
    requested."""
    unknown = [f for f in requested if f not in blocking]
    if unknown:
        raise TaskError(
            [
                Issue(
                    code="flag_not_overridable",
                    message=f"{unknown} are not false flags of step {index} awaiting override",
                    field="override_flags",
                    hint=f"choose from {blocking}" if blocking else "send no override_flags",
                )
            ],
            status=422,
        )
    missing = [f for f in blocking if f not in requested]
    if missing:
        raise TaskError(
            [
                Issue(
                    code="flags_not_overridden",
                    message=f"step {index} has false flags {missing}; continuing needs them",
                    field="override_flags",
                    hint=f"call continue with override_flags={blocking}",
                )
            ],
            status=409,
        )


def blocking_flags(
    plan: PlanRecord,
    index: int,
    flags: dict[str, bool | None],
    outcome: str | None = None,
) -> list[str]:
    """Flags of step `index` that hold it back and that no earlier continue has overridden.

    A `partial` outcome is a flag too: `PARTIAL_FLAG` is listed first, so a partial success pauses
    the plan until it is overridden like any false flag.
    """
    names = [PARTIAL_FLAG] if outcome == "partial" else []
    names += [name for name, value in flags.items() if value is False]
    return [
        name
        for name in names
        if not any(e["step"] == index and e["flag"] == name for e in plan.approved_flags_overridden)
    ]


def last_submitted(plan: PlanRecord) -> int | None:
    return max((i for i, pid in enumerate(plan.step_refs) if pid), default=None)


def advanceable(plan: PlanRecord) -> bool:
    if plan.stop_requested or plan.approved_at is None or plan.pause_reason is not None:
        return False
    return plan.state not in SKIP_ADVANCE_STATES


def effective_state(raw: str, outcome: str | None, blocking: list[str]) -> str:
    """The step state the plan sees: a partial failure whose flags are all overridden counts as
    finished. `outcome` is the task's `classify` result for a terminated process."""
    if raw == "failed" and outcome == "partial" and not blocking:
        return "finished"
    return raw


def step_verdict(
    index: int,
    raw: str,
    outcome: str | None,
    exit_code: int | None,
    blocking: list[str],
) -> tuple[Verdict, str | None]:
    """What the plan does after step `index`: wait, pause, fail or pass on to the next step."""
    if raw in ("created", "waiting", "running"):
        return "wait", None
    if raw == "needs_attention":
        return "pause", f"step {index} needs attention: its process is paused"
    if raw in ("excepted", "killed"):
        return "fail", f"step {index} {raw}"
    if raw == "failed":
        if outcome != "partial":
            return "fail", f"step {index} failed with exit code {exit_code}"
        if blocking:
            return (
                "pause",
                f"step {index} finished with a partial failure (exit {exit_code}); "
                f"flags to override: {blocking}",
            )
        return "pass", None
    if blocking:
        return "pause", f"step {index} flags are false: {blocking}"
    return "pass", None


def _conflict(message: str, hint: str | None = None) -> TaskError:
    return TaskError([Issue(code="conflict", message=message, hint=hint)], status=409)
