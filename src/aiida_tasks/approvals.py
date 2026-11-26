"""Approval evidence: the stored approval node, and the comparison that decides re-approval.

`store` writes an immutable `orm.Dict` for one approval of a plan (the first, or a re-approval of
the remaining steps) and adds it, with the structure nodes stored at approval, to the investigation
Group, so the structure of a step that never runs is archived with the investigation. It runs on
the worker thread. The Dict holds `plan_id`, `investigation`, `correlation_id`, `session_id`,
`workspace`, `spec` (the pinned PlanSpec), `steps` (the indices it covers), `resolved` (the
ResolvedStep of each covered step, with transport, computer, codes and options), `fingerprints`
(step index as a string -> task fingerprint), `taskset_hash`, `structure_nodes` (step index ->
uuid, for the structures stored at approval), `policy` and `policy_mode` (the operator policy as it
stood), `differences` (what the approver accepted in a re-approval, empty for a first approval),
`approved_by`, `approved_via`, `at` and `supersedes_approval`. The extras
`aiida_tasks_kind: "approval"`, `plan_id` and `investigation` find it, and `supersedes_approval`
names the approval a re-approval replaces. Processes point at it with their `approval` extra.

`differences` is the pure comparison of a step as it would run now with the step as approved.

`approval_decision` is the single gate that says whether a proposed plan needs a person. Phase 3
open mode adds its eligibility rule (`auto_approvable`) there; transports only read the outcome
(the proposal's state), never the policy mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aiida import orm

from aiida_tasks import investigations
from aiida_tasks.config import Settings
from aiida_tasks.investigations import KIND_EXTRA
from aiida_tasks.models import ApprovalRecord, ResolvedStep
from aiida_tasks.plans import PlanRecord
from aiida_tasks.policy import Policy

APPROVAL_KIND = "approval"


@dataclass(frozen=True)
class ApprovalDecision:
    """Whether a person must approve a plan, and why. `approved_via` is set when `required` is
    False: how the approval is recorded."""

    required: bool
    reason: str
    approved_via: str | None = None


def approval_decision(settings: Settings, plan: PlanRecord) -> ApprovalDecision:
    """The approval rule for `plan` under `settings`. `locked` mode always needs a person."""
    return ApprovalDecision(required=True, reason="locked_mode")


def store(
    settings: Settings,
    policy: Policy,
    plan: PlanRecord,
    *,
    covers: list[int],
    approved_by: str,
    approved_via: str,
    at: str,
    structure_nodes: dict[str, str] | None = None,
    supersedes: str | None = None,
    differences: list[dict[str, Any]] | None = None,
) -> ApprovalRecord:
    """Store the approval of steps `covers` of `plan`, as `plan.resolved` holds them, and add it,
    with the structure nodes stored for it, to the plan's investigation Group. Raises TaskError 404
    when the Group is missing; nothing is stored then."""
    group = investigations.get_group(plan.investigation)
    resolved = [plan.resolved[i] for i in covers]
    node = orm.Dict(
        {
            "plan_id": plan.plan_id,
            "investigation": plan.investigation,
            "correlation_id": plan.correlation_id,
            "session_id": plan.session_id,
            "workspace": settings.workspace,
            "spec": plan.spec,
            "steps": list(covers),
            "resolved": resolved,
            "fingerprints": {str(step["index"]): step["fingerprint"] for step in resolved},
            "taskset_hash": plan.taskset_hash,
            "structure_nodes": structure_nodes or {},
            "policy": policy.describe(),
            "policy_mode": settings.policy_mode,
            "differences": differences or [],
            "approved_by": approved_by,
            "approved_via": approved_via,
            "at": at,
            "supersedes_approval": supersedes,
        }
    )
    node.label = f"approval of plan {plan.plan_id}"
    node.store()
    extras: dict[str, Any] = {
        KIND_EXTRA: APPROVAL_KIND,
        "plan_id": plan.plan_id,
        "investigation": plan.investigation,
    }
    if supersedes is not None:
        extras["supersedes_approval"] = supersedes
    node.base.extras.set_many(extras)
    group.add_nodes([node, *(orm.load_node(uuid=u) for u in (structure_nodes or {}).values())])
    return ApprovalRecord(
        approval_uuid=node.uuid,
        plan_id=plan.plan_id,
        approved_by=approved_by,
        approved_via=approved_via,
        at=at,
        steps=list(covers),
        supersedes_approval=supersedes,
    )


def differences(
    approved: ResolvedStep,
    *,
    transport: str | None,
    computer: dict[str, str] | None,
    codes: dict[str, str],
    options: dict[str, dict[str, Any]],
    quantities: dict[str, float],
    limit_issues: list[Any],
) -> list[dict[str, Any]]:
    """What a step would do now that differs from `approved`, each as
    `{"field", "approved", "now"}`. Empty when nothing differs.

    - `transport`: the transport type of the target's computer differs.
    - `computer`: the computer (label and uuid) differs, as when it was re-created or the label
      now names another one.
    - `codes`: the code (uuid) of any role differs, or a role gained or lost its code.
    - `options`: the role -> scheduler options differ in any way.
    - `predicted.<name>`: a quantity named in the approved prediction is now larger. A smaller
      value, and a quantity the approved prediction did not have, are not differences.
    - `limit.<name>`: a policy limit on quantity `<name>` is exceeded now (`limit_issues` are the
      `limit_exceeded` issues of the policy check), whatever the approved value was.
    """
    found: list[dict[str, Any]] = []
    if transport != approved.transport:
        found.append({"field": "transport", "approved": approved.transport, "now": transport})
    if computer != approved.computer:
        found.append({"field": "computer", "approved": approved.computer, "now": computer})
    if codes != approved.codes:
        found.append({"field": "codes", "approved": approved.codes, "now": codes})
    if options != approved.options:
        found.append({"field": "options", "approved": approved.options, "now": options})
    before = approved.predicted.get("quantities", {})
    for name, value in quantities.items():
        if name in before and value > before[name]:
            found.append({"field": f"predicted.{name}", "approved": before[name], "now": value})
    for issue in limit_issues:
        found.append(
            {
                "field": f"limit.{issue.field}",
                "approved": before.get(issue.field),
                "now": quantities.get(issue.field),
            }
        )
    return found


def describe_differences(found: list[dict[str, Any]]) -> str:
    """One sentence per difference, for a pause reason."""
    return "; ".join(f"{d['field']} was {d['approved']!r}, now {d['now']!r}" for d in found)
