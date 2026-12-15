"""Submits, advances, pauses, stops and reconciles plan steps.

This is the only module that submits processes. Every method runs on the AiiDA worker thread: the
facade wraps the calls. A step is submitted only when its plan may advance, its task fingerprint is
the one approved, its target has a free slot (`max_concurrent`), and its inputs still pass the
policy against the real upstream outputs. The extras are set before the broker sees a process, so
a crash after submission is repaired by `_find_process` without a second submission. A submitted
process carries the stamps of `provenance.stamps`, and it, the environment node and the approval
node join the investigation Group. The process is recorded in the plan before it joins the
Group, and every advance repeats the join for the latest process, so a failed join pauses the plan
without orphaning or resubmitting the process.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

from aiida import orm
from aiida.common.links import LinkType
from aiida.engine.processes.control import kill_processes, revive_processes
from aiida.engine.utils import instantiate_process
from aiida.manage import manager
from pydantic import ValidationError

from aiida_tasks import approvals, guidance, investigations, lifecycle, provenance
from aiida_tasks.config import Settings, TargetConfig
from aiida_tasks.models import (
    ACTIVE_PLAN_STATES,
    APPROVED_VIA_HTTP,
    DEFAULT_APPROVER_NAME,
    ApprovalRecord,
    CheckResponse,
    Issue,
    NodeRef,
    PauseCode,
    PlanState,
    ResolvedStep,
    StepRef,
    StepSpec,
    StepStatus,
    TaskError,
)
from aiida_tasks.planning import evaluate_step, jsonable, prediction_from_json, validation_issues
from aiida_tasks.plans import PlanRecord, PlanStore
from aiida_tasks.policy import LIMIT_EXCEEDED, Policy
from aiida_tasks.provenance import TaskRecord
from aiida_tasks.registry import Registry
from aiida_tasks.results import Results
from aiida_tasks.status import LIVE_STATES, TERMINAL_STATES, derive_status
from aiida_tasks.structure import (
    derive_for,
    derived_node,
    resolve_node_structure,
    structure_from_node,
)
from aiida_tasks.targets import (
    code_records,
    computer_record,
    load_codes,
    load_computer,
    resolve_target,
    step_options,
)
from aiida_tasks.task import BuildContext, Prediction, StepContext, Task

log = logging.getLogger(__name__)

Submitter = Callable[[Any, dict[str, Any]], Any]
Killer = Callable[[list[Any]], None]

SLOT_HOLDING_STATES: tuple[PlanState, ...] = ("running", "paused", "stopped")
REVIVE_AFTER_S = 3600.0
DAEMON_HEARTBEAT_MAX_AGE_S = 120

PAUSE_FLAGS: PauseCode = "flags"
PAUSE_NEEDS_ATTENTION: PauseCode = "needs_attention"
PAUSE_FINGERPRINT: PauseCode = "fingerprint_changed"
PAUSE_BLOCKED: PauseCode = "step_blocked"
PAUSE_SUBMIT: PauseCode = "submit_failed"
PAUSE_DIFFERS: PauseCode = "differs"


def submit_with_extras(builder: Any, extras: dict[str, Any], runner: Any = None) -> Any:
    """Submit one process to the daemon with `extras` set before the broker sees it.

    Mirrors `aiida.engine.launch.submit`: instantiate, set extras on the node, save the
    checkpoint, close, then continue the process. Extras set here survive a crash after
    submission, so the reconciler can find the process.
    """
    runner = runner or manager.get_manager().get_runner()
    if runner.controller is None:
        raise RuntimeError("cannot submit: the profile has no process broker (core.rabbitmq)")
    process = instantiate_process(runner, builder)
    if not process.metadata.store_provenance:
        raise RuntimeError("cannot submit a process with store_provenance=False")
    process.node.base.extras.set_many(extras)
    runner.persister.save_checkpoint(process)
    process.close()
    runner.controller.continue_process(process.pid, nowait=False, no_reply=True)
    return process.node


def daemon_probe_for(settings: Settings) -> Callable[[], bool]:
    """The daemon probe: the heartbeat file when it is set, else the local daemon client."""
    if settings.daemon_heartbeat_file is None:
        return _local_daemon_probe
    return partial(heartbeat_fresh, settings.daemon_heartbeat_file)


def heartbeat_fresh(path: Path, max_age_s: float = DAEMON_HEARTBEAT_MAX_AGE_S) -> bool:
    """True when the heartbeat file exists and was modified less than `max_age_s` seconds ago."""
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return False
    return age < max_age_s


def _local_daemon_probe() -> bool:
    return bool(manager.get_manager().get_daemon_client().is_daemon_running)


@dataclass
class _Step:
    """One step as the plan sees it. `state` is the raw process state, except that a partial
    failure whose flags are all overridden counts as finished."""

    index: int
    task_id: str
    raw: str
    outcome: str | None
    state: str
    node: Any = None
    flags: dict[str, bool | None] = field(default_factory=dict)
    blocking: list[str] = field(default_factory=list)


class _Blocked(Exception):
    """A step cannot be submitted now. The plan pauses with `reason`."""

    def __init__(self, reason: str, issues: list[Issue] | None = None):
        super().__init__(reason)
        self.reason = reason
        self.issues = issues or []


class _Differs(Exception):
    """A step would run differently from what was approved. The plan pauses until an approver
    re-approves it. `found` is the list of `approvals.differences`."""

    def __init__(self, found: list[dict[str, Any]]):
        super().__init__(approvals.describe_differences(found))
        self.found = found


@dataclass
class _Evaluation:
    """A step as it would run now, with its references resolved: the loaded codes and referenced
    nodes, the stored structure, and what `approvals.differences` compares with the approval."""

    task: Task
    model: Any
    resolved: ResolvedStep
    target: TargetConfig
    codes: dict[str, Any]
    refs: dict[str, Any]
    struct_node: Any
    prediction: Prediction
    transport: str
    computer: dict[str, str]
    code_uuids: dict[str, str]
    options: dict[str, dict[str, Any]]
    limit_issues: list[Issue]


class Execution:
    """Run-time operations on plans. Construct once per service; call on the worker thread.

    `environment` is the record of `provenance.environment_record`, computed at service start. Its
    node is stored at the first submission; None stamps no environment.
    """

    def __init__(
        self,
        settings: Settings,
        registry: Registry,
        policy: Policy,
        plans: PlanStore,
        results: Results,
        *,
        submitter: Submitter | None = None,
        killer: Killer | None = None,
        daemon_probe: Callable[[], bool] | None = None,
        reviver: Callable[[list[Any]], None] | None = None,
        revive_after_s: float = REVIVE_AFTER_S,
        environment: dict[str, Any] | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.policy = policy
        self.plans = plans
        self.results = results
        self._submitter: Submitter = submitter or submit_with_extras
        self._killer: Killer = killer or kill_processes
        self._daemon_probe = daemon_probe or daemon_probe_for(settings)
        self._reviver = reviver or revive_processes
        self._revive_after_s = revive_after_s
        self._environment = environment
        self._environment_uuid: str | None = None

    @property
    def environment(self) -> dict[str, Any] | None:
        return self._environment

    @environment.setter
    def environment(self, record: dict[str, Any] | None) -> None:
        """Replace the environment record; its node is stored again at the next submission."""
        self._environment = record
        self._environment_uuid = None

    # ---- the Execution protocol (api.py) -----------------------------------------------

    def advance(self, plan_id: str) -> None:
        """Submit the next step when the latest one has passed, then observe the plan. Safe to
        call repeatedly."""
        self._advance_steps(plan_id)
        self.observe(plan_id)

    def check(self, plan_id: str) -> CheckResponse:
        """Report the plan as it stands. Read-only: nothing is submitted, recorded or stored."""
        return self._respond(plan_id)

    def observe(self, plan_id: str) -> None:
        """Store the plan's derived state and record one `state_changed` event when it differs from
        the last observation. Every operation that moves a plan calls it, and so does each
        reconcile pass, so a transition is recorded once whichever of them sees it first."""
        plan = self._plan(plan_id)
        steps = self._snapshot(plan)
        state = self._sync(plan_id, steps)
        current = lifecycle.observation(
            state, [s.state for s in steps], self._delayed(steps), plan.pause_code
        )
        if current == plan.observed:
            return
        if plan.observed is not None:
            detail = lifecycle.change_detail(plan.observed, current)
            queued = self._queued_reason(self._plan(plan_id), steps) is not None
            actions = guidance.next_actions(
                state, pause_code=plan.pause_code, delayed=current["delayed"], queued=queued
            )
            detail["next_actions"] = [action.model_dump(mode="json") for action in actions]
            self.plans.add_event(plan_id, "state_changed", detail)
        self.plans.update(plan_id, observed=current)

    def _advance_steps(self, plan_id: str) -> None:
        while True:
            plan = self._plan(plan_id)
            if not lifecycle.advanceable(plan):
                return
            last = lifecycle.last_submitted(plan)
            if last is not None:
                snap = self._snap(plan, last)
                if not self._attach(plan, snap.node):
                    self._sync(plan_id)
                    return
                verdict, reason = _verdict(snap)
                if verdict == "wait":
                    self._sync(plan_id)
                    return
                if verdict == "pause":
                    self._pause(plan_id, reason, _pause_code(snap.raw))
                    self._sync(plan_id)
                    return
                if verdict == "fail":
                    self.plans.add_event(plan_id, "step_failed", {"step": last, "reason": reason})
                    self._sync(plan_id)
                    return
            nxt = 0 if last is None else last + 1
            if nxt == len(plan.spec["steps"]):
                self._sync(plan_id)
                return
            found = self._find_process(plan_id, nxt)
            if found is not None:
                self._record_pid(plan_id, nxt, found, "recovered")
                continue
            if self._gate(plan, nxt):
                self._submit(plan, nxt)
            self._sync(plan_id)
            return

    def continue_(
        self,
        plan_id: str,
        override_flags: list[str] | None,
        approver_name: str = DEFAULT_APPROVER_NAME,
        approved_via: str = APPROVED_VIA_HTTP,
    ) -> CheckResponse:
        """Resume a paused plan. A pause with code `differs` is also a re-approval of the paused
        step: it is evaluated again, and only when its differences are still the ones the last
        `paused` event showed does a new approval node cover it (and the steps after it, as they
        were approved). Later steps keep their approved values, so each pauses again when due if it
        differs. Other pauses store no approval."""
        plan = self._plan(plan_id)
        steps = self._snapshot(plan)
        lifecycle.check_continuable(plan, self._derived(plan, steps))
        last = lifecycle.last_submitted(plan)
        requested = list(override_flags or [])
        flags_step = 0 if last is None else last
        blocking = steps[last].blocking if last is not None else []
        lifecycle.check_overrides(blocking, requested, flags_step)
        updates = lifecycle.resumed_updates(plan, flags_step, requested)
        detail: dict[str, Any] = {"step": last, "overridden": requested}
        if plan.pause_code == PAUSE_DIFFERS:
            index = 0 if last is None else last + 1
            approval, resolved, accepted = self._reapprove(
                plan, index, approver_name, approved_via
            )
            updates.update(lifecycle.reapproved_updates(plan, resolved, approval))
            detail = {
                "step": index,
                "overridden": requested,
                "differences": accepted,
                "approval": approval.approval_uuid,
                "approved_by": approval.approved_by,
                "approved_via": approval.approved_via,
                "supersedes_approval": approval.supersedes_approval,
            }
        self.plans.update(plan_id, **updates)
        self.plans.add_event(plan_id, "continued", detail)
        self.advance(plan_id)
        return self._respond(plan_id)

    def _reapprove(
        self, plan: PlanRecord, index: int, approver_name: str, approved_via: str
    ) -> tuple[ApprovalRecord, list[dict[str, Any]], list[dict[str, Any]]]:
        """Store the approval that supersedes the plan's current one for steps `index` onward, and
        return it with the resolved steps and the differences the approver accepted.

        Step `index` takes the transport, computer, codes, options and prediction it would run with
        now; later steps keep what was approved. Raises TaskError 409 when step `index` cannot be
        evaluated or breaks a policy limit (an approver cannot lift a limit), and
        `differences_changed` when its differences are no longer the ones the approver was shown:
        the plan is paused again with the new ones, and the approver checks and continues again.
        """
        try:
            evaluation = self._evaluate(plan, index)
        except _Blocked as blocked:
            issues = blocked.issues or [Issue(code="step_blocked", message=blocked.reason)]
            raise TaskError(issues, status=409) from blocked
        if evaluation.limit_issues:
            raise TaskError(evaluation.limit_issues, status=409)
        found = jsonable(self._differences(evaluation))
        if found != self._shown_differences(plan.plan_id):
            self._pause(
                plan.plan_id,
                f"step {index} differs from what was approved: "
                f"{approvals.describe_differences(found) or 'nothing now'}",
                PAUSE_DIFFERS,
                {"step": index, "differences": found},
            )
            raise TaskError(
                [
                    Issue(
                        code="differences_changed",
                        message=f"step {index} differs from what was approved in a different way "
                        "than the approver was shown",
                        hint="check the plan to read the current differences, then continue again",
                    )
                ],
                status=409,
            )
        resolved = list(plan.resolved)
        resolved[index] = evaluation.resolved.model_copy(
            update={
                "transport": evaluation.transport,
                "computer": evaluation.computer,
                "codes": evaluation.code_uuids,
                "options": evaluation.options,
                "predicted": jsonable(asdict(evaluation.prediction)),
            }
        ).model_dump(mode="json")
        approval = approvals.store(
            self.settings,
            self.policy,
            replace(plan, resolved=resolved),
            covers=list(range(index, len(resolved))),
            approved_by=approver_name,
            approved_via=approved_via,
            at=lifecycle.now(),
            supersedes=plan.approval_uuid,
            differences=found,
        )
        return approval, resolved, found

    def _shown_differences(self, plan_id: str) -> list[dict[str, Any]] | None:
        """The differences of the plan's latest `paused` event, which is what an approver was
        shown; None when that pause recorded none."""
        paused = [e for e in self.plans.events(plan_id) if e["kind"] == "paused"]
        return paused[-1]["detail"].get("differences") if paused else None

    def stop(self, plan_id: str) -> CheckResponse:
        plan = self._plan(plan_id)
        steps = self._snapshot(plan)
        state = self._derived(plan, steps)
        lifecycle.check_stoppable(plan, state)
        if state == "stopped":
            return self._respond(plan_id)
        live = [s.node for s in steps if s.raw in LIVE_STATES]
        self.plans.update(plan_id, **lifecycle.stop_updates())
        self.plans.add_event(plan_id, "stop_requested", {"processes": [n.uuid for n in live]})
        if live:
            try:
                self._killer(live)
            except Exception as exc:
                log.exception("kill failed for plan %s", plan_id)
                self.plans.add_event(plan_id, "kill_failed", {"error": str(exc)})
        self.observe(plan_id)
        return self._respond(plan_id)

    def is_live(self, plan: PlanRecord) -> bool:
        """True when a step process of `plan` is recorded and not yet terminal."""
        for pid in plan.step_refs:
            if pid is not None and derive_status(orm.load_node(uuid=pid)) in LIVE_STATES:
                return True
        return False

    def reconcile(self) -> dict[str, Any]:
        """One pass over the active plans, oldest approval first. Each plan's failure is recorded
        and the others still run. While the daemon is down, live processes are reported as delayed.
        Processes older than `revive_after_s` are revived, only while the daemon runs."""
        summary: dict[str, Any] = {
            "advanced": [],
            "errors": {},
            "delayed": [],
            "revived": [],
            "daemon_running": None,
        }
        active = sorted(
            self.plans.list(states=list(ACTIVE_PLAN_STATES)), key=lambda p: p.approved_at or ""
        )
        for plan in active:
            try:
                self.advance(plan.plan_id)
            except Exception as exc:
                log.exception("advance failed for plan %s", plan.plan_id)
                summary["errors"][plan.plan_id] = str(exc)
            else:
                summary["advanced"].append(plan.plan_id)

        running = self._daemon_running()
        summary["daemon_running"] = running
        if running is None:
            return summary
        for plan in self.plans.list(states=list(ACTIVE_PLAN_STATES)):
            try:
                live = [s.node for s in self._snapshot(plan) if s.raw in LIVE_STATES]
            except Exception as exc:
                log.exception("snapshot failed for plan %s", plan.plan_id)
                summary["errors"][plan.plan_id] = str(exc)
                continue
            if not live:
                continue
            if not running:
                summary["delayed"].append(plan.plan_id)
                continue
            old = [
                node
                for node in live
                if derive_status(node) in ("waiting", "running")
                and _age_seconds(node) >= self._revive_after_s
            ]
            if old:
                try:
                    self._reviver(old)
                except Exception:
                    log.exception("revive failed for plan %s", plan.plan_id)
                else:
                    summary["revived"].extend(node.uuid for node in old)
        return summary

    # ---- reporting ---------------------------------------------------------------------

    def _respond(self, plan_id: str) -> CheckResponse:
        plan = self._plan(plan_id)
        steps = self._snapshot(plan)
        queued_reason = self._queued_reason(plan, steps)
        state = self._state_of(plan, steps)
        delayed = self._delayed(steps)
        return CheckResponse(
            plan_id=plan_id,
            state=state,
            steps=[self._status(plan, s) for s in steps],
            delayed=delayed,
            pause_reason=plan.pause_reason,
            pause_code=plan.pause_code,
            queued=queued_reason is not None,
            queued_reason=queued_reason,
            next_actions=guidance.next_actions(
                state,
                pause_code=plan.pause_code,
                delayed=delayed,
                queued=queued_reason is not None,
            ),
            taskset_hash=self.registry.taskset_hash,
            correlation_id=plan.correlation_id,
        )

    def _status(self, plan: PlanRecord, step: _Step) -> StepStatus:
        envelope = self._envelope(plan, step) if step.raw in TERMINAL_STATES else None
        entry = plan.structures.get(str(step.index))
        structure_uuid = entry.get("node_uuid") if isinstance(entry, dict) else None
        return StepStatus(
            index=step.index,
            task_id=step.task_id,
            state=step.state,
            process_uuid=step.node.uuid if step.node is not None else None,
            pk=step.node.pk if step.node is not None else None,
            structure_uuid=structure_uuid,
            envelope=envelope,
            failed_flags=_failed_flags(step),
        )

    def _envelope(self, plan: PlanRecord, step: _Step):
        try:
            return self.results.envelope(self._task(plan, step.index), step.node)
        except Exception:
            log.exception("summarise failed for step %d of %s", step.index, plan.plan_id)
            return None

    def _queued_reason(self, plan: PlanRecord, steps: list[_Step]) -> str | None:
        """Why the next step waits for a compute slot, or None when it is not waiting for one."""
        if not lifecycle.advanceable(plan):
            return None
        last = lifecycle.last_submitted(plan)
        if last is not None and _verdict(steps[last])[0] != "pass":
            return None
        nxt = 0 if last is None else last + 1
        if nxt >= len(plan.spec["steps"]):
            return None
        return self._capacity_block(plan, nxt)

    # ---- gates before a submission -----------------------------------------------------

    def _gate(self, plan: PlanRecord, index: int) -> bool:
        """True when step `index` may be submitted now. Otherwise the plan has been paused, or
        the step is recorded as queued for a free slot. A plan without an approval node never
        submits."""
        if plan.approval_uuid is None:
            issue = Issue(
                code="unapproved",
                message=f"plan {plan.plan_id} has no approval node",
                hint="steps run only under a stored approval, and continue cannot supply one: "
                "stop this plan, propose again and approve",
            )
            self._pause(
                plan.plan_id,
                f"step {index} cannot be submitted: {issue.message}; {issue.hint}",
                PAUSE_BLOCKED,
                {"issues": [issue.model_dump(mode="json")]},
            )
            return False
        stale = self._stale_issues(plan, index)
        if stale:
            issue = stale[0]
            self._pause(
                plan.plan_id,
                f"{issue.message}; {issue.hint}",
                PAUSE_FINGERPRINT,
                {"issues": [i.model_dump(mode="json") for i in stale]},
            )
            return False
        reason = self._capacity_block(plan, index)
        if reason is not None:
            self._record_queued(plan.plan_id, index, reason)
            return False
        return True

    def _stale_issues(self, plan: PlanRecord, index: int) -> list[Issue]:
        """Fingerprint problems of step `index` since its approval. A task that is no longer
        loaded counts as changed."""
        current: dict[int, str | None] = {}
        for step in plan.resolved:
            try:
                task = self.registry.get(step["task_id"], step["version"])
            except TaskError:
                current[step["index"]] = None
            else:
                current[step["index"]] = self.registry.fingerprint(task)
        return [
            issue
            for issue in lifecycle.fingerprint_issues(plan, current)
            if issue.field == f"steps[{index}]"
        ]

    def _capacity_block(self, plan: PlanRecord, index: int) -> str | None:
        """Why step `index` waits for a compute slot on its target, or None when it may run."""
        name = plan.spec["steps"][index]["target"]
        limit = resolve_target(self.settings, name).max_concurrent
        if limit is None:
            return None
        busy = self._busy_steps(name)
        if busy < limit:
            return None
        return f"waiting for a free {name} compute slot ({busy}/{limit} busy)"

    def _busy_steps(self, target: str) -> int:
        """Submitted, non-terminal steps on `target` across the plans that hold slots. Only the
        step process uuids recorded in the plan store are read."""
        busy = 0
        for plan in self.plans.list(states=list(SLOT_HOLDING_STATES)):
            for index, pid in enumerate(plan.step_refs):
                if pid is None or plan.spec["steps"][index]["target"] != target:
                    continue
                if derive_status(orm.load_node(uuid=pid)) not in TERMINAL_STATES:
                    busy += 1
        return busy

    def _record_queued(self, plan_id: str, index: int, reason: str) -> None:
        recorded = any(
            e["kind"] == "queued" and e["detail"].get("step") == index
            for e in self.plans.events(plan_id)
        )
        if not recorded:
            self.plans.add_event(plan_id, "queued", {"step": index, "reason": reason})

    # ---- submitting --------------------------------------------------------------------

    def _submit(self, plan: PlanRecord, index: int) -> None:
        try:
            builder, task_record = self._prepare(plan, index)
        except _Blocked as blocked:
            detail = {"issues": [i.model_dump(mode="json") for i in blocked.issues]}
            self._pause(
                plan.plan_id,
                f"step {index} cannot be submitted: {blocked.reason}",
                PAUSE_BLOCKED,
                detail,
            )
            return
        except _Differs as differs:
            self._pause(
                plan.plan_id,
                f"step {index} differs from what was approved: {differs}",
                PAUSE_DIFFERS,
                {"step": index, "differences": differs.found},
            )
            return
        extras = provenance.stamps(
            self.settings,
            plan,
            index,
            plan.approval_uuid,
            self._environment_node_uuid(),
            task_record,
        )
        try:
            node = self._submitter(builder, extras)
        except Exception as exc:
            log.exception("submission of step %d of %s failed", index, plan.plan_id)
            self._pause(plan.plan_id, f"step {index} could not be submitted: {exc}", PAUSE_SUBMIT)
            return
        self._record_pid(plan.plan_id, index, node, "submitted")
        self._attach(plan, node)

    def _environment_node_uuid(self) -> str | None:
        if self._environment is None:
            return None
        if self._environment_uuid is None:
            self._environment_uuid = provenance.environment_node(self._environment).uuid
        return self._environment_uuid

    def _attach(self, plan: PlanRecord, node: Any) -> bool:
        """Add `node`, its environment node and its approval node to the plan's investigation
        Group (already members stay). False when the Group is missing: the plan is paused. The
        process is already recorded in the plan, so it is never submitted twice, and the next
        advance after `continue` joins it to the Group."""
        try:
            group = investigations.get_group(plan.investigation)
        except TaskError as exc:
            self._pause(
                plan.plan_id,
                f"process {node.uuid} is not in an investigation: {exc.issues[0].message}",
                PAUSE_BLOCKED,
                {"issues": [i.model_dump(mode="json") for i in exc.issues]},
            )
            return False
        members = [node]
        for key in ("environment", "approval"):
            uuid = node.base.extras.get(key, None)
            if uuid is not None:
                members.append(orm.load_node(uuid=uuid))
        investigations.add_members(group, members)
        return True

    def _prepare(self, plan: PlanRecord, index: int) -> tuple[Any, TaskRecord]:
        """Re-check a step against the real upstream outputs and build its builder, with the
        task's identity and what it recorded while building.

        Raises _Blocked for anything that must pause the plan, including a missing investigation
        Group, and _Differs when the step would run differently from what was approved. Never
        submits.
        """
        try:
            investigations.get_group(plan.investigation)
        except TaskError as exc:
            raise _Blocked(exc.issues[0].message, exc.issues) from exc
        ev = self._evaluate(plan, index)
        found = self._differences(ev)
        if found:
            raise _Differs(found)

        build = BuildContext(
            target=ev.target, structure=ev.struct_node, codes=ev.codes, refs=ev.refs
        )
        try:
            builder = ev.task.build_inputs(ev.model, build)
        except TaskError as exc:
            raise _Blocked(exc.issues[0].message if exc.issues else str(exc), exc.issues) from exc
        except (ValueError, KeyError) as exc:
            raise _Blocked(str(exc)) from exc
        record = TaskRecord(
            task_id=ev.task.id,
            version=ev.task.version,
            fingerprint=self.registry.fingerprint(ev.task),
            pins=ev.task.pins,
            recorded=build.provenance,
        )
        return builder, record

    @staticmethod
    def _differences(ev: _Evaluation) -> list[dict[str, Any]]:
        return approvals.differences(
            ev.resolved,
            transport=ev.transport,
            computer=ev.computer,
            codes=ev.code_uuids,
            options=ev.options,
            quantities=ev.prediction.quantities,
            limit_issues=ev.limit_issues,
        )

    def _evaluate(self, plan: PlanRecord, index: int) -> _Evaluation:
        """Step `index` as it would run now, against the real upstream outputs: references
        resolved, structure stored, target and options looked up, prediction made and checked
        against the policy.

        Raises _Blocked when the step cannot be evaluated or fails validation. A policy limit that
        is now exceeded is not a block: it comes back in `limit_issues`.
        """
        step = StepSpec.model_validate(plan.spec["steps"][index])
        resolved = ResolvedStep.model_validate(plan.resolved[index])
        try:
            task = self.registry.get(step.task_id, step.version)
        except TaskError as exc:
            raise _Blocked(exc.issues[0].message, exc.issues) from exc
        try:
            model = task.input_model.model_validate(resolved.inputs)
        except ValidationError as exc:
            raise _Blocked("approved inputs no longer validate", validation_issues(exc)) from exc
        try:
            target = resolve_target(self.settings, resolved.target)
            computer = load_computer(target)
            codes = load_codes(task, target)
            options = step_options(task, model, target)
        except TaskError as exc:
            raise _Blocked(exc.issues[0].message, exc.issues) from exc

        refs: dict[str, Any] = {}
        for name in task.ref_fields:
            value = getattr(model, name, None)
            if isinstance(value, StepRef):
                refs[name] = self._step_output(plan, value)
            elif isinstance(value, NodeRef):
                refs[name] = orm.load_node(uuid=value.uuid)

        structure = None
        struct_node = None
        if task.structure_field is not None:
            struct_node = self._structure_node(plan, index, task, model)
            try:
                structure = resolve_node_structure(struct_node)
            except TaskError as exc:
                raise _Blocked(exc.issues[0].message, exc.issues) from exc

        ctx = StepContext(target=target, structure=structure, upstream=self._upstream(plan, index))
        prediction, issues = evaluate_step(self.policy, task, model, ctx, resolved.target)
        errors = [i for i in issues if i.severity == "error"]
        limits = [i for i in errors if i.code == LIMIT_EXCEEDED]
        blocking = [i for i in errors if i.code != LIMIT_EXCEEDED]
        if prediction is None or blocking:
            raise _Blocked("the step no longer passes validation", errors)
        return _Evaluation(
            task=task,
            model=model,
            resolved=resolved,
            target=target,
            codes=codes,
            refs=refs,
            struct_node=struct_node,
            prediction=prediction,
            transport=computer.transport_type,
            computer=computer_record(computer),
            code_uuids=code_records(codes),
            options=options,
            limit_issues=limits,
        )

    def _structure_node(self, plan: PlanRecord, index: int, task: Task, model: Any) -> Any:
        """The stored StructureData a step runs on. A StepRef structure is derived now, from the
        finished producer's output, by the task's `derive_structure`, recorded by provenance, and
        added to the plan's investigation Group."""
        entry = plan.structures[str(index)]
        if entry["node_uuid"] is not None:
            return orm.load_node(uuid=entry["node_uuid"])
        ref = getattr(model, task.structure_field)
        if not isinstance(ref, StepRef):
            raise _Blocked(f"step {index} has no stored structure")
        try:
            group = investigations.get_group(plan.investigation)
        except TaskError as exc:
            raise _Blocked(exc.issues[0].message, exc.issues) from exc
        try:
            parent = structure_from_node(self._step_output(plan, ref))
            derivation = derive_for(task, model, parent.get_ase())
            node = derived_node(parent, derivation)
        except TaskError as exc:
            raise _Blocked(exc.issues[0].message, exc.issues) from exc
        investigations.add_members(group, [node])
        self.plans.update(plan.plan_id, **lifecycle.structure_node_updates(plan, index, node.uuid))
        return node

    def _upstream(self, plan: PlanRecord, index: int) -> dict[int, Prediction]:
        """Approved predictions, with the shapes the producing task observed in its real outputs
        replacing the predicted ones."""
        out: dict[int, Prediction] = {}
        for j in range(index):
            prediction = prediction_from_json(plan.resolved[j]["predicted"])
            pid = plan.step_refs[j]
            if pid is not None:
                observed = self._task(plan, j).observed_shapes(orm.load_node(uuid=pid))
                prediction.shapes.update(observed)
            out[j] = prediction
        return out

    def _step_output(self, plan: PlanRecord, ref: StepRef) -> Any:
        pid = plan.step_refs[ref.step]
        if pid is None:
            raise _Blocked(f"step {ref.step} has not been submitted")
        outputs = self._outputs(pid)
        if ref.output not in outputs:
            raise _Blocked(f"step {ref.step} produced no output {ref.output!r}")
        return outputs[ref.output]

    def _outputs(self, pid: str) -> dict[str, Any]:
        node = orm.load_node(uuid=pid)
        return {
            link.link_label: link.node
            for link in node.base.links.get_outgoing().all()
            if link.link_type in (LinkType.CREATE, LinkType.RETURN)
        }

    def _find_process(self, plan_id: str, index: int) -> Any:
        """A process already submitted for this step but not recorded (crash recovery)."""
        qb = orm.QueryBuilder()
        qb.append(orm.ProcessNode, filters={"extras.plan_id": plan_id, "extras.step": index})
        found = qb.all(flat=True)
        if not found:
            return None
        return max(found, key=lambda node: node.pk)

    def _record_pid(self, plan_id: str, index: int, node: Any, kind: str) -> None:
        plan = self._plan(plan_id)
        refs = list(plan.step_refs)
        refs[index] = node.uuid
        self.plans.update(plan_id, step_refs=refs)
        self.plans.add_event(
            plan_id, kind, {"step": index, "process_uuid": node.uuid, "pk": node.pk}
        )

    def _pause(
        self, plan_id: str, reason: str, code: str, detail: dict[str, Any] | None = None
    ) -> None:
        self.plans.update(plan_id, **lifecycle.paused_updates(reason, code))
        self.plans.add_event(plan_id, "paused", {"reason": reason, "code": code, **(detail or {})})

    # ---- plan state --------------------------------------------------------------------

    def _plan(self, plan_id: str) -> PlanRecord:
        plan = self.plans.get(plan_id)
        if plan is None:
            raise TaskError(
                [
                    Issue(
                        code="unknown_plan",
                        message=f"no plan {plan_id!r}",
                        field="plan_id",
                        hint="call list_chains to find plan ids",
                    )
                ],
                status=404,
            )
        return plan

    def _task(self, plan: PlanRecord, index: int) -> Task:
        step = StepSpec.model_validate(plan.spec["steps"][index])
        return self.registry.get(step.task_id, step.version)

    def _snapshot(self, plan: PlanRecord) -> list[_Step]:
        return [self._snap(plan, index) for index in range(len(plan.step_refs))]

    def _snap(self, plan: PlanRecord, index: int) -> _Step:
        task_id = plan.spec["steps"][index]["task_id"]
        pid = plan.step_refs[index]
        if pid is None:
            return _Step(index, task_id, "created", None, "created")
        node = orm.load_node(uuid=pid)
        raw = derive_status(node)
        flags: dict[str, bool | None] = {}
        outcome = None
        if raw in TERMINAL_STATES:
            task = self._task(plan, index)
            flags = task.flags(node)
            if raw in ("finished", "failed"):
                outcome = task.classify(node)
        blocking = lifecycle.blocking_flags(plan, index, flags, outcome)
        state = lifecycle.effective_state(raw, outcome, blocking)
        return _Step(index, task_id, raw, outcome, state, node, flags, blocking)

    def _derived(self, plan: PlanRecord, steps: list[_Step]) -> str:
        return lifecycle.derived_state(plan, [s.state for s in steps])

    def _state_of(self, plan: PlanRecord, steps: list[_Step]) -> str:
        """The plan state as reported: derived from the steps, except that a superseded plan stays
        superseded. Pure: nothing is stored."""
        if plan.state == "superseded":
            return plan.state
        return self._derived(plan, steps)

    def _sync(self, plan_id: str, steps: list[_Step] | None = None) -> str:
        plan = self._plan(plan_id)
        if steps is None:
            steps = self._snapshot(plan)
        state = self._state_of(plan, steps)
        if state != plan.state:
            self.plans.update(plan_id, state=state)
        return state

    def _delayed(self, steps: list[_Step]) -> bool:
        """True while a step process is live and the daemon is down."""
        return any(s.raw in LIVE_STATES for s in steps) and self._daemon_running() is False

    def _daemon_running(self) -> bool | None:
        """True or False from the daemon probe; None when `settings.daemon_check` is off."""
        if not self.settings.daemon_check:
            return None
        return bool(self._daemon_probe())


def _verdict(snap: _Step) -> tuple[str, str | None]:
    exit_code = snap.node.exit_status if snap.node is not None else None
    return lifecycle.step_verdict(snap.index, snap.raw, snap.outcome, exit_code, snap.blocking)


def _pause_code(raw: str) -> str:
    return PAUSE_NEEDS_ATTENTION if raw == "needs_attention" else PAUSE_FLAGS


def _failed_flags(step: _Step) -> list[str]:
    """Flags that are false for a step, with the partial outcome named first when there is one."""
    names = [lifecycle.PARTIAL_FLAG] if step.outcome == "partial" else []
    return names + [name for name, value in step.flags.items() if value is False]


def _age_seconds(node: Any) -> float:
    ctime = node.ctime
    if ctime.tzinfo is None:
        ctime = ctime.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - ctime).total_seconds()
