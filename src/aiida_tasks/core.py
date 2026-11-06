"""The Python API every transport adapter calls (handoff sections 4, 5, 13).

All AiiDA access runs on the AiiDAWorker thread, so plan writes never interleave and `advance`
is idempotent: a second call finds the submitted step's pid already recorded.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
from aiida import orm
from aiida.common.exceptions import MultipleObjectsError, NotExistent
from aiida.common.links import LinkType
from aiida.engine.processes.control import kill_processes
from aiida.engine.utils import instantiate_process
from aiida.manage import manager
from pydantic import ValidationError

from aiida_tasks.config import Settings
from aiida_tasks.models import (
    ACTIVE_PLAN_STATES,
    ChainSummary,
    CheckResponse,
    Envelope,
    Issue,
    NodeDescriptor,
    NodeRef,
    PlanSpec,
    ProposeResponse,
    ResolvedStep,
    StepRef,
    StepSpec,
    StepStatus,
    TaskError,
    TaskInfo,
)
from aiida_tasks.plans import PlanRecord, PlanStore, new_plan_id
from aiida_tasks.policy import Policy
from aiida_tasks.reconciler import Reconciler
from aiida_tasks.registry import Registry
from aiida_tasks.status import derive_plan_state, derive_status
from aiida_tasks.structure import (
    MP_API_KEY_ENV,
    ResolvedStructure,
    fetch_mp_structure,
    load_structure_node,
    resolve_structure,
    to_structure_data,
)
from aiida_tasks.tasks.base import BuildContext, Prediction, Task
from aiida_tasks.worker import AiiDAWorker

log = logging.getLogger(__name__)

LIVE_PROCESS_STATES = ("waiting", "running", "needs_attention")
_TERMINAL_STEP_STATES = ("finished", "failed", "excepted", "killed")
# Only these plans can hold a compute slot (a step is submitted only while its plan runs).
_SLOT_HOLDING_PLAN_STATES = ("running", "paused", "stopped")
_WAITING_PLAN_STATES = ("running", "paused")
_OPTIONAL_CODE_ROLES = frozenset({"python"})
_PREDICTION_FIELDS = frozenset(f.name for f in fields(Prediction))
_SKIP_ADVANCE_STATES = ("awaiting_approval", "finished", "failed", "stopped", "superseded")

SERIES_FORMATS = ("series", "vega-lite")
# Bounds on the breakdown sizes a caller may request (archive_series max_frames, max_sites).
MAX_FRAMES_RANGE = (1, 50)
MAX_SITES_RANGE = (1, 100)
MAX_SERIES_BYTES = 8 * 1024 * 1024

Submitter = Callable[[Any, dict[str, Any]], Any]


def submit_with_extras(builder: Any, extras: dict[str, Any], runner: Any = None) -> Any:
    """Submit one process to the daemon with `extras` set before the broker sees it.

    Mirrors `aiida.engine.launch.submit`: instantiate, set extras on the node, save the
    checkpoint, close, then continue the process. Extras set here survive a crash after
    submission, so the reconciler can find the process (handoff section 13).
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


DAEMON_HEARTBEAT_MAX_AGE_S = 120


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


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=_json_default))


def _scoped(issues: list[Issue], index: int) -> list[Issue]:
    out = []
    for issue in issues:
        field_name = f"steps[{index}].{issue.field}" if issue.field else f"steps[{index}]"
        out.append(issue.model_copy(update={"field": field_name}))
    return out


def _validation_issues(exc: ValidationError) -> list[Issue]:
    issues = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"]) or None
        issues.append(
            Issue(
                code="invalid_input",
                message=f"{loc or 'inputs'}: {err['msg']}",
                field=loc,
                hint="Check the field against the input_schema from search_tasks.",
            )
        )
    return issues


def _conflict(message: str, hint: str | None = None) -> TaskError:
    return TaskError([Issue(code="conflict", message=message, hint=hint)], status=409)


def _prediction_from(predicted: dict[str, Any]) -> Prediction:
    return Prediction(**{k: v for k, v in predicted.items() if k in _PREDICTION_FIELDS})


def _trajectory_shape(node: orm.TrajectoryData) -> dict[str, Any]:
    symbols = list(node.base.attributes.get("symbols", []))
    periodic = None
    if "cells" in node.get_arraynames():
        periodic = bool(np.any(node.get_array("cells")))
    return {
        "n_frames": int(node.get_shape("positions")[0]),
        "symbols": symbols,
        "natoms": len(symbols),
        "periodic": periodic,
    }


@dataclass
class _Step:
    """One step as the core sees it now. `state` is `raw` except for a partial failure whose
    flags are all overridden, which counts as finished."""

    index: int
    task_id: str
    raw: str
    state: str
    node: Any = None
    flags: dict[str, bool | None] = field(default_factory=dict)


@dataclass
class _Checked:
    issues: list[Issue] = field(default_factory=list)
    tasks: dict[int, Task] = field(default_factory=dict)
    pinned: dict[int, StepSpec] = field(default_factory=dict)
    resolved: dict[int, ResolvedStep] = field(default_factory=dict)
    predictions: dict[int, Prediction] = field(default_factory=dict)
    structures: dict[int, ResolvedStructure] = field(default_factory=dict)

    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]


class _Blocked(Exception):
    """A step cannot be submitted now. The plan pauses with `reason`."""

    def __init__(self, reason: str, issues: list[Issue] | None = None):
        super().__init__(reason)
        self.reason = reason
        self.issues = issues or []


class AiidaTasks:
    """The core. Construct once per service; every method is safe to call from any thread."""

    def __init__(
        self,
        settings: Settings,
        *,
        registry: Registry | None = None,
        policy: Policy | None = None,
        store: PlanStore | None = None,
        worker: AiiDAWorker | None = None,
        submitter: Submitter | None = None,
        killer: Callable[[list[Any]], None] | None = None,
        daemon_probe: Callable[[], bool] | None = None,
        code_loader: Callable[[str], Any] | None = None,
        mp_fetcher: Callable[[str], Any] | None = None,
        uuid_loader: Callable[[str], Any] | None = None,
    ):
        self.settings = settings
        self.registry = registry if registry is not None else Registry()
        self.policy = policy if policy is not None else Policy.load(settings.policy_path)
        self.store = store if store is not None else PlanStore(settings.plan_db)
        if worker is None:
            worker = AiiDAWorker()
            worker.load_profile(settings.profile)
        self.worker = worker
        self._submitter: Submitter = submitter or submit_with_extras
        self._killer = killer or kill_processes
        self._daemon_probe = daemon_probe or daemon_probe_for(settings)
        self._code_loader = code_loader or orm.load_code
        self._mp_fetcher = mp_fetcher or _mp_fetcher_from_env(settings.mp_api_key_env)
        self._uuid_loader = uuid_loader or load_structure_node
        self._blocked: dict[str, str] = {}
        self.reconciler = Reconciler(self)

    # ---- public API -----------------------------------------------------------------

    def search_tasks(self, query: str | None = None) -> list[TaskInfo]:
        needle = query.lower() if query else None
        found = []
        for task in self.registry.list():
            if task.id in self._blocked:
                continue
            if needle and needle not in task.id.lower() and needle not in task.description.lower():
                continue
            found.append(
                TaskInfo(
                    id=task.id,
                    version=task.version,
                    description=task.description,
                    targets=list(task.targets),
                    input_schema=task.input_model.model_json_schema(),
                    outputs=dict(task.output_types),
                )
            )
        return found

    def block_task(self, task_id: str, reason: str) -> None:
        """Refuse new proposals and approvals for `task_id` until the service restarts."""
        self._blocked[task_id] = reason

    def propose_run(self, plan: PlanSpec) -> ProposeResponse:
        return self.worker.run(self._propose, plan)

    def get_proposal(self, plan_id: str) -> ProposeResponse:
        return self.worker.run(self._get_proposal, plan_id)

    def approve(self, plan_id: str) -> CheckResponse:
        return self.worker.run(self._approve, plan_id)

    def check(self, plan_id: str) -> CheckResponse:
        return self.worker.run(self._check, plan_id)

    def advance(self, plan_id: str) -> CheckResponse:
        return self.worker.run(self._check, plan_id)

    def continue_(self, plan_id: str, override_flags: list[str] | None = None) -> CheckResponse:
        return self.worker.run(self._continue, plan_id, override_flags)

    def stop(self, plan_id: str) -> CheckResponse:
        return self.worker.run(self._stop, plan_id)

    def list_chains(
        self,
        states: list[str] | None = None,
        task_id: str | None = None,
        since: str | None = None,
        active: bool = False,
    ) -> list[ChainSummary]:
        if active:
            wanted = states if states is not None else list(ACTIVE_PLAN_STATES)
            states = [s for s in wanted if s in ACTIVE_PLAN_STATES]
        return [
            ChainSummary(
                plan_id=p.plan_id,
                state=p.state,
                created=p.created,
                task_ids=[s["task_id"] for s in p.spec["steps"]],
                correlation_id=p.correlation_id,
                superseded_by=p.superseded_by,
            )
            for p in self.store.list(states=states, task_id=task_id, since=since)
        ]

    def get_result(self, uuid: str) -> Envelope | NodeDescriptor:
        return self.worker.run(self._get_result, uuid)

    def get_series(
        self,
        uuid: str,
        fmt: str = "series",
        view: str | None = None,
        ft_params: dict[str, Any] | None = None,
        max_frames: int | None = None,
        max_sites: int | None = None,
    ) -> dict[str, Any]:
        """Plot-ready series (`fmt="series"`) or a Vega-Lite spec (`fmt="vega-lite"`, one `view`)
        of an EXAFS ensemble archive. `uuid` is the workchain or its archive output.

        `view=None` with `fmt="series"` returns every section; a view returns only the sections
        it plots. `ft_params` (any of kmin, kmax, dk, window, kweight, rmax) recomputes chi(R);
        `None` keeps the archive's own Fourier-transform parameters. `max_frames` and `max_sites`
        cap the breakdowns (archive_series defaults when `None`)."""
        return self.worker.run(self._get_series, uuid, fmt, view, ft_params, max_frames, max_sites)

    def reconcile(self) -> dict[str, Any]:
        return self.reconciler.reconcile()

    # ---- proposals and approval ----------------------------------------------------

    def _propose(self, spec: PlanSpec) -> ProposeResponse:
        checked = self._check_spec(spec)
        if spec.supersedes is not None and self.store.get(spec.supersedes) is None:
            checked.issues.append(
                Issue(
                    code="unknown_plan",
                    message=f"no plan {spec.supersedes!r} to supersede",
                    field="supersedes",
                    hint="use the plan_id of an existing plan, or leave supersedes empty",
                )
            )
        if checked.errors():
            raise TaskError(checked.issues, status=422)

        n = len(spec.steps)
        plan_id = new_plan_id()
        correlation_id = spec.correlation_id or f"corr_{secrets.token_hex(6)}"
        pinned = PlanSpec(
            steps=[checked.pinned[i] for i in range(n)],
            correlation_id=correlation_id,
            supersedes=spec.supersedes,
        )
        resolved = [checked.resolved[i] for i in range(n)]
        structure = _structure_entries(checked.structures)
        self.store.create(
            PlanRecord(
                plan_id=plan_id,
                state="awaiting_approval",
                correlation_id=correlation_id,
                spec=pinned.model_dump(mode="json"),
                resolved=[r.model_dump(mode="json") for r in resolved],
                structure=structure or None,
                taskset_hash=self.registry.taskset_hash,
                step_pids=[None] * n,
                supersedes=spec.supersedes,
            )
        )
        self.store.add_event(plan_id, "proposed", {"steps": n, "correlation_id": correlation_id})
        return self._proposal_view(plan_id, self.store.get(plan_id), resolved)

    def _get_proposal(self, plan_id: str) -> ProposeResponse:
        plan = self._plan(plan_id)
        resolved = [ResolvedStep.model_validate(r) for r in plan.resolved]
        return self._proposal_view(plan_id, plan, resolved)

    def _proposal_view(
        self, plan_id: str, plan: PlanRecord, resolved: list[ResolvedStep]
    ) -> ProposeResponse:
        structure = None
        if plan.structure:
            key, entry = next(iter(plan.structure.items()))
            structure = {"step": int(key), **entry["summary"]}
        return ProposeResponse(
            plan_id=plan_id,
            approve_url=f"{self.settings.base_url.rstrip('/')}/approve/{plan_id}",
            state=plan.state,
            steps=resolved,
            structure=structure,
            policy=self.policy.describe(),
            taskset_hash=plan.taskset_hash,
            correlation_id=plan.correlation_id,
        )

    def _approve(self, plan_id: str) -> CheckResponse:
        plan = self._plan(plan_id)
        if plan.state != "awaiting_approval" or plan.approved_at is not None:
            raise _conflict(
                f"plan {plan_id} is {plan.state}; only awaiting_approval plans can be approved"
            )
        spec = PlanSpec.model_validate(plan.spec)

        stale: list[Issue] = []
        for index, step in enumerate(spec.steps):
            try:
                latest = self.registry.get(step.task_id).version
            except TaskError as exc:
                stale += _scoped(exc.issues, index)
                continue
            if latest != step.version:
                stale.append(
                    Issue(
                        code="task_version_changed",
                        message=(
                            f"step {index} was proposed with {step.task_id} v{step.version}, "
                            f"but the latest loaded version is v{latest}"
                        ),
                        field=f"steps[{index}].version",
                        hint="propose_run again so the plan pins the current version",
                    )
                )
        if stale:
            raise TaskError(stale, status=409)

        checked = self._check_spec(spec)
        if checked.errors():
            raise TaskError(checked.errors(), status=409)
        fresh = [checked.resolved[i].model_dump(mode="json") for i in range(len(spec.steps))]
        if fresh != plan.resolved:
            raise TaskError(
                [
                    Issue(
                        code="resolution_changed",
                        message="the resolved inputs or predictions changed since proposal",
                        hint="propose_run again and approve the new plan",
                    )
                ],
                status=409,
            )

        if plan.supersedes is not None:
            old = self.store.get(plan.supersedes)
            if old is None:
                raise TaskError(
                    [Issue(code="unknown_plan", message=f"no plan {plan.supersedes!r}")],
                    status=409,
                )
            if self._live(old):
                raise _conflict(
                    f"plan {old.plan_id} still has running steps and cannot be superseded",
                    hint="stop it first, or wait for it to finish",
                )

        structure = self._store_structures(plan_id, plan.structure or {}, checked.structures)
        self.store.update(plan_id, approved_at=_now(), structure=structure or None, state="running")
        self.store.add_event(plan_id, "approved", {"structure_nodes": structure})
        if plan.supersedes is not None:
            self.store.update(plan.supersedes, state="superseded", superseded_by=plan_id)
            self.store.add_event(plan.supersedes, "superseded", {"by": plan_id})
        self._advance(plan_id)
        return self._respond(plan_id)

    def _store_structures(
        self,
        plan_id: str,
        stored: dict[str, Any],
        resolved: dict[int, ResolvedStructure],
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, entry in stored.items():
            source = entry["source"]
            if "uuid" in source and tuple(entry["supercell"]) == (1, 1, 1):
                node_uuid = source["uuid"]
            else:
                data = to_structure_data(resolved[int(key)])
                data.base.extras.set("plan_id", plan_id)
                data.store()
                node_uuid = data.uuid
            out[key] = {**entry, "node_uuid": node_uuid}
        return out

    # ---- validation (shared by propose and approve) --------------------------------

    def _check_spec(self, spec: PlanSpec) -> _Checked:
        out = _Checked()
        if not spec.steps:
            out.issues.append(
                Issue(
                    code="empty_plan",
                    message="A plan needs at least one step.",
                    field="steps",
                    hint="Add a step, for example the MD step first.",
                )
            )
            return out
        for index, step in enumerate(spec.steps):
            self._check_step(out, index, step)
        return out

    def _check_step(self, out: _Checked, index: int, step: StepSpec) -> None:
        try:
            task = self.registry.get(step.task_id, step.version)
        except TaskError as exc:
            out.issues += _scoped(exc.issues, index)
            return
        out.tasks[index] = task
        if task.id in self._blocked:
            out.issues += _scoped(
                [
                    Issue(
                        code="task_blocked",
                        message=f"{task.id} is blocked: {self._blocked[task.id]}",
                        field="task_id",
                        hint="Use another task; a blocked task cannot be proposed or approved.",
                    )
                ],
                index,
            )
            return
        target = step.target or self._default_target(task)
        if target not in task.targets:
            out.issues += _scoped(
                [
                    Issue(
                        code="target_unsupported",
                        message=f"{task.id} cannot run on target {target!r}",
                        field="target",
                        hint=f"use one of {list(task.targets)}",
                    )
                ],
                index,
            )
        try:
            model = task.input_model.model_validate(step.inputs)
        except ValidationError as exc:
            out.issues += _scoped(_validation_issues(exc), index)
            return
        out.pinned[index] = StepSpec(
            task_id=task.id, version=task.version, inputs=dict(step.inputs), target=target
        )

        ref_issues = self._check_refs(out, index, task, model)
        if ref_issues:
            out.issues += _scoped(ref_issues, index)
            return
        structure = None
        if "structure" in type(model).model_fields:
            try:
                structure = self._resolve(model)
            except TaskError as exc:
                out.issues += _scoped(exc.issues, index)
                return
            out.structures[index] = structure

        upstream = {j: out.predictions[j] for j in range(index) if j in out.predictions}
        prediction, issues = self._evaluate(task, model, upstream, structure, target)
        out.issues += _scoped(issues, index)
        if prediction is None or any(i.severity == "error" for i in issues):
            return
        out.predictions[index] = prediction
        predicted = asdict(prediction)
        if structure is not None:
            predicted["structure"] = structure.summary
        out.resolved[index] = ResolvedStep(
            index=index,
            task_id=task.id,
            version=task.version,
            target=target,
            inputs=_jsonable(model.model_dump(mode="json")),
            predicted=_jsonable(predicted),
            warnings=[i for i in issues if i.severity == "warning"],
        )

    def _check_refs(self, out: _Checked, index: int, task: Task, model: Any) -> list[Issue]:
        issues: list[Issue] = []
        for name, expected in task.ref_fields.items():
            value = getattr(model, name, None)
            field_name = f"inputs.{name}"
            if isinstance(value, StepRef):
                if not 0 <= value.from_step < index:
                    issues.append(
                        Issue(
                            code="step_ref_not_earlier",
                            message=(
                                f"{name} refers to step {value.from_step}, which is not an "
                                f"earlier step than this one (step {index})"
                            ),
                            field=field_name,
                            hint=(
                                f"use from_step between 0 and {index - 1}"
                                if index
                                else "step 0 cannot refer to another step; give a {uuid} instead"
                            ),
                        )
                    )
                    continue
                upstream_task = out.tasks.get(value.from_step)
                if upstream_task is None:
                    continue  # the upstream step's own error is already reported
                ports = upstream_task.output_types
                if value.output not in ports:
                    issues.append(
                        Issue(
                            code="unknown_output_port",
                            message=(
                                f"step {value.from_step} ({upstream_task.id}) has no output "
                                f"{value.output!r}"
                            ),
                            field=field_name,
                            hint=f"use one of: {sorted(ports)}",
                        )
                    )
                elif ports[value.output] != expected:
                    matching = sorted(p for p, t in ports.items() if t == expected)
                    issues.append(
                        Issue(
                            code="wrong_output_type",
                            message=(
                                f"{name} needs {expected}, but step {value.from_step}'s output "
                                f"{value.output!r} is {ports[value.output]}"
                            ),
                            field=field_name,
                            hint=f"use an output of type {expected}: {matching or 'none'}",
                        )
                    )
            elif isinstance(value, NodeRef):
                try:
                    node = orm.load_node(uuid=value.uuid)
                except (NotExistent, MultipleObjectsError, ValueError):
                    issues.append(
                        Issue(
                            code="unknown_node",
                            message=f"no node with UUID {value.uuid}",
                            field=field_name,
                            hint="give the UUID of a stored node",
                        )
                    )
                    continue
                cls = getattr(orm, expected, None)
                ok = isinstance(node, cls) if cls is not None else type(node).__name__ == expected
                if not ok:
                    issues.append(
                        Issue(
                            code="wrong_node_type",
                            message=f"node {value.uuid} is not a {expected}",
                            field=field_name,
                            hint=f"give the UUID of a {expected}",
                        )
                    )
        return issues

    def _resolve(self, model: Any) -> ResolvedStructure:
        supercell = getattr(model, "supercell", (1, 1, 1))
        source = model.structure.model_dump(mode="json")
        return resolve_structure(
            source,
            supercell,
            mp_fetcher=self._mp_fetcher,
            uuid_loader=self._uuid_loader,
        )

    def _evaluate(
        self,
        task: Task,
        model: Any,
        upstream: dict[int, Prediction],
        structure: ResolvedStructure | None,
        target: str,
    ) -> tuple[Prediction | None, list[Issue]]:
        """Predict, plugin-validate and policy-check one step. Plugin exceptions become issues."""
        try:
            prediction = task.predict(model, upstream, structure)
        except Exception as exc:
            log.exception("predict failed for %s", task.id)
            return None, [Issue(code="predict_failed", message=f"{task.id}: {exc}")]
        try:
            issues = list(task.validate_inputs(model, upstream, structure))
        except Exception as exc:
            log.exception("validate_inputs failed for %s", task.id)
            return prediction, [Issue(code="validate_failed", message=f"{task.id}: {exc}")]
        issues += self.policy.check_step(task.id, target, model, prediction)
        return prediction, issues

    def _default_target(self, task: Task) -> str:
        try:
            return self.policy.default_target(task.id)
        except TaskError:
            return task.targets[0]

    # ---- plan state ------------------------------------------------------------------

    def _plan(self, plan_id: str) -> PlanRecord:
        plan = self.store.get(plan_id)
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

    def _task_for(self, plan: PlanRecord, index: int) -> Task:
        step = StepSpec.model_validate(plan.spec["steps"][index])
        return self.registry.get(step.task_id, step.version)

    def _snapshot(self, plan: PlanRecord) -> list[_Step]:
        return [self._snap_one(plan, index) for index in range(len(plan.step_pids))]

    def _snap_one(self, plan: PlanRecord, index: int) -> _Step:
        pid = plan.step_pids[index]
        task_id = plan.spec["steps"][index]["task_id"]
        if pid is None:
            return _Step(index, task_id, "created", "created")
        node = orm.load_node(uuid=pid)
        raw = derive_status(node)
        flags: dict[str, bool | None] = {}
        if raw in _TERMINAL_STEP_STATES:
            flags = self._task_for(plan, index).flags(node)
        state = raw
        if (
            raw == "failed"
            and flags.get("no_partial_failure") is False
            and not _blocking(plan, index, flags)
        ):
            state = "finished"
        return _Step(index, task_id, raw, state, node, flags)

    def _derived(self, plan: PlanRecord, steps: list[_Step]) -> str:
        return derive_plan_state(
            [s.state for s in steps],
            plan.stop_requested,
            paused=plan.pause_reason is not None,
            approved=plan.approved_at is not None,
        )

    def _sync(self, plan_id: str, steps: list[_Step] | None = None) -> str:
        plan = self._plan(plan_id)
        if steps is None:
            steps = self._snapshot(plan)
        state = self._derived(plan, steps)
        if state != plan.state:
            self.store.update(plan_id, state=state)
        return state

    def _live(self, plan: PlanRecord) -> bool:
        return any(s.raw in LIVE_PROCESS_STATES for s in self._snapshot(plan))

    def _daemon_running(self) -> bool | None:
        """True or False from the daemon probe; None when `settings.daemon_check` is off."""
        if not self.settings.daemon_check:
            return None
        return bool(self.worker.run(self._daemon_probe))

    def _respond(self, plan_id: str) -> CheckResponse:
        plan = self._plan(plan_id)
        steps = self._snapshot(plan)
        state = self._sync(plan_id, steps)
        statuses = []
        for s in steps:
            envelope = None
            if s.raw in ("finished", "failed", "excepted", "killed"):
                envelope = self._summarise(plan, s)
            statuses.append(
                StepStatus(
                    index=s.index,
                    task_id=s.task_id,
                    state=s.state,
                    process_uuid=s.node.uuid if s.node is not None else None,
                    pk=s.node.pk if s.node is not None else None,
                    envelope=envelope,
                    failed_flags=[f for f, v in s.flags.items() if v is False],
                )
            )
        delayed = any(s.raw in LIVE_PROCESS_STATES for s in steps) and (
            self._daemon_running() is False
        )
        queued_reason = self._queued_reason(plan)
        return CheckResponse(
            plan_id=plan_id,
            state=state,
            steps=statuses,
            delayed=delayed,
            pause_reason=plan.pause_reason,
            queued=queued_reason is not None,
            queued_reason=queued_reason,
            taskset_hash=self.registry.taskset_hash,
            correlation_id=plan.correlation_id,
        )

    def _summarise(self, plan: PlanRecord, step: _Step) -> Envelope | None:
        try:
            return self._task_for(plan, step.index).summarise(step.node)
        except Exception:
            log.exception("summarise failed for step %d of %s", step.index, plan.plan_id)
            return None

    # ---- advancing and submitting --------------------------------------------------

    def _check(self, plan_id: str) -> CheckResponse:
        self._advance(plan_id)
        return self._respond(plan_id)

    def _advance(self, plan_id: str) -> None:
        """Submit the next step when the latest one has passed. Safe to call repeatedly."""
        while True:
            plan = self._plan(plan_id)
            if not _advanceable(plan):
                return
            last = _last_submitted(plan)
            if last is not None:
                snap = self._snapshot(plan)[last]
                kind, reason = self._outcome(plan, last, snap)
                if kind == "wait":
                    self._sync(plan_id)
                    return
                if kind == "pause":
                    self._pause(plan_id, reason)
                    self._sync(plan_id)
                    return
                if kind == "fail":
                    self.store.add_event(plan_id, "step_failed", {"step": last, "reason": reason})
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
            reason = self._queue_block(plan, nxt)
            if reason is not None:
                self._record_queued(plan_id, nxt, reason)
                self._sync(plan_id)
                return
            self._submit_step(plan, nxt)
            self._sync(plan_id)
            return

    def _next_pending(self, plan: PlanRecord) -> int | None:
        """The step `_advance` would submit next, or None when the plan is not waiting to submit."""
        if not _advanceable(plan):
            return None
        last = _last_submitted(plan)
        if last is None:
            nxt = 0
        else:
            kind, _ = self._outcome(plan, last, self._snap_one(plan, last))
            if kind != "pass":
                return None
            nxt = last + 1
        return nxt if nxt < len(plan.spec["steps"]) else None

    def _queue_block(self, plan: PlanRecord, index: int) -> str | None:
        """Why step `index` must wait for a compute slot, or None when it may be submitted.

        A plan may take a slot only when the target has room and no earlier-approved plan is
        waiting for that target too (FIFO by approved_at).
        """
        target = plan.spec["steps"][index]["target"]
        limit = self.policy.concurrency_limit(target)
        if limit is None:
            return None
        busy = self._busy_steps(target, exclude=(plan.plan_id, index))
        ahead = self._plans_ahead(plan, target)
        if busy < limit and ahead == 0:
            return None
        waiting = f"waiting for a free {target} compute slot ({busy}/{limit} busy)"
        return f"{waiting}; {ahead} plan(s) ahead"

    def _queued_reason(self, plan: PlanRecord) -> str | None:
        nxt = self._next_pending(plan)
        return None if nxt is None else self._queue_block(plan, nxt)

    def _busy_steps(self, target: str, exclude: tuple[str, int]) -> int:
        """Steps on `target` whose process is recorded and not yet terminal, across all plans."""
        busy = 0
        for plan in self.store.list(states=list(_SLOT_HOLDING_PLAN_STATES)):
            for index, pid in enumerate(plan.step_pids):
                if pid is None or (plan.plan_id, index) == exclude:
                    continue
                if plan.spec["steps"][index]["target"] != target:
                    continue
                if derive_status(orm.load_node(uuid=pid)) not in _TERMINAL_STEP_STATES:
                    busy += 1
        return busy

    def _plans_ahead(self, plan: PlanRecord, target: str) -> int:
        """Other plans approved before `plan` whose next step waits for `target`."""
        ahead = 0
        for other in self.store.list(states=list(_WAITING_PLAN_STATES)):
            if other.plan_id == plan.plan_id or other.approved_at is None:
                continue
            if other.approved_at >= plan.approved_at:
                continue
            nxt = self._next_pending(other)
            if nxt is not None and other.spec["steps"][nxt]["target"] == target:
                ahead += 1
        return ahead

    def _record_queued(self, plan_id: str, index: int, reason: str) -> None:
        recorded = any(
            e["kind"] == "queued" and e["detail"].get("step") == index
            for e in self.store.events(plan_id)
        )
        if not recorded:
            self.store.add_event(plan_id, "queued", {"step": index, "reason": reason})

    def _outcome(self, plan: PlanRecord, index: int, snap: _Step) -> tuple[str, str | None]:
        raw = snap.raw
        if raw in ("created", "waiting", "running"):
            return "wait", None
        if raw == "needs_attention":
            return "pause", f"step {index} needs attention: its process is paused"
        if raw in ("excepted", "killed"):
            return "fail", f"step {index} {raw}"
        blocking = _blocking(plan, index, snap.flags)
        if raw == "failed":
            code = snap.node.exit_status
            if snap.flags.get("no_partial_failure") is not False:
                return "fail", f"step {index} failed with exit code {code}"
            if blocking:
                return (
                    "pause",
                    f"step {index} finished with a partial failure (exit {code}); "
                    f"flags to override: {blocking}",
                )
            return "pass", None
        if blocking:
            return "pause", f"step {index} flags are false: {blocking}"
        return "pass", None

    def _submit_step(self, plan: PlanRecord, index: int) -> None:
        try:
            builder = self._prepare_step(plan, index)
        except _Blocked as blocked:
            detail = {"issues": [i.model_dump(mode="json") for i in blocked.issues]}
            self._pause(plan.plan_id, f"step {index} cannot be submitted: {blocked.reason}", detail)
            return
        step = StepSpec.model_validate(plan.spec["steps"][index])
        extras = {
            "plan_id": plan.plan_id,
            "step": index,
            "correlation_id": plan.correlation_id,
            "task_id": step.task_id,
        }
        try:
            node = self._submitter(builder, extras)
        except Exception as exc:
            log.exception("submission of step %d of %s failed", index, plan.plan_id)
            self._pause(plan.plan_id, f"step {index} could not be submitted: {exc}")
            return
        self._record_pid(plan.plan_id, index, node, "submitted")

    def _prepare_step(self, plan: PlanRecord, index: int) -> Any:
        """Re-check a step against the real upstream outputs and build its builder.

        Raises _Blocked for anything that must pause the plan. Never submits.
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
            raise _Blocked("approved inputs no longer validate", _validation_issues(exc)) from exc

        refs: dict[str, Any] = {}
        for name in task.ref_fields:
            value = getattr(model, name, None)
            if isinstance(value, StepRef):
                refs[name] = self._step_output(plan, value)
            elif isinstance(value, NodeRef):
                refs[name] = orm.load_node(uuid=value.uuid)

        structure = None
        struct_node = None
        entry = (plan.structure or {}).get(str(index))
        if "structure" in type(model).model_fields and entry is not None:
            struct_node = orm.load_node(uuid=entry["node_uuid"])
            structure = ResolvedStructure(
                atoms=struct_node.get_ase(), source=entry["source"], summary=entry["summary"]
            )

        prediction, issues = self._evaluate(
            task, model, self._upstream(plan, index), structure, resolved.target
        )
        errors = [i for i in issues if i.severity == "error"]
        if prediction is None or errors:
            raise _Blocked("the step no longer passes validation", errors)
        approved = resolved.predicted.get("n_feff_jobs")
        if prediction.n_feff_jobs is not None and (
            approved is None or prediction.n_feff_jobs > approved
        ):
            raise _Blocked(
                f"the upstream outputs now imply {prediction.n_feff_jobs} FEFF jobs, "
                f"but {approved or 0} were approved; propose again"
            )

        codes: dict[str, Any] = {}
        for role in task.code_roles:
            label = self.settings.codes.get(role)
            if label is None:
                if role in _OPTIONAL_CODE_ROLES:
                    continue
                raise _Blocked(f"no code is configured for role {role!r}; set codes.{role}")
            try:
                codes[role] = self._code_loader(label)
            except Exception as exc:
                raise _Blocked(f"code {label!r} could not be loaded: {exc}") from exc

        ctx = BuildContext(structure=struct_node, codes=codes, refs=refs, target=resolved.target)
        try:
            return task.build_inputs(model, ctx)
        except TaskError as exc:
            raise _Blocked(exc.issues[0].message if exc.issues else str(exc), exc.issues) from exc
        except (ValueError, KeyError) as exc:
            raise _Blocked(str(exc)) from exc

    def _outputs(self, pid: str) -> dict[str, Any]:
        node = orm.load_node(uuid=pid)
        return {
            link.link_label: link.node
            for link in node.base.links.get_outgoing().all()
            if link.link_type in (LinkType.CREATE, LinkType.RETURN)
        }

    def _step_output(self, plan: PlanRecord, ref: StepRef) -> Any:
        pid = plan.step_pids[ref.from_step]
        if pid is None:
            raise _Blocked(f"step {ref.from_step} has not been submitted")
        outputs = self._outputs(pid)
        if ref.output not in outputs:
            raise _Blocked(f"step {ref.from_step} produced no output {ref.output!r}")
        return outputs[ref.output]

    def _upstream(self, plan: PlanRecord, index: int) -> dict[int, Prediction]:
        """Approved predictions, with trajectory shapes replaced by the real stored outputs."""
        out: dict[int, Prediction] = {}
        for j in range(index):
            prediction = _prediction_from(ResolvedStep.model_validate(plan.resolved[j]).predicted)
            pid = plan.step_pids[j]
            if pid is not None:
                for port, node in self._outputs(pid).items():
                    if isinstance(node, orm.TrajectoryData):
                        prediction.shapes[port] = _trajectory_shape(node)
            out[j] = prediction
        return out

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
        pids = list(plan.step_pids)
        pids[index] = node.uuid
        self.store.update(plan_id, step_pids=pids)
        self.store.add_event(
            plan_id, kind, {"step": index, "process_uuid": node.uuid, "pk": node.pk}
        )

    def _pause(self, plan_id: str, reason: str, detail: dict[str, Any] | None = None) -> None:
        self.store.update(plan_id, pause_reason=reason)
        self.store.add_event(plan_id, "paused", {"reason": reason, **(detail or {})})

    # ---- continue, stop, results ----------------------------------------------------

    def _continue(self, plan_id: str, override_flags: list[str] | None) -> CheckResponse:
        plan = self._plan(plan_id)
        steps = self._snapshot(plan)
        state = self._derived(plan, steps)
        if state != "paused":
            raise _conflict(
                f"plan {plan_id} is {state}, not paused",
                hint="continue only applies to a paused plan; check reports the pause reason",
            )
        last = _last_submitted(plan)
        if last is None:
            raise _conflict(f"plan {plan_id} has no submitted step to continue from")
        blocking = _blocking(plan, last, steps[last].flags)
        requested = list(override_flags or [])
        unknown = [f for f in requested if f not in blocking]
        if unknown:
            raise TaskError(
                [
                    Issue(
                        code="flag_not_overridable",
                        message=f"{unknown} are not false flags of step {last} awaiting override",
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
                        message=f"step {last} has false flags {missing}; continuing needs them",
                        field="override_flags",
                        hint=f"call continue with override_flags={blocking}",
                    )
                ],
                status=409,
            )
        overridden = list(plan.approved_flags_overridden) + [
            {"step": last, "flag": f} for f in requested
        ]
        self.store.update(plan_id, approved_flags_overridden=overridden, pause_reason=None)
        self.store.add_event(plan_id, "continued", {"step": last, "overridden": requested})
        self._advance(plan_id)
        return self._respond(plan_id)

    def _stop(self, plan_id: str) -> CheckResponse:
        plan = self._plan(plan_id)
        steps = self._snapshot(plan)
        state = self._derived(plan, steps)
        if state in ("finished", "failed") or plan.state == "superseded":
            raise _conflict(f"plan {plan_id} is already {plan.state}")
        if state == "stopped":
            return self._respond(plan_id)
        live = [s.node for s in steps if s.raw in LIVE_PROCESS_STATES and s.node is not None]
        self.store.update(plan_id, stop_requested=True)
        self.store.add_event(plan_id, "stop_requested", {"processes": [n.uuid for n in live]})
        if live:
            try:
                self._killer(live)
            except Exception as exc:
                log.exception("kill failed for plan %s", plan_id)
                self.store.add_event(plan_id, "kill_failed", {"error": str(exc)})
        self._sync(plan_id)
        return self._respond(plan_id)

    def _get_result(self, uuid: str) -> Envelope | NodeDescriptor:
        node = _load_node(uuid)
        extras = node.base.extras
        task_id = extras.get("task_id", None)
        if task_id is not None:
            version = None
            plan = self.store.get(extras.get("plan_id", ""))
            if plan is not None and "step" in extras:
                version = plan.spec["steps"][extras.get("step")]["version"]
            try:
                task = self.registry.get(task_id, version)
            except TaskError:
                log.warning("result %s is from task %s, which is not loaded", uuid, task_id)
            else:
                return task.summarise(node)
        return _describe_node(node)

    def _get_series(
        self,
        uuid: str,
        fmt: str,
        view: str | None,
        ft_params: dict[str, Any] | None,
        max_frames: int | None,
        max_sites: int | None,
    ) -> dict[str, Any]:
        from md_exafs import InvalidFtParamsError, archive_series, series_to_vega_lite
        from md_exafs.archive_series import SECTIONS
        from md_exafs.viz import VIEWS, ViewUnavailableError

        _check_series_params(fmt, view, VIEWS, max_frames, max_sites)
        if fmt == "vega-lite" and view is None:
            view = "chi_k"
        include = SECTIONS if view is None else _SECTIONS_BY_VIEW[view]
        limits = {
            name: value
            for name, value in {"max_frames": max_frames, "max_sites": max_sites}.items()
            if value is not None
        }
        archive = _archive_node(_load_node(uuid))
        try:
            with archive.as_path() as path:
                series = archive_series(path, ft_params=ft_params, include=include, **limits)
            result = series if fmt == "series" else series_to_vega_lite(series, view=view)
        except InvalidFtParamsError as exc:
            raise TaskError(_ft_issues(exc.problems), status=422) from exc
        except ViewUnavailableError as exc:
            raise TaskError(
                [Issue(code="view_unavailable", message=str(exc), field="view")], status=409
            ) from exc
        except ValueError as exc:
            raise TaskError(
                [Issue(code="archive_not_plottable", message=str(exc), field="uuid")], status=409
            ) from exc
        except OSError as exc:
            raise TaskError(
                [Issue(code="archive_unreadable", message=f"cannot read the archive: {exc}")],
                status=500,
            ) from exc
        size = len(json.dumps(result, separators=(",", ":")))
        if size > MAX_SERIES_BYTES:
            raise TaskError(
                [
                    Issue(
                        code="series_too_large",
                        message=f"the series is {size} bytes; the limit is {MAX_SERIES_BYTES}",
                        hint="request a smaller breakdown: fewer frames with max_frames "
                        "or fewer sites with max_sites, or a single view",
                    )
                ],
                status=413,
            )
        return result


def _load_node(uuid: str) -> Any:
    try:
        UUID(uuid)
    except ValueError as exc:
        raise TaskError(
            [Issue(code="invalid_uuid", message=f"{uuid!r} is not a UUID", field="uuid")],
            status=422,
        ) from exc
    try:
        return orm.load_node(uuid=uuid)
    except (NotExistent, MultipleObjectsError, ValueError) as exc:
        raise TaskError(
            [Issue(code="unknown_node", message=f"no node with UUID {uuid}", field="uuid")],
            status=404,
        ) from exc


def _archive_node(node: Any) -> Any:
    """The `ExafsArchiveData` behind `node`: the node itself or its `archive` output."""
    from aiida_feff.data.archive import ExafsArchiveData

    if isinstance(node, ExafsArchiveData):
        return node
    outgoing = (
        node.base.links.get_outgoing(link_label_filter="archive").all()
        if isinstance(node, orm.ProcessNode)
        else []
    )
    if outgoing and isinstance(outgoing[0].node, ExafsArchiveData):
        return outgoing[0].node
    raise TaskError(
        [
            Issue(
                code="no_archive",
                message=f"node {node.uuid} has no EXAFS archive output",
                field="uuid",
                hint="use the UUID of a finished exafs.ensemble.v1 step",
            )
        ],
        status=409,
    )


def _describe_node(node: Any) -> NodeDescriptor:
    """Identity, producer and a short summary of a node that is not a task result. Arrays
    are reported by name and shape only."""
    from aiida_feff.data.archive import ExafsArchiveData
    from aiida_feff.data.xasdata import XasData

    producer = _producer(node)
    summary: dict[str, Any] = {}
    series_owner = None
    if isinstance(node, ExafsArchiveData):
        summary = _archive_summary(node)
        if summary.get("is_ensemble") is True:
            series_owner = node
    elif isinstance(node, XasData):
        summary = _array_summary(node)
    if series_owner is None and producer is not None and _has_ensemble_archive(producer):
        series_owner = producer
    return NodeDescriptor(
        uuid=node.uuid,
        pk=node.pk,
        type=node.node_type.rstrip("."),
        label=node.label,
        producer=_producer_context(producer) if producer is not None else None,
        summary=summary,
        series_url=None if series_owner is None else f"/results/{series_owner.uuid}/series",
    )


def _producer(node: Any) -> Any | None:
    """The task process that made `node`: the process itself, or the creator or returner of a
    data node, walked up through callers to the nearest process with a `task_id` extra."""
    if isinstance(node, orm.ProcessNode):
        proc = node
    else:
        links = node.base.links.get_incoming(link_type=(LinkType.CREATE, LinkType.RETURN))
        proc = next((n for n in links.all_nodes() if isinstance(n, orm.ProcessNode)), None)
    while proc is not None and "task_id" not in proc.base.extras:
        proc = proc.caller
    return proc


def _producer_context(process: Any) -> dict[str, Any]:
    extras = process.base.extras
    return {
        "uuid": process.uuid,
        "pk": process.pk,
        "task_id": extras.get("task_id"),
        "plan_id": extras.get("plan_id"),
        "step": extras.get("step"),
    }


def _has_ensemble_archive(process: Any) -> bool:
    try:
        archive = _archive_node(process)
    except TaskError:
        return False
    return _archive_summary(archive).get("is_ensemble") is True


def _archive_summary(archive: Any) -> dict[str, Any]:
    """Frame and site counts and overall-average array shapes of an archive file. An
    unreadable file is reported in `error`, not raised."""
    try:
        with archive.reader() as reader:
            if not reader.is_ensemble:
                return {"is_ensemble": False}
            overall = reader.get_overall_average()
            return {
                "is_ensemble": True,
                "n_frames": len(reader.frame_indices),
                "n_sites": len(reader.site_indices),
                "overall_arrays": {name: list(arr.shape) for name, arr in overall.items()},
            }
    except (OSError, KeyError, ValueError) as exc:
        return {"error": f"archive not readable: {exc}"}


def _array_summary(node: Any) -> dict[str, Any]:
    attributes = {
        key: value
        for key, value in node.base.attributes.all.items()
        if isinstance(value, bool | int | float | str) and len(str(value)) <= 200
    }
    arrays = {name: list(node.get_shape(name)) for name in node.get_arraynames()}
    return {"arrays": arrays, "attributes": attributes}


_SECTIONS_BY_VIEW = {
    "chi_k": (),
    "chi_r": (),
    "sites": ("sites",),
    "frames": ("frames",),
}
_FT_FIELDS = ("kmin", "kmax", "dk", "window", "kweight", "rmax")


def _ft_issues(problems: list[str]) -> list[Issue]:
    """One `invalid_ft_params` issue per md-exafs problem; the field is the parameter it names."""
    from md_exafs.archive_series import KWEIGHT_RANGE, RMAX_MAX
    from md_exafs.spectra import FT_WINDOWS

    hints = {
        "kmin": "kmin is a number >= 0 and must be below kmax",
        "kmax": "kmax is a finite number above kmin",
        "dk": "dk is a number >= 0",
        "window": f"window is one of {list(FT_WINDOWS)}",
        "kweight": f"kweight is an integer from {KWEIGHT_RANGE[0]} to {KWEIGHT_RANGE[1]}",
        "rmax": f"rmax is in (0, {RMAX_MAX:g}] A",
    }
    issues = []
    for message in problems:
        field = next((name for name in _FT_FIELDS if message.startswith(name)), None)
        issues.append(
            Issue(
                code="invalid_ft_params",
                message=message,
                field=field,
                hint=hints.get(field),
            )
        )
    return issues


def _check_series_params(
    fmt: str,
    view: str | None,
    views: tuple[str, ...],
    max_frames: int | None,
    max_sites: int | None,
):
    issues = []
    if fmt not in SERIES_FORMATS:
        issues.append(
            Issue(
                code="invalid_format",
                message=f"format must be one of {SERIES_FORMATS}",
                field="format",
            )
        )
    if view is not None and view not in views:
        issues.append(
            Issue(code="invalid_view", message=f"view must be one of {views}", field="view")
        )
    for name, value, (lo, hi) in (
        ("max_frames", max_frames, MAX_FRAMES_RANGE),
        ("max_sites", max_sites, MAX_SITES_RANGE),
    ):
        if value is not None and not lo <= value <= hi:
            issues.append(
                Issue(
                    code=f"invalid_{name}",
                    message=f"{name} must be between {lo} and {hi}",
                    field=name,
                )
            )
    if issues:
        raise TaskError(issues, status=422)


def _mp_fetcher_from_env(env_name: str) -> Callable[[str], Any]:
    """Fetch from Materials Project with the key named by `env_name` (exported as MP_API_KEY)."""

    def fetch(mp_id: str) -> Any:
        key = os.environ.get(env_name)
        if key and env_name != MP_API_KEY_ENV:
            os.environ[MP_API_KEY_ENV] = key
        return fetch_mp_structure(mp_id)

    return fetch


def _structure_entries(structures: dict[int, ResolvedStructure]) -> dict[str, Any]:
    return {
        str(index): {
            "source": s.source,
            "supercell": s.summary["supercell"],
            "summary": s.summary,
        }
        for index, s in structures.items()
    }


def _blocking(plan: PlanRecord, index: int, flags: dict[str, bool | None]) -> list[str]:
    return [
        name
        for name, value in flags.items()
        if value is False
        and not any(
            e["step"] == index and e["flag"] == name for e in plan.approved_flags_overridden
        )
    ]


def _last_submitted(plan: PlanRecord) -> int | None:
    return max((i for i, pid in enumerate(plan.step_pids) if pid), default=None)


def _advanceable(plan: PlanRecord) -> bool:
    if plan.stop_requested or plan.approved_at is None or plan.pause_reason is not None:
        return False
    return plan.state not in _SKIP_ADVANCE_STATES
