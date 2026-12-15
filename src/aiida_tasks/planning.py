"""Propose and approve: a PlanSpec becomes resolved steps, or a list of structured issues.

Runs on the AiiDA worker thread: it reads stored nodes for references, fetches structures and
calls `Task.preflight`. It never submits a process. `Planner.check` stores nothing; the api
writes the plan once the check passes.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from importlib.metadata import entry_points
from typing import Any

from aiida import orm
from aiida.common.exceptions import MultipleObjectsError, NotExistent
from pydantic import ValidationError

from aiida_tasks import lifecycle
from aiida_tasks.config import Settings, TargetConfig
from aiida_tasks.models import (
    Issue,
    NodeRef,
    PlanSpec,
    ResolvedStep,
    StepRef,
    StepSpec,
    TaskDetail,
    TaskError,
    TaskInfo,
)
from aiida_tasks.plans import PlanRecord
from aiida_tasks.policy import Policy
from aiida_tasks.registry import Registry
from aiida_tasks.resolved import ResolvedStructure
from aiida_tasks.structure import (
    MP_API_KEY_ENV,
    Deriver,
    derive_for,
    fetch_mp_structure,
    load_structure_node,
    materialise_structure,
    resolve_structure,
)
from aiida_tasks.targets import (
    code_records,
    computer_record,
    load_codes,
    load_computer,
    resolve_target,
    role_issues,
    step_options,
)
from aiida_tasks.task import PredictedStructure, Prediction, StepContext, Task

log = logging.getLogger(__name__)

AVAILABILITY_TTL_S = 60.0
STRUCTURE_TYPE = "StructureData"
DATA_ENTRY_POINT_GROUP = "aiida.data"


class Availability:
    """Preflight results per (task, target), cached for a short time. A preflight may run a
    container, so proposals and `search_tasks` share one answer per window."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        ttl_s: float = AVAILABILITY_TTL_S,
    ) -> None:
        self._clock = clock
        self._ttl_s = ttl_s
        self._cache: dict[tuple[str, int, str], tuple[float, list[Issue]]] = {}

    def issues(self, task: Task, target: TargetConfig) -> list[Issue]:
        key = (task.id, task.version, target.name)
        now = self._clock()
        cached = self._cache.get(key)
        if cached is not None and now < cached[0]:
            return cached[1]
        found = _run_preflight(task, target)
        self._cache[key] = (now + self._ttl_s, found)
        return found

    def clear(self) -> None:
        self._cache.clear()


def unavailable_reason(issues: list[Issue]) -> str | None:
    """The error messages of a preflight, joined, or None when there are none."""
    errors = [i.message for i in issues if i.severity == "error"]
    return "; ".join(errors) or None


@dataclass
class Checked:
    """The outcome of checking a PlanSpec. Every step is either in `resolved` or has an error."""

    issues: list[Issue] = field(default_factory=list)
    tasks: dict[int, Task] = field(default_factory=dict)
    pinned: dict[int, StepSpec] = field(default_factory=dict)
    resolved: dict[int, ResolvedStep] = field(default_factory=dict)
    predictions: dict[int, Prediction] = field(default_factory=dict)
    structures: dict[str, dict[str, Any]] = field(default_factory=dict)

    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]


class Planner:
    """Checks plan specs and approvals against the registry, the operator policy and targets."""

    def __init__(
        self,
        settings: Settings,
        registry: Registry,
        policy: Policy,
        availability: Availability,
        *,
        mp_fetcher: Callable[[str], Any] | None = None,
        uuid_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.policy = policy
        self.availability = availability
        self._mp_fetcher = mp_fetcher or _mp_fetcher_from_env(settings.mp_api_key_env)
        self._uuid_loader = uuid_loader or load_structure_node

    def search(self, query: str | None, detail: TaskDetail = "summary") -> list[TaskInfo]:
        needle = query.lower() if query else None
        full = detail == "full"
        found = []
        for task in self.registry.list():
            if needle and needle not in task.id.lower() and needle not in task.description.lower():
                continue
            found.append(
                TaskInfo(
                    id=task.id,
                    version=task.version,
                    description=task.description,
                    usage=task.usage if full else None,
                    examples=[dict(example) for example in task.examples] if full else None,
                    fingerprint=self.registry.fingerprint(task),
                    targets=list(task.targets),
                    unavailable=self._unavailable_targets(task),
                    input_schema=task.input_model.model_json_schema() if full else None,
                    outputs=dict(task.output_types),
                )
            )
        return found

    def check(self, spec: PlanSpec) -> Checked:
        out = Checked()
        if not spec.steps:
            out.issues.append(
                Issue(
                    code="empty_plan",
                    message="A plan needs at least one step.",
                    field="steps",
                    hint="Add a step, for example the first analysis step.",
                )
            )
            return out
        for index, step in enumerate(spec.steps):
            self._check_step(out, index, step)
        return out

    def approval_issues(self, plan: PlanRecord) -> list[Issue]:
        """Fingerprint problems since the proposal. Empty when every step may still be approved."""
        current: dict[int, str | None] = {}
        for step in plan.resolved:
            try:
                task = self.registry.get(step["task_id"], step["version"])
            except TaskError:
                current[step["index"]] = None
            else:
                current[step["index"]] = self.registry.fingerprint(task)
        return lifecycle.fingerprint_issues(plan, current)

    def materialise(self, plan: PlanRecord) -> dict[str, str]:
        """Store the structures that need no earlier step, each tagged with the plan_id extra.

        The source is resolved again. If its formula or natoms differ from the proposal, the
        approval is refused, because the structure would not be the one the approver saw.
        Every source is resolved and compared before any node is stored, so a refusal stores
        nothing. Returns the node uuid per step index for those structures only.
        """
        resolved_by_key = {}
        for key, entry in plan.structures.items():
            if is_step_ref(entry["source"]):
                continue
            step = plan.resolved[int(key)]
            task = self.registry.get(step["task_id"], step["version"])
            model = task.input_model.model_validate(step["inputs"])
            resolved = resolve_structure(
                entry["source"],
                _deriver(task, model),
                mp_fetcher=self._mp_fetcher,
                uuid_loader=self._uuid_loader,
            )
            proposed = entry["summary"]
            if (
                resolved.summary["formula"] != proposed["formula"]
                or resolved.summary["natoms"] != proposed["natoms"]
                or resolved.summary["derivation"] != proposed["derivation"]
            ):
                raise TaskError(
                    [
                        Issue(
                            code="structure_changed",
                            message=f"the structure of step {key} is no longer "
                            f"{proposed['formula']} with {proposed['natoms']} atoms",
                            field=f"steps[{key}]",
                            hint="propose_run again so the plan shows the current structure",
                        )
                    ],
                    status=409,
                )
            resolved_by_key[key] = resolved
        return {
            key: materialise_structure(resolved, extras={"plan_id": plan.plan_id}).uuid
            for key, resolved in resolved_by_key.items()
        }

    # ---- one step ------------------------------------------------------------------

    def _check_step(self, out: Checked, index: int, step: StepSpec) -> None:
        try:
            task = self.registry.get(step.task_id, step.version)
            entry = self.policy.entry(task.id, task.version)
        except TaskError as exc:
            out.issues += scoped_issues(exc.issues, index)
            return
        out.tasks[index] = task
        target_name = step.target or entry.default_target
        try:
            target = resolve_target(self.settings, target_name)
        except TaskError as exc:
            out.issues += scoped_issues(exc.issues, index)
            return
        if target_name not in task.targets:
            out.issues += scoped_issues(
                [
                    Issue(
                        code="target_unsupported",
                        message=f"{task.id} cannot run on target {target_name!r}",
                        field="target",
                        hint=f"use one of {list(task.targets)}",
                    )
                ],
                index,
            )
            return
        missing = role_issues(task, target)
        if missing:
            out.issues += scoped_issues(missing, index)
            return
        try:
            computer = load_computer(target)
            codes = load_codes(task, target)
        except TaskError as exc:
            out.issues += scoped_issues(exc.issues, index)
            return
        try:
            model = task.input_model.model_validate(step.inputs)
        except ValidationError as exc:
            out.issues += scoped_issues(validation_issues(exc), index)
            return
        out.pinned[index] = StepSpec(
            task_id=task.id,
            version=task.version,
            inputs=dict(step.inputs),
            target=target_name,
            note=step.note,
        )
        if not self._check_refs(out, index, task, model):
            return
        reason = unavailable_reason(self.availability.issues(task, target))
        if reason is not None:
            out.issues += scoped_issues([_unavailable_issue(task, target_name, reason)], index)
            return
        try:
            structure, natoms = self._structure_input(out, index, task, model)
        except TaskError as exc:
            out.issues += scoped_issues(exc.issues, index)
            return
        upstream = {j: out.predictions[j] for j in range(index) if j in out.predictions}
        ctx = StepContext(target=target, structure=structure, upstream=upstream)
        prediction, issues = evaluate_step(self.policy, task, model, ctx, target_name, natoms)
        out.issues += scoped_issues(issues, index)
        if prediction is None or any(i.severity == "error" for i in issues):
            return
        try:
            options = step_options(task, model, target)
        except TaskError as exc:
            out.issues += scoped_issues(exc.issues, index)
            return
        out.predictions[index] = prediction
        out.resolved[index] = ResolvedStep(
            index=index,
            task_id=task.id,
            version=task.version,
            target=target_name,
            inputs=jsonable(model.model_dump(mode="json")),
            fingerprint=self.registry.fingerprint(task),
            predicted=jsonable(asdict(prediction)),
            warnings=scoped_issues([i for i in issues if i.severity == "warning"], index),
            transport=computer.transport_type,
            computer=computer_record(computer),
            codes=code_records(codes),
            options=options,
            note=step.note,
        )

    def _check_refs(self, out: Checked, index: int, task: Task, model: Any) -> bool:
        """Check the reference inputs (ref_fields, and the structure field when it is a StepRef).
        Returns False when the step must not be evaluated: an error was recorded, or an
        upstream step failed earlier and its own error is already reported."""
        expected = dict(task.ref_fields)
        if task.structure_field is not None:
            expected[task.structure_field] = STRUCTURE_TYPE
        issues: list[Issue] = []
        upstream_steps: list[int] = []
        for name, expected_type in expected.items():
            value = getattr(model, name, None)
            if isinstance(value, StepRef):
                issues += _step_ref_issues(out, index, name, value, expected_type)
                upstream_steps.append(value.step)
            elif isinstance(value, NodeRef):
                issues += _node_ref_issues(name, value, expected_type)
        out.issues += scoped_issues(issues, index)
        return not issues and all(step in out.predictions for step in upstream_steps)

    def _structure_input(
        self, out: Checked, index: int, task: Task, model: Any
    ) -> tuple[ResolvedStructure | None, int | None]:
        """Resolve the step's structure input and record its entry. Returns the resolved
        structure (None for a StepRef) and the natoms the step's input will have."""
        if task.structure_field is None:
            return None, None
        value = getattr(model, task.structure_field)
        source = value.model_dump(mode="json")
        if isinstance(value, StepRef):
            natoms = _chained_natoms(out, task, model, value)
            out.structures[str(index)] = {"source": source, "summary": None, "node_uuid": None}
            return None, natoms
        resolved = resolve_structure(
            source,
            _deriver(task, model),
            mp_fetcher=self._mp_fetcher,
            uuid_loader=self._uuid_loader,
        )
        out.structures[str(index)] = {
            "source": source,
            "summary": resolved.summary,
            "node_uuid": None,
        }
        return resolved, len(resolved.atoms)

    def _unavailable_targets(self, task: Task) -> dict[str, str]:
        unavailable: dict[str, str] = {}
        for name in task.targets:
            if name not in self.settings.targets:
                unavailable[name] = "no such target in the operator config"
                continue
            target = self.settings.targets[name]
            missing = role_issues(task, target)
            if missing:
                unavailable[name] = "; ".join(i.message for i in missing)
                continue
            reason = unavailable_reason(self.availability.issues(task, target))
            if reason is not None:
                unavailable[name] = reason
        return unavailable


def evaluate_step(
    policy: Policy,
    task: Task,
    model: Any,
    ctx: StepContext,
    target_name: str,
    natoms: int | None = None,
) -> tuple[Prediction | None, list[Issue]]:
    """Predict, validate and policy-check one step: the check shared by proposal and advance.

    Plugin exceptions become issues (`predict_failed` gives no prediction). When the task does not
    report `natoms`, it is filled from `natoms` or else from the step's structure, so the
    operator's natoms limit applies to every structure-bearing step.
    """
    try:
        prediction = task.predict(model, ctx)
    except Exception as exc:
        log.exception("predict failed for %s", task.id)
        return None, [Issue(code="predict_failed", message=f"{task.id}: {exc}")]
    if natoms is None and ctx.structure is not None:
        natoms = len(ctx.structure.atoms)
    if natoms is not None and "natoms" not in prediction.quantities:
        prediction = replace(
            prediction, quantities={**prediction.quantities, "natoms": float(natoms)}
        )
    try:
        issues = list(task.validate_inputs(model, ctx))
    except Exception as exc:
        log.exception("validate_inputs failed for %s", task.id)
        return prediction, [Issue(code="validate_failed", message=f"{task.id}: {exc}")]
    return prediction, issues + policy.check_step(task, target_name, model, prediction)


def scoped_issues(issues: list[Issue], index: int) -> list[Issue]:
    """Prefix each issue's field with `steps[index]`, so the caller can see which step failed."""
    out = []
    for issue in issues:
        field_name = f"steps[{index}].{issue.field}" if issue.field else f"steps[{index}]"
        out.append(issue.model_copy(update={"field": field_name}))
    return out


def validation_issues(exc: ValidationError) -> list[Issue]:
    issues = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"]) or None
        issues.append(
            Issue(
                code="invalid_input",
                message=f"{loc or 'inputs'}: {err['msg']}",
                field=loc,
                hint="Check the field against the input_schema from search_tasks(detail='full').",
            )
        )
    return issues


def is_step_ref(source: Any) -> bool:
    """True for a `{step, output}` reference, the structure source of a chained step."""
    return isinstance(source, dict) and set(source) == {"step", "output"}


def prediction_from_json(predicted: dict[str, Any]) -> Prediction:
    """Rebuild a Prediction from a stored `ResolvedStep.predicted`."""
    structure = predicted.get("structure")
    return Prediction(
        quantities=dict(predicted.get("quantities", {})),
        shapes=dict(predicted.get("shapes", {})),
        structure=None if structure is None else PredictedStructure(**structure),
    )


def jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=_json_default))


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def _run_preflight(task: Task, target: TargetConfig) -> list[Issue]:
    try:
        return list(task.preflight(target))
    except Exception as exc:
        log.exception("preflight failed for %s on %s", task.id, target.name)
        return [
            Issue(
                code="preflight_failed",
                message=f"{task.id} preflight raised {type(exc).__name__}: {exc}",
                field="target",
            )
        ]


def _unavailable_issue(task: Task, target_name: str, reason: str) -> Issue:
    return Issue(
        code="task_unavailable",
        message=f"{task.id} is unavailable on target {target_name!r}: {reason}",
        field="target",
        hint="fix the runtime on this target, or use another target",
    )


def _deriver(task: Task, model: Any) -> Deriver:
    """The task's structure derivation for these inputs, as the resolver calls it."""
    return lambda atoms: derive_for(task, model, atoms)


def _chained_natoms(out: Checked, task: Task, model: Any, ref: StepRef) -> int | None:
    upstream = out.predictions[ref.step].structure
    if upstream is None:
        return None
    derived = task.derive_prediction(upstream, model)
    return None if derived is None else derived.natoms


def _step_ref_issues(
    out: Checked, index: int, name: str, ref: StepRef, expected: str
) -> list[Issue]:
    field_name = f"inputs.{name}"
    if not 0 <= ref.step < index:
        return [
            Issue(
                code="step_ref_not_earlier",
                message=(
                    f"{name} refers to step {ref.step}, which is not an earlier step than "
                    f"this one (step {index})"
                ),
                field=field_name,
                hint=(
                    f"use step between 0 and {index - 1}"
                    if index
                    else "step 0 cannot refer to another step; give a {uuid} instead"
                ),
            )
        ]
    upstream = out.tasks.get(ref.step)
    if upstream is None:
        return []
    ports = upstream.output_types
    if ref.output not in ports:
        return [
            Issue(
                code="unknown_output_port",
                message=f"step {ref.step} ({upstream.id}) has no output {ref.output!r}",
                field=field_name,
                hint=f"use one of: {sorted(ports)}",
            )
        ]
    produced = ports[ref.output]
    subtype = _is_data_type(produced, expected)
    if subtype is None:
        return [_unresolved_type_issue(field_name, produced, expected)]
    if not subtype:
        matching = sorted(p for p, t in ports.items() if _is_data_type(t, expected))
        return [
            Issue(
                code="wrong_output_type",
                message=(
                    f"{name} needs {expected}, but step {ref.step}'s output {ref.output!r} "
                    f"is {produced}"
                ),
                field=field_name,
                hint=f"use an output of type {expected}: {matching or 'none'}",
            )
        ]
    return []


def _node_ref_issues(name: str, ref: NodeRef, expected: str) -> list[Issue]:
    field_name = f"inputs.{name}"
    try:
        node = orm.load_node(uuid=ref.uuid)
    except (NotExistent, MultipleObjectsError, ValueError):
        return [
            Issue(
                code="unknown_node",
                message=f"no node with UUID {ref.uuid}",
                field=field_name,
                hint="give the UUID of a stored node",
            )
        ]
    cls = _data_class(expected)
    if cls is None:
        return [_unresolved_type_issue(field_name, type(node).__name__, expected)]
    if isinstance(node, cls):
        return []
    return [
        Issue(
            code="wrong_node_type",
            message=f"node {ref.uuid} is not a {expected}",
            field=field_name,
            hint=f"give the UUID of a {expected}",
        )
    ]


def _data_class(name: str) -> type | None:
    """The AiiDA node class called `name`: from aiida.orm, else from an installed aiida.data
    plugin. None when no installed class has that name."""
    cls = getattr(orm, name, None)
    if isinstance(cls, type) and issubclass(cls, orm.Node):
        return cls
    return _plugin_data_classes().get(name)


@lru_cache(maxsize=1)
def _plugin_data_classes() -> dict[str, type]:
    found: dict[str, type] = {}
    for ep in entry_points(group=DATA_ENTRY_POINT_GROUP):
        try:
            cls = ep.load()
        except Exception:
            log.warning("aiida.data entry point %s does not load; ignored", ep.name, exc_info=True)
            continue
        found.setdefault(cls.__name__, cls)
    return found


def _is_data_type(actual: str, expected: str) -> bool | None:
    """True when class `actual` is `expected` or a subclass of it. None when either name is not
    an installed AiiDA data class, so the check cannot be made."""
    if actual == expected:
        return True
    actual_cls, expected_cls = _data_class(actual), _data_class(expected)
    if actual_cls is None or expected_cls is None:
        return None
    return issubclass(actual_cls, expected_cls)


def _unresolved_type_issue(field_name: str, actual: str, expected: str) -> Issue:
    return Issue(
        code="unresolved_type",
        message=(
            f"cannot check {actual} against {expected}: a type name is not an installed "
            "AiiDA data class"
        ),
        field=field_name,
        hint="the task's output_types and ref_fields must name installed AiiDA data classes",
    )


def _mp_fetcher_from_env(env_name: str) -> Callable[[str], Any]:
    """Fetch from Materials Project with the key named by `env_name` (exported as MP_API_KEY)."""

    def fetch(mp_id: str) -> Any:
        key = os.environ.get(env_name)
        if key and env_name != MP_API_KEY_ENV:
            os.environ[MP_API_KEY_ENV] = key
        return fetch_mp_structure(mp_id)

    return fetch
