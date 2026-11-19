"""Per-target code and resource resolution.

Only the operator config defines targets. A task declares role names; this module maps them to
the codes and scheduler resources of the target a step runs on.
"""

from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING, Any

from aiida_tasks.config import Settings, TargetConfig
from aiida_tasks.models import Issue, TaskError

if TYPE_CHECKING:
    from aiida.orm import AbstractCode, Computer

    from aiida_tasks.task import Task

DEFAULT_RESOURCES_KEY = "default"
RESOURCE_KEYS = (
    "num_machines",
    "num_mpiprocs_per_machine",
    "num_cores_per_machine",
    "tot_num_mpiprocs",
)
OVERRIDABLE = ("max_wallclock_seconds", "num_machines", "num_mpiprocs_per_machine")


def resolve_target(settings: Settings, name: str) -> TargetConfig:
    target = settings.targets.get(name)
    if target is None:
        known = ", ".join(sorted(settings.targets)) or "(none configured)"
        raise TaskError(
            [
                Issue(
                    code="unknown_target",
                    message=f"unknown target {name!r}",
                    field="target",
                    hint=f"use one of: {known}",
                )
            ],
            status=422,
        )
    return target


def role_issues(task: Task, target: TargetConfig) -> list[Issue]:
    """One error per required code role the target does not map to a code. Optional roles
    (`Task.optional_code_roles`) may stay unmapped."""
    optional = set(task.optional_code_roles)
    return [
        Issue(
            code="missing_role_code",
            message=(
                f"target {target.name!r} has no code for role {role!r}, which {task.id} needs"
            ),
            field="target",
            hint=(
                f"add `{role}: <label>@{target.computer}` under targets.{target.name}.codes "
                "in the operator config"
            ),
        )
        for role in task.code_roles
        if role not in target.codes and role not in optional
    ]


def load_codes(task: Task, target: TargetConfig) -> dict[str, AbstractCode]:
    """Load the code for each role of `task` on `target`. Unmapped optional roles are left out.
    Calls AiiDA: run on the worker thread."""
    from aiida.common.exceptions import MultipleObjectsError, NotExistent
    from aiida.orm import load_code

    issues = role_issues(task, target)
    if issues:
        raise TaskError(issues)
    codes: dict[str, AbstractCode] = {}
    for role in task.code_roles:
        if role not in target.codes:
            continue
        label = target.codes[role]
        try:
            codes[role] = load_code(label)
        except (NotExistent, MultipleObjectsError) as exc:
            issues.append(
                Issue(
                    code="code_not_found",
                    message=(
                        f"code {label!r} for role {role!r} on target {target.name!r} "
                        f"cannot be loaded: {exc}"
                    ),
                    field="target",
                    hint="check the code label in the operator config and `verdi code list`",
                )
            )
    if issues:
        raise TaskError(issues)
    return codes


def load_computer(target: TargetConfig) -> Computer:
    """The AiiDA computer of `target`. Calls AiiDA: run on the worker thread. Raises TaskError
    `unknown_computer` when the computer is not in the profile."""
    from aiida.common.exceptions import NotExistent
    from aiida.orm import load_computer as load

    try:
        return load(target.computer)
    except NotExistent:
        raise TaskError(
            [
                Issue(
                    code="unknown_computer",
                    message=(
                        f"target {target.name!r} names computer {target.computer!r}, which is "
                        "not in the AiiDA profile"
                    ),
                    field="target",
                    hint="create the computer (`aiida-tasks compute apply`) or fix the operator "
                    "config",
                )
            ],
            status=422,
        ) from None


def transport_type(target: TargetConfig) -> str:
    """The transport type of the target's computer (`core.local`, `core.ssh`, ...). Calls AiiDA:
    run on the worker thread. Raises TaskError `unknown_computer` when the computer is not in the
    profile."""
    return load_computer(target).transport_type


def computer_record(computer: Computer) -> dict[str, str]:
    """The identity of a computer an approval pins: `label`, `uuid`, `hostname`, `scheduler_type`
    and `workdir`, so a computer re-created, or edited in place to run elsewhere, is a
    difference."""
    return {
        "label": computer.label,
        "uuid": computer.uuid,
        "hostname": computer.hostname,
        "scheduler_type": computer.scheduler_type,
        "workdir": computer.get_workdir(),
    }


def code_records(codes: dict[str, AbstractCode]) -> dict[str, str]:
    """Code role -> uuid of the loaded code."""
    return {role: code.uuid for role, code in codes.items()}


def step_options(task: Task, inputs: Any, target: TargetConfig) -> dict[str, dict[str, Any]]:
    """Code role -> scheduler options for a step, as `Task.scheduler_options` gives them, as plain
    JSON. Raises TaskError `invalid_options` for a value the options cannot take."""
    try:
        options = task.scheduler_options(inputs, target)
    except ValueError as exc:
        raise TaskError(
            [
                Issue(
                    code="invalid_options",
                    message=f"{task.id}: {exc}",
                    hint="change the scheduler inputs of the step",
                )
            ],
            status=422,
        ) from exc
    return json.loads(json.dumps(options))


def _role_entry(target: TargetConfig, role: str) -> dict[str, Any]:
    if role in target.resources:
        return copy.deepcopy(target.resources[role])
    return copy.deepcopy(target.resources.get(DEFAULT_RESOURCES_KEY, {}))


def resource_options(target: TargetConfig, role: str, **overrides: Any) -> dict[str, Any]:
    """Scheduler resources for `role` on `target`: the role's entry, else `default`, else empty,
    then `overrides`. Returns a new dict; the target config is never mutated."""
    return {**_role_entry(target, role), **overrides}


def metadata_options(
    target: TargetConfig, role: str, *, omp_threads: int | None = None, **overrides: Any
) -> dict[str, Any]:
    """AiiDA `metadata.options` for a process on `role` of `target`.

    The operator's flat entry is split: RESOURCE_KEYS go under `resources`, every other key is a
    top-level option. `overrides` may only name OVERRIDABLE keys (None is ignored). `omp_threads`
    adds an OMP_NUM_THREADS export to the operator's `prepend_text`. Callers never supply
    prepend_text. Returns a new dict; the target config is never mutated.
    """
    bad = sorted(key for key in overrides if key not in OVERRIDABLE)
    if bad:
        raise ValueError(f"not overridable: {', '.join(bad)} (allowed: {', '.join(OVERRIDABLE)})")
    options = _role_entry(target, role)
    resources = {key: options.pop(key) for key in RESOURCE_KEYS if key in options}
    for key, value in overrides.items():
        if value is None:
            continue
        _positive_int(key, value)
        if key in RESOURCE_KEYS:
            resources[key] = value
        else:
            options[key] = value
    if omp_threads is not None:
        _positive_int("omp_threads", omp_threads)
        line = f"export OMP_NUM_THREADS={omp_threads}"
        existing = options.get("prepend_text")
        options["prepend_text"] = f"{existing}\n{line}" if existing else line
    return {"resources": resources, **options}


def _positive_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
