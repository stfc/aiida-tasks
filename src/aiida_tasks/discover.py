"""Draft `config.yaml` and `policy.yaml` from an existing AiiDA profile.

Each computer in the profile becomes a target, and its codes are mapped onto the code roles that
the loaded tasks declare: first by the code's `default_calc_job_plugin` against each task's
`role_plugins` pattern, then by a code labelled exactly as the role. A task is enabled in the
policy on a target when the task may run there and every role it requires is mapped. The result
is a starting point for the operator, who still sets the approver token hash and reviews limits.
Nothing is written here; `render_config_yaml` and `render_policy_yaml` return text.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from aiida_tasks.config import PLACEHOLDER_SHA256
from aiida_tasks.policy import policy_key
from aiida_tasks.registry import Registry
from aiida_tasks.task import Task

PRESET_POLICY = Path(__file__).parent / "presets" / "policy.example.yaml"
LOCAL_COMPUTER = "localhost"
LOCAL_TARGET = "local"
DEFAULT_RESOURCES = {"num_machines": 1, "num_mpiprocs_per_machine": 1}


@dataclass
class DiscoveryReport:
    """What a profile offers. `targets` maps a target name to `{"computer", "codes"}`, where
    `codes` is role -> code full label. `enabled_tasks` maps `task_id@version` to a policy entry
    (`targets`, `default_target`, `limits`, `allow`). `excluded_tasks` and `skipped_tasks` map a
    task (or entry point) to the reason it is left out. `unmapped_roles` maps each declared role
    that no target maps to the plugin patterns that would match a code for it."""

    profile: str
    targets: dict[str, dict[str, Any]] = field(default_factory=dict)
    enabled_tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    excluded_tasks: dict[str, str] = field(default_factory=dict)
    unmapped_roles: dict[str, list[str]] = field(default_factory=dict)
    skipped_tasks: dict[str, str] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "targets": self.targets,
            "unmapped_roles": self.unmapped_roles,
            "enabled_tasks": self.enabled_tasks,
            "excluded_tasks": self.excluded_tasks,
            "skipped_tasks": self.skipped_tasks,
        }


def resolve_profile_name(profile: str | None) -> str:
    """`profile` when non-empty, else the name of AiiDA's default profile.

    Raises:
        ValueError: No profile is given and none is configured as the default.
    """
    if profile:
        return profile
    from aiida.manage.configuration import get_config

    try:
        name = get_config().default_profile_name
    except Exception as exc:
        raise ValueError(f"cannot read the AiiDA configuration: {exc}") from exc
    if not name:
        raise ValueError("no profile named and AiiDA has no default profile")
    return name


def discover_profile(
    profile: str | None = None, *, registry: Registry | None = None, load: bool = True
) -> DiscoveryReport:
    """Inspect a profile's computers and codes against the loaded tasks.

    With `load`, the named (or default) profile is loaded, which is a no-op when it is the one
    already loaded. Without it the currently loaded profile is inspected and `profile` is ignored.

    Raises:
        ValueError: The profile cannot be resolved or loaded, or none is loaded.
    """
    from aiida import load_profile, orm
    from aiida.manage.configuration import get_profile

    if load:
        name = resolve_profile_name(profile)
        try:
            load_profile(name)
        except Exception as exc:
            raise ValueError(f"cannot load AiiDA profile {name!r}: {exc}") from exc
    active = get_profile()
    if active is None:
        raise ValueError("no AiiDA profile is loaded")
    registry = registry or Registry()
    tasks = registry.list()
    report = DiscoveryReport(profile=active.name, skipped_tasks=dict(registry.skipped))

    roles = sorted({role for task in tasks for role in task.code_roles})
    patterns = _role_patterns(tasks)
    computers = sorted(orm.Computer.collection.all(), key=lambda c: (c.label, c.pk))
    codes: dict[int, list[Any]] = {}
    for code in orm.Code.collection.all():
        computer = getattr(code, "computer", None)
        if computer is not None:
            codes.setdefault(computer.pk, []).append(code)
    labels = {computer.label for computer in computers}
    for computer in computers:
        mapped = _map_codes(
            sorted(codes.get(computer.pk, []), key=lambda c: (c.label, c.pk)), roles, patterns
        )
        is_local = computer.label == LOCAL_COMPUTER
        if mapped or is_local:
            name = LOCAL_TARGET if is_local and LOCAL_TARGET not in labels else computer.label
            report.targets[name] = {"computer": computer.label, "codes": mapped}
    if not report.targets and computers:
        report.targets[computers[0].label] = {"computer": computers[0].label, "codes": {}}

    mapped_roles = {role for target in report.targets.values() for role in target["codes"]}
    report.unmapped_roles = {
        role: patterns.get(role, []) for role in roles if role not in mapped_roles
    }
    _enable_tasks(report, tasks)
    return report


def render_config_yaml(report: DiscoveryReport, base_dir: Path) -> str:
    """A `config.yaml` for the report's profile and targets, with its files under `base_dir`."""
    data: dict[str, Any] = {
        "profile": report.profile,
        "workspace": "default",
        "policy_mode": "locked",
        "plan_db": str(base_dir / "plans.sqlite"),
        "policy_path": str(base_dir / "policy.yaml"),
        "agent_token_file": str(base_dir / "agent.token"),
        "approver_token_sha256": PLACEHOLDER_SHA256,
        "targets": {
            name: {
                "computer": target["computer"],
                "codes": dict(target["codes"]),
                "resources": {"default": dict(DEFAULT_RESOURCES)},
            }
            for name, target in report.targets.items()
        },
    }
    header = (
        f"# Generated from AiiDA profile {report.profile!r} by `aiida-tasks init-config "
        "--from-profile`.\n"
        "# approver_token_sha256 is a placeholder: set it with `aiida-tasks approver-token "
        "--config <this file>`.\n"
        "# Review the targets: add scheduler resources, queues and max_concurrent.\n"
    )
    return header + yaml.safe_dump(data, sort_keys=False)


def render_policy_yaml(report: DiscoveryReport) -> str:
    """A `policy.yaml` that enables the report's runnable tasks."""
    header = (
        f"# Generated from AiiDA profile {report.profile!r} by `aiida-tasks init-config "
        "--from-profile`.\n"
        "# Only tasks whose required code roles are mapped on a target are enabled. Review the "
        "limits and allowlists.\n"
    )
    return header + yaml.safe_dump({"tasks": report.enabled_tasks}, sort_keys=False)


def _role_patterns(tasks: list[Task]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for task in tasks:
        for role, pattern in task.role_plugins.items():
            if pattern not in found.setdefault(role, []):
                found[role].append(pattern)
    return found


def _map_codes(
    codes: list[Any], roles: list[str], patterns: dict[str, list[str]]
) -> dict[str, str]:
    """Role -> code full label for the codes of one computer, given in a deterministic order."""
    mapped: dict[str, str] = {}
    for code in codes:
        plugin = code.default_calc_job_plugin
        if not plugin:
            continue
        for role in roles:
            if role not in mapped and any(
                fnmatch.fnmatch(plugin, pattern) for pattern in patterns.get(role, [])
            ):
                mapped[role] = code.full_label
    for code in codes:
        if code.label in roles and code.label not in mapped:
            mapped[code.label] = code.full_label
    return mapped


def _enable_tasks(report: DiscoveryReport, tasks: list[Task]) -> None:
    preset = yaml.safe_load(PRESET_POLICY.read_text()).get("tasks", {})
    for task in tasks:
        key = policy_key(task.id, task.version)
        required = set(task.code_roles) - set(task.optional_code_roles)
        usable = [name for name in sorted(report.targets) if name in task.targets]
        matching = [n for n in usable if required <= set(report.targets[n]["codes"])]
        if not matching:
            report.excluded_tasks[key] = _exclusion_reason(task, report, usable, required)
            continue
        default = LOCAL_TARGET if LOCAL_TARGET in matching else matching[0]
        entry = preset.get(key, {})
        allowlists = set(task.allowlisted_fields.values())
        if "limits" in entry:
            limits = {k: v for k, v in entry["limits"].items() if k in task.quantities}
        elif "calcjobs" in task.quantities:
            limits = {"calcjobs": 1 if task.code_roles else 0}
        else:
            limits = {}
        allow = {name: list(entry.get("allow", {}).get(name, [])) for name in sorted(allowlists)}
        report.enabled_tasks[key] = {
            "targets": matching,
            "default_target": default,
            "limits": limits,
            "allow": allow,
        }


def _exclusion_reason(
    task: Task, report: DiscoveryReport, usable: list[str], required: set[str]
) -> str:
    if not usable:
        return (
            f"none of the task's targets {list(task.targets)} is among the discovered targets "
            f"{sorted(report.targets)}"
        )
    parts = []
    for name in usable:
        missing = sorted(required - set(report.targets[name]["codes"]))
        parts.append(f"target {name!r} lacks code role(s) {missing}")
    return "; ".join(parts)
