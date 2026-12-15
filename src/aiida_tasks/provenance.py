"""What the service records about a run: the environment record and the extras stamped on a process.

`environment_record` describes the software the service runs in (installed versions, the lock and
the image, the loaded task set) and is computed once at service start. `environment_node` stores
one `orm.Dict` per distinct record. `stamps` builds the extras every submitted process carries, so
a process answers who ran what, under which approval, with which protocol and in which environment.
Nothing here submits; `execution.py` applies the stamps. Everything except `environment_record`
and `stamps` runs on the worker thread.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
from collections.abc import Iterator
from dataclasses import dataclass, field
from importlib.metadata import Distribution, PackageNotFoundError, distribution, entry_points
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from aiida import orm
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from aiida_tasks.config import Settings
from aiida_tasks.plans import PlanRecord
from aiida_tasks.registry import ENTRY_POINT_GROUP, UNKNOWN_DISTRIBUTION, Registry

log = logging.getLogger(__name__)

LOCK_PATH_ENV = "AIIDA_TASKS_LOCK_PATH"
IMAGE_DIGEST_ENV = "AIIDA_TASKS_IMAGE_DIGEST"
ENV_HASH_EXTRA = "env_hash"
TRUST_REGISTERED = "registered"
CORE_PACKAGES = ("aiida-core", "aiida-tasks")
PLUGIN_GROUP_PREFIX = "aiida."
SKIPPED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "build",
        "dist",
        "node_modules",
    }
)
SKIPPED_DIR_SUFFIX = ".egg-info"
SKIPPED_FILE_SUFFIX = ".pyc"


# ---- the environment record --------------------------------------------------------------


def environment_record(settings: Settings, registry: Registry) -> dict[str, Any]:
    """The software environment as plain JSON, without timestamps so that it hashes stably.

    `packages` maps each distribution name (normalised) to `{"version"}`, plus `editable: true`
    and `source_sha256` for an editable install, or to None when the distribution is not
    installed. The packages are aiida-core, aiida-tasks, every distribution providing a loaded
    task or an `aiida_tasks.tasks` entry point and `settings.environment_packages`; their direct
    requirements (markers evaluated, extras ignored); and the direct requirements of each of those
    that is itself an AiiDA plugin, so libraries used on the plugin side are caught.
    `lock_sha256` and `image_digest` come from `$AIIDA_TASKS_LOCK_PATH` and
    `$AIIDA_TASKS_IMAGE_DIGEST` and are None when unset.
    """
    image_digest = os.environ.get(IMAGE_DIGEST_ENV) or None
    if image_digest is None:
        log.warning("%s is not set: the environment record names no image", IMAGE_DIGEST_ENV)
    return {
        "python_version": platform.python_version(),
        "packages": {
            name: _package(name)
            for name in sorted(_package_names(settings.environment_packages, registry))
        },
        "lock_sha256": _lock_sha256(),
        "image_digest": image_digest,
        "taskset_hash": registry.taskset_hash,
    }


def _package_names(extra: list[str] | None, registry: Registry) -> set[str]:
    roots = {canonicalize_name(name) for name in (*CORE_PACKAGES, *(extra or []))}
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        if ep.dist is not None:
            roots.add(canonicalize_name(ep.dist.name))
    for task in registry.list():
        dist = registry.distribution(task)
        if dist != UNKNOWN_DISTRIBUTION:
            roots.add(canonicalize_name(dist[0]))
    direct = roots | {name for root in roots for name in _requirements(root)}
    plugin_side = {name for pkg in direct if _is_plugin(pkg) for name in _requirements(pkg)}
    return direct | plugin_side


def _requirements(name: str) -> Iterator[str]:
    dist = _distribution(name)
    for text in (dist.requires if dist is not None else None) or []:
        requirement = Requirement(text)
        if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
            yield canonicalize_name(requirement.name)


def _is_plugin(name: str) -> bool:
    dist = _distribution(name)
    return dist is not None and any(
        ep.group.startswith(PLUGIN_GROUP_PREFIX) for ep in dist.entry_points
    )


def _distribution(name: str) -> Distribution | None:
    try:
        return distribution(name)
    except PackageNotFoundError:
        return None


def _package(name: str) -> dict[str, Any] | None:
    dist = _distribution(name)
    if dist is None:
        return None
    record: dict[str, Any] = {"version": dist.version}
    source = _editable_source(dist)
    if source is not None:
        record["editable"] = True
        record["source_sha256"] = _tree_sha256(source)
    return record


def _editable_source(dist: Distribution) -> Path | None:
    """The source directory of an editable install (PEP 610 `direct_url.json`), else None."""
    text = dist.read_text("direct_url.json")
    if text is None:
        return None
    try:
        direct = json.loads(text)
    except ValueError:
        return None
    if not direct.get("dir_info", {}).get("editable"):
        return None
    parsed = urlparse(direct.get("url", ""))
    return Path(unquote(parsed.path)) if parsed.scheme == "file" else None


def _tree_sha256(root: Path) -> str | None:
    """sha256 over the relative path and content hash of every file below `root`, sorted by path,
    except version-control, environment, cache and build directories (`SKIPPED_DIRS`,
    `*.egg-info`) and `*.pyc` files. None when the tree cannot be read."""
    digest = hashlib.sha256()
    try:
        for path in sorted(_source_files(root)):
            relative = path.relative_to(root).as_posix()
            digest.update(f"{relative}\0{_file_sha256(path)}\n".encode())
    except OSError:
        log.warning("cannot hash the editable source tree %s", root)
        return None
    return digest.hexdigest()


def _source_files(root: Path) -> Iterator[Path]:
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIPPED_DIRS and not d.endswith(SKIPPED_DIR_SUFFIX)]
        for name in files:
            path = Path(current, name)
            if not name.endswith(SKIPPED_FILE_SUFFIX) and path.is_file():
                yield path


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _lock_sha256() -> str | None:
    path = os.environ.get(LOCK_PATH_ENV)
    if not path:
        return None
    try:
        return _file_sha256(Path(path))
    except OSError:
        log.warning("cannot read the lock file %s named by %s", path, LOCK_PATH_ENV)
        return None


# ---- the environment node ----------------------------------------------------------------


def environment_hash(record: dict[str, Any]) -> str:
    """sha256 of the canonical JSON of `record` (sorted keys, compact separators)."""
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def environment_node(record: dict[str, Any]) -> orm.Dict:
    """The stored Dict holding `record`: the existing one with the same `env_hash` extra, else a
    new one. One node per distinct environment, reused by every process."""
    key = environment_hash(record)
    qb = orm.QueryBuilder()
    qb.append(orm.Dict, filters={f"extras.{ENV_HASH_EXTRA}": key}, tag="env")
    found = qb.first(flat=True)
    if found is not None:
        return found
    node = orm.Dict(record)
    node.base.extras.set(ENV_HASH_EXTRA, key)
    return node.store()


# ---- the stamps --------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskRecord:
    """What the kernel knows about the task behind a step when it submits it.

    `pins` are the task's declared pins. `recorded` is what the task recorded while building
    (`BuildContext.provenance`: `protocol`, `overrides`, `clean_workdir`).
    """

    task_id: str
    version: int
    fingerprint: str
    pins: dict[str, Any] = field(default_factory=dict)
    recorded: dict[str, Any] = field(default_factory=dict)


def stamps(
    settings: Settings,
    plan: PlanRecord,
    step: int,
    approval_uuid: str | None,
    env_uuid: str | None,
    task_record: TaskRecord,
) -> dict[str, Any]:
    """The extras of the process for step `step` of `plan`. Every value is plain JSON; what does
    not exist is None.

    Keys: `workspace`, `investigation`, `session` (the proposing session id), `plan_id`, `step`,
    `correlation_id`, `task_id`, `task_version`, `fingerprint`, `approval` (uuid of the approval
    node), `policy_mode`, `trust` (always "registered" in Phase 1), `note` (the step's note),
    `protocol`, `overrides`, `clean_workdir`, `pins` and `environment` (uuid of the environment
    node).

    `protocol` is the protocol name the task built from, None for a task that has none.
    `overrides` is what the task applied on top of the protocol, as a dict (AiiDA nodes appear as
    `{"uuid": ...}`). A task without a protocol records the values it chose itself there instead,
    for example the integrator settings it defaulted. `clean_workdir` is what the target config
    set on the process (True or False), "unsupported" when the process has no such input, and None
    when the task did not record it. Crash recovery finds a process by its
    `plan_id` and `step` extras, so those two keep their meaning.
    """
    spec = plan.spec["steps"][step]
    recorded = task_record.recorded
    return {
        "workspace": settings.workspace,
        "investigation": plan.investigation,
        "session": plan.session_id,
        "plan_id": plan.plan_id,
        "step": step,
        "correlation_id": plan.correlation_id,
        "task_id": task_record.task_id,
        "task_version": task_record.version,
        "fingerprint": task_record.fingerprint,
        "approval": approval_uuid,
        "policy_mode": settings.policy_mode,
        "trust": TRUST_REGISTERED,
        "note": spec.get("note"),
        "protocol": recorded.get("protocol"),
        "overrides": _plain(recorded.get("overrides")),
        "clean_workdir": recorded.get("clean_workdir"),
        "pins": _plain(task_record.pins),
        "environment": env_uuid,
    }


def _plain(value: Any) -> Any:
    """`value` as plain JSON: containers copied, AiiDA nodes as `{"uuid"}`, numpy scalars as
    Python numbers, anything else as its string."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, set | frozenset):
        return [_plain(item) for item in sorted(value, key=str)]
    if isinstance(value, orm.Node):
        return {"uuid": value.uuid}
    if hasattr(value, "item"):
        return _plain(value.item())
    return str(value)
