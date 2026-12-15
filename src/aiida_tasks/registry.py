"""Plugin discovery through the `aiida_tasks.tasks` and `aiida_tasks.views` entry-point groups.

Tasks are keyed by (id, version) and every version must be named explicitly. Each task gets a
fingerprint over its declarations and the distribution that provided it. A broken entry point is
delisted and logged, never fatal. An entry point whose class reports `is_available() == False` is
skipped and logged, not delisted. Entry points that claim the same key are all delisted, so
shadowing never picks a winner. YAML task manifests (packaged, from the operator's `tasks_dir`, or
given) load beside the entry points and share the same rules.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import sys
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from aiida_tasks.models import Issue, TaskError
from aiida_tasks.task import Task, View

log = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "aiida_tasks.tasks"
VIEW_ENTRY_POINT_GROUP = "aiida_tasks.views"
UNKNOWN_DISTRIBUTION = ("unknown", "0")
PACKAGED_MANIFESTS_DIR = Path(__file__).parent / "tasks" / "manifests"


@dataclass(frozen=True)
class _TaskEntry:
    task: Task
    distribution: tuple[str, str]
    fingerprint: str


class Skipped(Exception):
    """An entry point whose class is not available here, so it is not an error."""


def clear_entry_point_cache() -> None:
    """Make newly installed or removed plugins visible to a running process.

    Drops the import finder caches and, when AiiDA's entry-point module is already loaded, its
    cached entry-point lists. Never imports AiiDA.
    """
    importlib.invalidate_caches()
    module = sys.modules.get("aiida.plugins.entry_point")
    for name in ("eps", "eps_select"):
        cached = getattr(module, name, None)
        clear = getattr(cached, "cache_clear", None)
        if callable(clear):
            clear()


def entry_point_available(group: str, name: str) -> bool:
    """True iff an entry point named `name` is installed in `group`."""
    return any(ep.name == name for ep in entry_points(group=group))


class Registry:
    """Every loadable task, one instance per (id, version).

    `entries` replaces the installed entry points when given (objects with `name`, `load()`
    and `dist`). YAML manifests come from the packaged ones (only when `entries` is not given and
    `group` is `ENTRY_POINT_GROUP`), the `*.yaml` files of `tasks_dir`, and `manifests`. Entries
    that fail to load, or that share an (id, version) with another, are recorded in `delisted` and
    skipped. Entries whose task is unavailable are recorded in `skipped`.
    """

    def __init__(
        self,
        group: str = ENTRY_POINT_GROUP,
        entries: Iterable[Any] | None = None,
        *,
        tasks_dir: Path | None = None,
        manifests: Iterable[Path] | None = None,
    ) -> None:
        self._group = group
        self._entries = None if entries is None else list(entries)
        self._tasks_dir = tasks_dir
        self._manifests = [Path(path) for path in manifests or ()]
        self._load()

    def reload(self) -> None:
        """Discover everything again: entry points (after clearing the caches), the packaged
        manifests, `tasks_dir` and the given manifests. Fingerprints are recomputed."""
        clear_entry_point_cache()
        self._load()

    def _load(self) -> None:
        self.delisted = {}
        self.skipped = {}
        sources = list(
            self._entries if self._entries is not None else entry_points(group=self._group)
        )
        paths = (
            _manifest_paths(PACKAGED_MANIFESTS_DIR)
            if self._entries is None and self._group == ENTRY_POINT_GROUP
            else []
        )
        if self._tasks_dir is not None:
            if self._tasks_dir.is_dir():
                paths += _manifest_paths(self._tasks_dir)
            else:
                log.warning("tasks_dir %s is not a directory; loaded no manifests", self._tasks_dir)
        paths += self._manifests
        if paths:
            from aiida_tasks.tasks.declarative import manifest_entries

            sources += manifest_entries(paths)
        found = _discover(sources, _load_task, self.delisted, self.skipped)
        self._tasks: dict[str, dict[int, _TaskEntry]] = {}
        for (task_id, version), entry in found.items():
            self._tasks.setdefault(task_id, {})[version] = entry

    def get(self, task_id: str, version: int) -> Task:
        return self._entry(task_id, version).task

    def list(self) -> list[Task]:
        """Every loaded task, sorted by id then version."""
        return [
            self._tasks[task_id][version].task
            for task_id in sorted(self._tasks)
            for version in sorted(self._tasks[task_id])
        ]

    def fingerprint(self, task: Task) -> str:
        return self._entry(task.id, task.version).fingerprint

    def distribution(self, task: Task) -> tuple[str, str]:
        return self._entry(task.id, task.version).distribution

    @property
    def taskset_hash(self) -> str:
        """sha256 over the sorted `id:version:fingerprint` lines of the loaded tasks."""
        entries = sorted(
            f"{task.id}:{task.version}:{self.fingerprint(task)}" for task in self.list()
        )
        return hashlib.sha256("\n".join(entries).encode()).hexdigest()

    def _entry(self, task_id: str, version: int) -> _TaskEntry:
        versions = self._tasks.get(task_id)
        if not versions:
            raise TaskError(
                [
                    Issue(
                        code="unknown_task",
                        message=f"no task {task_id!r}",
                        field="task_id",
                        hint="call search_tasks to list the available task ids",
                    )
                ],
                status=404,
            )
        if version not in versions:
            raise TaskError(
                [
                    Issue(
                        code="unknown_task_version",
                        message=f"{task_id!r} has no version {version}",
                        field="version",
                        hint=f"use one of the loaded versions: {sorted(versions)}",
                    )
                ],
                status=404,
            )
        return versions[version]


class ViewRegistry:
    """Every loadable view, one instance per name. Loaded and delisted like `Registry`."""

    def __init__(
        self, group: str = VIEW_ENTRY_POINT_GROUP, entries: Iterable[Any] | None = None
    ) -> None:
        self._group = group
        self._entries = None if entries is None else list(entries)
        self._load()

    def reload(self) -> None:
        """Discover the views again, after clearing the entry-point caches."""
        clear_entry_point_cache()
        self._load()

    def _load(self) -> None:
        self.delisted = {}
        self.skipped = {}
        self._views: dict[str, View] = _discover(
            self._entries if self._entries is not None else entry_points(group=self._group),
            _load_view,
            self.delisted,
            self.skipped,
        )

    def get(self, name: str) -> View:
        if name not in self._views:
            raise TaskError(
                [
                    Issue(
                        code="unknown_view",
                        message=f"no view {name!r}",
                        field="name",
                        hint=f"use one of the loaded views: {sorted(self._views)}",
                    )
                ],
                status=404,
            )
        return self._views[name]

    def list(self) -> list[View]:
        return [self._views[name] for name in sorted(self._views)]

    def for_node(self, node: Any) -> list[View]:
        """The views that can render `node`. A view whose `applies` raises is logged and skipped."""
        found = []
        for view in self.list():
            try:
                if view.applies(node):
                    found.append(view)
            except Exception:
                log.warning("view %s failed on node; skipped", view.name, exc_info=True)
        return found


def _discover[K: Hashable, V](
    entries: Iterable[Any],
    build: Callable[[Any], tuple[K, V]],
    delisted: dict[str, str],
    skipped: dict[str, str],
) -> dict[K, V]:
    """Build every entry, then keep only keys that exactly one entry claims."""
    claims: dict[K, list[tuple[str, V]]] = {}
    for ep in entries:
        try:
            key, value = build(ep)
        except Skipped as exc:
            skipped[ep.name] = str(exc)
            log.info("skipped entry point %s: %s", ep.name, exc)
            continue
        except Exception as exc:
            _delist(delisted, ep.name, exc)
            continue
        claims.setdefault(key, []).append((ep.name, value))
    kept: dict[K, V] = {}
    for key, found in claims.items():
        if len(found) > 1:
            names = ", ".join(name for name, _ in found)
            for name, _ in found:
                _delist(delisted, name, ValueError(f"duplicate {key!r} claimed by: {names}"))
        else:
            kept[key] = found[0][1]
    return kept


def _manifest_paths(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.yaml")) if directory.is_dir() else []


def _delist(delisted: dict[str, str], name: str, exc: Exception) -> None:
    delisted[name] = f"{type(exc).__name__}: {exc}"
    log.warning("delisted entry point %s: %s", name, delisted[name], exc_info=exc)


def _load_task(ep: Any) -> tuple[tuple[str, int], _TaskEntry]:
    cls = ep.load()
    if isinstance(cls, type) and issubclass(cls, Task) and not cls.is_available():
        raise Skipped(f"{cls.__name__} is unavailable (optional plugin not installed)")
    task = _instantiate(cls)
    distribution = _distribution(ep)
    extra = getattr(ep, "fingerprint_extra", None)
    entry = _TaskEntry(task, distribution, _fingerprint(task, distribution, extra))
    return (task.id, task.version), entry


def _load_view(ep: Any) -> tuple[str, View]:
    cls = ep.load()
    if not (isinstance(cls, type) and issubclass(cls, View)):
        raise TypeError(f"{cls!r} is not a View subclass")
    if not cls.is_available():
        raise Skipped(f"{cls.__name__} is unavailable (optional plugin not installed)")
    if not isinstance(getattr(cls, "name", None), str) or not cls.name:
        raise TypeError(f"{cls.__name__} must define a non-empty string name")
    return cls.name, cls()


def _instantiate(cls: object) -> Task:
    if not (isinstance(cls, type) and issubclass(cls, Task)):
        raise TypeError(f"{cls!r} is not a Task subclass")
    if not isinstance(getattr(cls, "id", None), str) or not isinstance(
        getattr(cls, "version", None), int
    ):
        raise TypeError(f"{cls.__name__} must define string id and integer version")
    if not (isinstance(cls.input_model, type) and issubclass(cls.input_model, BaseModel)):
        raise TypeError(f"{cls.__name__}.input_model must be a pydantic BaseModel subclass")
    if not isinstance(cls.output_types, dict):
        raise TypeError(f"{cls.__name__}.output_types must be a dict")
    if not callable(getattr(cls, "process_class", None)):
        raise TypeError(f"{cls.__name__} must define process_class")
    if not isinstance(cls.usage, str):
        raise TypeError(f"{cls.__name__}.usage must be a string")
    if not all(isinstance(example, dict) for example in cls.examples):
        raise TypeError(f"{cls.__name__}.examples must be a tuple of dicts")
    return cls()


def _distribution(ep: Any) -> tuple[str, str]:
    dist = getattr(ep, "dist", None)
    if dist is None:
        return UNKNOWN_DISTRIBUTION
    return dist.name, dist.version


def _fingerprint(
    task: Task, distribution: tuple[str, str], extra: dict[str, Any] | None = None
) -> str:
    """Over the declarations that decide what runs. `usage` and `examples` are documentation and
    are left out, so editing them never invalidates an approval."""
    payload: dict[str, Any] = {
        "id": task.id,
        "version": task.version,
        "input_schema": task.input_model.model_json_schema(),
        "output_types": task.output_types,
        "quantities": list(task.quantities),
        "code_roles": list(task.code_roles),
        "optional_code_roles": list(task.optional_code_roles),
        "structure_field": task.structure_field,
        "supercell_field": task.supercell_field,
        "ref_fields": task.ref_fields,
        "allowlisted_fields": task.allowlisted_fields,
        "targets": list(task.targets),
        "pins": task.pins,
        "distribution": {"name": distribution[0], "version": distribution[1]},
    }
    if extra is not None:
        payload["manifest"] = extra
    try:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{task.id}: fingerprint declarations are not plain JSON: {exc}") from exc
    return hashlib.sha256(canonical.encode()).hexdigest()
