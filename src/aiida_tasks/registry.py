"""Task discovery through the `aiida_tasks.tasks` entry-point group (handoff section 7)."""

from __future__ import annotations

import hashlib
import logging
from importlib.metadata import entry_points

from aiida_tasks.models import Issue, TaskError
from aiida_tasks.tasks.base import Task

log = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "aiida_tasks.tasks"


class Registry:
    """Every loadable task, one instance per (id, version).

    Entry points are loaded when the registry is built. One that fails to load, or that
    duplicates an (id, version) already loaded, is recorded in `delisted` and skipped.
    """

    def __init__(self, group: str = ENTRY_POINT_GROUP) -> None:
        self.delisted: dict[str, str] = {}
        self._tasks: dict[str, dict[int, Task]] = {}
        for ep in entry_points(group=group):
            try:
                task = _instantiate(ep.load())
            except Exception as exc:
                self._delist(ep.name, exc)
                continue
            versions = self._tasks.setdefault(task.id, {})
            if task.version in versions:
                self._delist(ep.name, ValueError(f"duplicate {task.id} version {task.version}"))
                continue
            versions[task.version] = task

    def get(self, task_id: str, version: int | None = None) -> Task:
        """The given version, or the highest loaded version when `version` is None."""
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
        if version is None:
            return versions[max(versions)]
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

    def list(self) -> list[Task]:
        """Every loaded task, sorted by id then version."""
        return [
            self._tasks[task_id][version]
            for task_id in sorted(self._tasks)
            for version in sorted(self._tasks[task_id])
        ]

    @property
    def taskset_hash(self) -> str:
        """sha256 over the sorted `id:version` lines of the loaded tasks."""
        entries = sorted(f"{task.id}:{task.version}" for task in self.list())
        return hashlib.sha256("\n".join(entries).encode()).hexdigest()

    def _delist(self, name: str, exc: Exception) -> None:
        self.delisted[name] = f"{type(exc).__name__}: {exc}"
        log.warning("delisted task entry point %s: %s", name, self.delisted[name], exc_info=exc)


def _instantiate(cls: object) -> Task:
    if not (isinstance(cls, type) and issubclass(cls, Task)):
        raise TypeError(f"{cls!r} is not a Task subclass")
    if not isinstance(getattr(cls, "id", None), str) or not isinstance(
        getattr(cls, "version", None), int
    ):
        raise TypeError(f"{cls.__name__} must define string id and integer version")
    return cls()
