"""Operator policy: per `task_id@version` targets, limits and allowlists.

Limits and allowlists are hard gates. Their values come only from this file, never from a task.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from pathlib import Path
from typing import Any

import yaml
from pydantic import field_validator, model_validator

from aiida_tasks.models import Issue, Model, TaskError
from aiida_tasks.task import Prediction, Task

LIMIT_EXCEEDED = "limit_exceeded"
_KEY = re.compile(r"^(?P<task_id>[^@\s]+)@(?P<version>\d+)$")


def policy_key(task_id: str, version: int) -> str:
    return f"{task_id}@{version}"


def _not_in_policy(task_id: str, version: int) -> Issue:
    key = policy_key(task_id, version)
    return Issue(
        code="task_not_in_policy",
        message=f"the policy has no entry for {key!r}",
        field="version",
        hint=f"add a {key!r} entry under tasks: in the policy file, or propose a version "
        "that has one",
    )


class TaskPolicy(Model):
    targets: list[str]
    default_target: str
    limits: dict[str, float] = {}
    allow: dict[str, list[str]] = {}

    @field_validator("limits")
    @classmethod
    def _limits_are_not_negative(cls, value: dict[str, float]) -> dict[str, float]:
        for name, limit in value.items():
            if limit < 0:
                raise ValueError(f"limit {name!r} must not be negative")
        return value

    @model_validator(mode="after")
    def _default_is_a_target(self) -> TaskPolicy:
        if self.default_target not in self.targets:
            raise ValueError(
                f"default target {self.default_target!r} is not in targets {self.targets}"
            )
        return self


class Policy(Model):
    tasks: dict[str, TaskPolicy] = {}

    @field_validator("tasks")
    @classmethod
    def _keys_name_a_task_version(cls, value: dict[str, TaskPolicy]) -> dict[str, TaskPolicy]:
        for key in value:
            if not _KEY.match(key):
                raise ValueError(f"policy key {key!r} must be <task_id>@<version>, e.g. x.v1@1")
        return value

    @classmethod
    def load(cls, path: str | Path) -> Policy:
        data = yaml.safe_load(Path(path).expanduser().read_text()) or {}
        return cls.model_validate(data)

    def entry(self, task_id: str, version: int) -> TaskPolicy:
        found = self.tasks.get(policy_key(task_id, version))
        if found is None:
            raise TaskError([_not_in_policy(task_id, version)])
        return found

    def check_step(
        self,
        task: Task,
        target: str,
        inputs: Any,
        prediction: Prediction | None,
    ) -> list[Issue]:
        """Hard gates for one step. Every returned issue is severity 'error'."""
        found = self.tasks.get(policy_key(task.id, task.version))
        if found is None:
            return [_not_in_policy(task.id, task.version)]
        issues: list[Issue] = []
        if target not in found.targets:
            issues.append(
                Issue(
                    code="target_not_allowed",
                    message=f"target {target!r} is not allowed for {task.id}@{task.version}",
                    field="target",
                    hint=f"use one of the allowed targets: {found.targets}",
                )
            )
        if prediction is not None:
            issues.extend(_limit_issues(found.limits, prediction))
        issues.extend(_allowlist_issues(task, found, inputs))
        return issues

    def check_targets(self, targets: Collection[str]) -> None:
        """Raises ValueError for an entry that names a target not in `targets`."""
        for key, entry in self.tasks.items():
            for name in {*entry.targets, entry.default_target}:
                if name not in targets:
                    raise ValueError(
                        f"policy entry {key!r} names target {name!r}, which is not in the "
                        f"operator config (targets: {sorted(targets)})"
                    )

    def default_target(self, task: Task) -> str:
        return self.entry(task.id, task.version).default_target

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def problems(self, registry: Any) -> list[str]:
        """Mismatches between this policy and the loaded tasks. Empty when consistent.

        `registry` is any object with `list()` returning loaded tasks.
        """
        loaded = {(task.id, task.version): task for task in registry.list()}
        found: list[str] = []
        for key, entry in self.tasks.items():
            task_id, version = key.rsplit("@", 1)
            task = loaded.get((task_id, int(version)))
            if task is None:
                found.append(f"{key}: the policy names a task version that is not loaded")
                continue
            for name in entry.limits:
                if name not in task.quantities:
                    found.append(
                        f"{key}: limit {name!r} is not a quantity the task reports "
                        f"(quantities: {list(task.quantities)})"
                    )
            allowlists = set(task.allowlisted_fields.values())
            for name in entry.allow:
                if name not in allowlists:
                    found.append(f"{key}: allowlist {name!r} is not used by any task field")
            for name in sorted(allowlists - set(entry.allow)):
                found.append(f"{key}: the task needs an allowlist {name!r}, which is missing")
            for target in entry.targets:
                if target not in task.targets:
                    found.append(f"{key}: target {target!r} is not one the task may run on")
        return found


def _limit_issues(limits: dict[str, float], prediction: Prediction) -> list[Issue]:
    issues: list[Issue] = []
    for name, limit in limits.items():
        value = prediction.quantities.get(name)
        if value is None or value <= limit:
            continue
        issues.append(
            Issue(
                code=LIMIT_EXCEEDED,
                message=f"{name} is {_number(value)}, above the operator limit of {_number(limit)}",
                field=name,
                hint=f"change the inputs so that {name} is at most {_number(limit)}",
            )
        )
    return issues


def _allowlist_issues(task: Task, entry: TaskPolicy, inputs: Any) -> list[Issue]:
    issues: list[Issue] = []
    for field_name, allowlist in task.allowlisted_fields.items():
        if allowlist not in entry.allow:
            issues.append(
                Issue(
                    code="allowlist_missing",
                    message=f"the policy has no {allowlist!r} allowlist for field "
                    f"{field_name!r} of {task.id}@{task.version}",
                    field=field_name,
                    hint=f"add allow: {{{allowlist}: [...]}} under this task's entry",
                )
            )
            continue
        value = getattr(inputs, field_name, None)
        if value is None:
            continue
        value = str(getattr(value, "value", value))
        if value not in entry.allow[allowlist]:
            issues.append(
                Issue(
                    code="value_not_allowed",
                    message=f"{field_name} {value!r} is not in the operator's {allowlist!r} "
                    "allowlist",
                    field=field_name,
                    hint=f"use one of the allowed values: {entry.allow[allowlist]}",
                )
            )
    return issues


def _number(value: float) -> int | float:
    return int(value) if float(value).is_integer() else value
