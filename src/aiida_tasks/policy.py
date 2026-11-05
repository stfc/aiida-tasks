"""Policy YAML: per-task limits, targets and model licences (handoff section 8)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import field_validator, model_validator

from aiida_tasks.models import Issue, Model, TaskError
from aiida_tasks.tasks.base import Prediction

DEFAULT_LOCAL_CONCURRENCY = 1


class TaskPolicy(Model):
    targets: list[str]
    default: str
    max_natoms: int | None = None
    max_steps: int | None = None
    max_feff_jobs: int | None = None

    @model_validator(mode="after")
    def _default_is_a_target(self) -> TaskPolicy:
        if self.default not in self.targets:
            raise ValueError(f"default target {self.default!r} is not in targets {self.targets}")
        return self


class ModelPolicy(Model):
    family: str
    licence: str
    hosted_use_allowed: bool


class Policy(Model):
    hosted: bool = True  # True: models with hosted_use_allowed false are blocked
    tasks: dict[str, TaskPolicy] = {}
    models: dict[str, ModelPolicy] = {}
    # Max concurrently active top-level steps per target across all plans; null is unlimited.
    concurrency: dict[str, int | None] = {}

    @field_validator("concurrency")
    @classmethod
    def _limits_are_positive(cls, value: dict[str, int | None]) -> dict[str, int | None]:
        for target, limit in value.items():
            if limit is not None and limit < 1:
                raise ValueError(f"concurrency for {target!r} must be at least 1 or null")
        return value

    @classmethod
    def load(cls, path: str | Path) -> Policy:
        data = yaml.safe_load(Path(path).expanduser().read_text()) or {}
        return cls.model_validate(data)

    def concurrency_limit(self, target: str) -> int | None:
        """Max active steps on `target`, or None when unlimited. `local` defaults to 1."""
        if target in self.concurrency:
            return self.concurrency[target]
        return DEFAULT_LOCAL_CONCURRENCY if target == "local" else None

    def check_step(
        self,
        task_id: str,
        target: str,
        inputs_model: Any,
        prediction: Prediction | None,
    ) -> list[Issue]:
        """Hard gates for one step. Every returned issue is severity 'error'."""
        policy = self.tasks.get(task_id)
        if policy is None:
            return [
                Issue(
                    code="task_not_in_policy",
                    message=f"the policy has no entry for task {task_id!r}",
                    field="task_id",
                    hint="use a task listed under tasks: in the policy file",
                )
            ]
        issues: list[Issue] = []
        if target not in policy.targets:
            issues.append(
                Issue(
                    code="target_not_allowed",
                    message=f"target {target!r} is not allowed for {task_id}",
                    field="target",
                    hint=f"use one of the allowed targets: {policy.targets}",
                )
            )
        natoms = getattr(prediction, "natoms", None)
        if policy.max_natoms is not None and natoms is not None and natoms > policy.max_natoms:
            issues.append(
                Issue(
                    code="max_natoms_exceeded",
                    message=f"{natoms} atoms exceeds the limit of {policy.max_natoms}",
                    field="supercell",
                    hint=f"reduce the supercell so the structure has at most "
                    f"{policy.max_natoms} atoms",
                )
            )
        steps = getattr(prediction, "steps", None)
        if policy.max_steps is not None and steps is not None and steps > policy.max_steps:
            issues.append(
                Issue(
                    code="max_steps_exceeded",
                    message=f"{steps} steps exceeds the limit of {policy.max_steps}",
                    field="steps",
                    hint=f"set steps to at most {policy.max_steps}",
                )
            )
        feff_jobs = getattr(prediction, "n_feff_jobs", None)
        if (
            policy.max_feff_jobs is not None
            and feff_jobs is not None
            and feff_jobs > policy.max_feff_jobs
        ):
            issues.append(
                Issue(
                    code="max_feff_jobs_exceeded",
                    message=f"{feff_jobs} FEFF jobs exceeds the limit of {policy.max_feff_jobs}",
                    field="step_ids",
                    hint=f"select fewer frames (sample_interval, step_ids, skip_frames) or fewer "
                    f"absorber sites, so the job count is at most {policy.max_feff_jobs}",
                )
            )
        issues.extend(self._check_model(getattr(inputs_model, "model", None)))
        return issues

    def default_target(self, task_id: str) -> str:
        policy = self.tasks.get(task_id)
        if policy is None:
            raise TaskError(
                [
                    Issue(
                        code="task_not_in_policy",
                        message=f"the policy has no entry for task {task_id!r}",
                        field="task_id",
                        hint="use a task listed under tasks: in the policy file",
                    )
                ]
            )
        return policy.default

    def describe(self) -> dict[str, Any]:
        """The policy as JSON. `concurrency` lists the effective limit (null: unlimited) for
        every target named in a task entry or in the concurrency section."""
        described = self.model_dump(mode="json")
        targets = {t for task in self.tasks.values() for t in task.targets} | set(self.concurrency)
        described["concurrency"] = {t: self.concurrency_limit(t) for t in sorted(targets)}
        return described

    def _check_model(self, model: Any) -> list[Issue]:
        if model is None:
            return []
        name = str(getattr(model, "value", model))
        entry = self.models.get(name)
        if entry is None:
            return [
                Issue(
                    code="model_not_in_policy",
                    message=f"model {name!r} has no licence entry in the policy",
                    field="model",
                    hint="choose a model listed under models: in the policy file",
                )
            ]
        if self.hosted and not entry.hosted_use_allowed:
            return [
                Issue(
                    code="model_licence_blocked",
                    message=f"model {name!r} ({entry.licence}) is not allowed for hosted use",
                    field="model",
                    hint="choose a model with hosted_use_allowed: true, such as "
                    "mace-mp-0-medium, or set hosted: false if this deployment is licensed "
                    "for that model",
                )
            ]
        return []
