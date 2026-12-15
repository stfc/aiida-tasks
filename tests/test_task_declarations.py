"""The declarations clients read (`usage`, `examples`): every loaded task has them, each example is
a valid step of its task, and they never change a task's fingerprint."""

from __future__ import annotations

import pytest
from stubs import NoopTask, build_harness, close_harness, make_registry

from aiida_tasks.models import StepSpec
from aiida_tasks.registry import Registry

LOADED = Registry().list()
DEMO_EXAMPLE = {"task_id": "stub.noop.v1", "version": 1, "inputs": {"value": 2}}


def _task_id(task) -> str:
    return f"{task.id}@{task.version}"


@pytest.mark.parametrize("task", LOADED, ids=_task_id)
def test_every_loaded_task_documents_its_usage(task):
    assert task.usage.strip()


@pytest.mark.parametrize("task", LOADED, ids=_task_id)
def test_every_example_is_a_step_of_its_task(task):
    for example in task.examples:
        step = StepSpec.model_validate(example)
        assert (step.task_id, step.version) == (task.id, task.version)
        if step.target is not None:
            assert step.target in task.targets


@pytest.mark.parametrize("task", LOADED, ids=_task_id)
def test_every_example_validates_against_the_input_model(task):
    for example in task.examples:
        task.input_model.model_validate(example["inputs"])


def test_usage_and_examples_are_not_part_of_the_fingerprint():
    documented = type(
        "Documented",
        (NoopTask,),
        {"usage": "Adds one to the value.", "examples": (DEMO_EXAMPLE,)},
    )
    bare = type("Bare", (NoopTask,), {})

    def fingerprint(cls) -> str:
        registry = make_registry(cls)
        return registry.fingerprint(registry.list()[0])

    assert fingerprint(documented) == fingerprint(bare)


def test_a_malformed_declaration_delists_the_task():
    bad_usage = type("BadUsage", (NoopTask,), {"usage": 3})
    bad_examples = type("BadExamples", (NoopTask,), {"examples": ("not a dict",)})
    registry = make_registry(bad_usage, bad_examples)
    assert registry.list() == []
    assert set(registry.delisted) == {"BadUsage", "BadExamples"}


def test_search_tasks_exposes_usage_and_examples(tmp_path, aiida_profile):
    documented = type(
        "Documented",
        (NoopTask,),
        {"usage": "Adds one to the value.", "examples": (DEMO_EXAMPLE,)},
    )
    harness = build_harness(tmp_path, [documented])
    try:
        (summary,) = harness.api.search_tasks()
        (full,) = harness.api.search_tasks(detail="full")
    finally:
        close_harness(harness)
    assert (summary.usage, summary.examples, summary.input_schema) == (None, None, None)
    assert full.usage == "Adds one to the value."
    assert full.examples == [DEMO_EXAMPLE]
    assert full.input_schema is not None


@pytest.mark.parametrize("task", LOADED, ids=_task_id)
def test_role_plugins_name_declared_roles_only(task):
    assert set(task.role_plugins) <= set(task.code_roles)


def test_the_tasks_declare_the_plugins_their_codes_run():
    plugins = {
        role: pattern for task in LOADED for role, pattern in task.role_plugins.items()
    }
    assert plugins == {
        "pw": "quantumespresso.pw",
        "janus": "mlip.*",
        "feff": "feff.*",
        "script": "core.shell",
    }
