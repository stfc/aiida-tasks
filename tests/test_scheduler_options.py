"""`Task.scheduler_options`: what the kernel records at propose is what `build_inputs` applies."""

from __future__ import annotations

from test_workchain_task import (  # noqa: F401 - the fixtures
    FakeChainTask,
    FakeInputs,
    _build,
    _target,
    clean_db,
    code,
    structure,
)

from aiida_tasks.task import Task


def test_the_default_records_no_options():
    class Bare(FakeChainTask):
        scheduler_options = Task.scheduler_options

    assert Bare().scheduler_options(FakeInputs(), _target()) == {}


def test_a_workchain_task_reports_the_options_it_applies_per_role(code, structure):  # noqa: F811
    inputs = FakeInputs(wallclock=1200, threads=3)
    task = FakeChainTask()

    reported = task.scheduler_options(inputs, _target())
    builder = _build(task, code, structure, inputs)

    applied = {
        "a": dict(builder.first.metadata.options),
        "b": dict(builder.second.inner.metadata.options),
    }
    for role, options in reported.items():
        assert {key: applied[role][key] for key in options} == options
    assert reported["a"]["max_wallclock_seconds"] == 1200
    assert reported["b"]["prepend_text"] == "export OMP_NUM_THREADS=3"


def test_a_role_the_target_does_not_map_is_not_reported():
    target = _target().model_copy(update={"codes": {"a": "fake@localhost"}})

    assert set(FakeChainTask().scheduler_options(FakeInputs(), target)) == {"a"}
