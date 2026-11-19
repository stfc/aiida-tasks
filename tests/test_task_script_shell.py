"""script.shell.v1: argument and output validation, the builder over aiida-shell's ShellJob, a dry
run that checks what lands in the working directory, and envelopes. Nothing is submitted."""

from __future__ import annotations

import io

import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import ProcessState, run_get_node
from aiida_shell import ShellJob
from ase.build import bulk
from ase.io import read
from pydantic import ValidationError

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import StepRef
from aiida_tasks.resolved import ResolvedStructure
from aiida_tasks.structure import to_structure_data
from aiida_tasks.task import BuildContext, StepContext
from aiida_tasks.tasks.script_shell import (
    MAX_ARGUMENT_LENGTH,
    MAX_ARGUMENTS,
    MAX_OUTPUTS,
    STRUCTURE_FILE,
    ScriptShellInputs,
    ScriptShellTask,
)

RESOURCES = {"num_machines": 1, "num_mpiprocs_per_machine": 2}


def _inputs(**overrides) -> ScriptShellInputs:
    data = {"structure": {"mp_id": "mp-13"}}
    data.update(overrides)
    return ScriptShellInputs(**data)


def _resolved() -> ResolvedStructure:
    return ResolvedStructure(atoms=bulk("Si", "diamond", a=5.43), source={"mp_id": "mp-149"})


def _target(**options) -> TargetConfig:
    return TargetConfig(
        name="local",
        computer="localhost",
        codes={"script": "script@localhost"},
        resources={"default": {**RESOURCES, **options}},
    )


def _codes(issues) -> list[str]:
    return [issue.code for issue in issues]


def _validate(inputs: ScriptShellInputs, structure: ResolvedStructure | None = None):
    ctx = StepContext(target=_target(), structure=structure or _resolved())
    return ScriptShellTask().validate_inputs(inputs, ctx)


@pytest.fixture
def clean_db(aiida_profile_clean):
    return aiida_profile_clean


@pytest.fixture
def script_code(clean_db, aiida_localhost):
    return orm.InstalledCode(
        label="script",
        computer=aiida_localhost,
        filepath_executable="/bin/echo",
        default_calc_job_plugin="core.shell",
    ).store()


@pytest.fixture
def structure(clean_db):
    return to_structure_data(_resolved()).store()


def _build(code, structure, inputs=None, target=None):
    ctx = BuildContext(target=target or _target(), structure=structure, codes={"script": code})
    return ScriptShellTask().build_inputs(inputs or _inputs(), ctx)


# ---- contract -----------------------------------------------------------------------------


def test_the_task_runs_aiida_shells_shell_job_with_one_role_and_a_structure():
    task = ScriptShellTask
    assert (task.id, task.version) == ("script.shell.v1", 1)
    assert task.process_class() is ShellJob
    assert task.code_roles == ("script",)
    assert task.structure_field == "structure"
    assert task.optional_code_roles == ()


def test_the_input_is_a_structure_arguments_outputs_and_a_wallclock():
    schema = ScriptShellInputs.model_json_schema()
    assert set(schema["properties"]) == {
        "structure",
        "arguments",
        "outputs",
        "max_wallclock_seconds",
    }
    with pytest.raises(ValidationError):
        _inputs(executable="/bin/sh")
    with pytest.raises(ValidationError):
        _inputs(max_wallclock_seconds=0)
    with pytest.raises(ValidationError):
        _inputs(max_wallclock_seconds=10**7)


# ---- validation ---------------------------------------------------------------------------


def test_a_plain_call_is_valid():
    inputs = _inputs(
        arguments=["--in", "{structure}", "--out=result.json"], outputs=["result.json", "log.txt"]
    )
    assert _validate(inputs) == []


def test_a_chained_structure_is_valid_before_its_producer_runs():
    inputs = _inputs(structure={"step": 0, "output": "final_structure"})
    assert isinstance(inputs.structure, StepRef)
    ctx = StepContext(target=_target(), structure=None)
    assert ScriptShellTask().validate_inputs(inputs, ctx) == []


def test_an_unresolved_structure_is_reported():
    ctx = StepContext(target=_target(), structure=None)
    issues = ScriptShellTask().validate_inputs(_inputs(), ctx)
    assert _codes(issues) == ["structure_unresolved"]


@pytest.mark.parametrize(
    "arguments, code",
    [
        (["x"] * (MAX_ARGUMENTS + 1), "too_many_arguments"),
        (["x" * (MAX_ARGUMENT_LENGTH + 1)], "argument_too_long"),
        (["line\nbreak"], "argument_control_character"),
        (["nul\x00byte"], "argument_control_character"),
        ([">"], "argument_redirect"),
        (["<"], "argument_redirect"),
        (["{other}"], "argument_braces"),
        (["{structure}{structure2}"], "argument_braces"),
        (["{{literal}}"], "argument_braces"),
        (["stray}"], "argument_braces"),
    ],
)
def test_a_bad_argument_is_refused_with_its_position(arguments, code):
    issues = _validate(_inputs(arguments=arguments))
    assert code in _codes(issues)
    assert all(issue.hint for issue in issues)
    if code != "too_many_arguments":
        assert issues[0].field == "arguments[0]"


def test_the_argument_count_limit_is_inclusive():
    assert _validate(_inputs(arguments=["x"] * MAX_ARGUMENTS)) == []


@pytest.mark.parametrize(
    "name",
    ["../escape", "dir/file", "/abs", "stdout", "stderr", "status", "", "*.txt", "-flag", "a b"]
    + ["x" * 65],
)
def test_a_bad_output_name_is_refused(name):
    issues = _validate(_inputs(outputs=[name]))
    assert _codes(issues) == ["output_name_invalid"]
    assert issues[0].field == "outputs[0]"


def test_too_many_outputs_are_refused():
    issues = _validate(_inputs(outputs=[f"f{i}.txt" for i in range(MAX_OUTPUTS + 1)]))
    assert "too_many_outputs" in _codes(issues)


@pytest.mark.parametrize(
    "outputs",
    [["out.txt", "out_txt"], ["a.b", "a-b"], ["retrieved"], ["remote_folder"]],
)
def test_output_names_that_would_share_an_output_port_are_refused(outputs):
    assert "output_name_clash" in _codes(_validate(_inputs(outputs=outputs)))


def test_an_output_port_name_is_derived_from_the_file_name():
    assert _validate(_inputs(outputs=["out.txt", "other.dat"])) == []


def test_the_documented_examples_pass_validation():
    task = ScriptShellTask()
    for example in task.examples:
        inputs = ScriptShellInputs.model_validate(example["inputs"])
        chained = isinstance(inputs.structure, StepRef)
        ctx = StepContext(target=_target(), structure=None if chained else _resolved())
        assert task.validate_inputs(inputs, ctx) == []


# ---- predict ------------------------------------------------------------------------------


def test_predict_reports_one_calcjob():
    ctx = StepContext(target=_target(), structure=_resolved())
    prediction = ScriptShellTask().predict(_inputs(), ctx)
    assert prediction.quantities == {"calcjobs": 1.0}


# ---- build --------------------------------------------------------------------------------


def test_the_builder_wires_the_code_arguments_and_outputs(script_code, structure):
    inputs = _inputs(arguments=["--in", "{structure}"], outputs=["result.json"])
    builder = _build(script_code, structure, inputs)

    assert ShellJob.spec().inputs.validate(builder._inputs(prune=True)) is None
    assert builder.code.uuid == script_code.uuid
    assert builder.arguments.get_list() == ["--in", "{structure}"]
    assert builder.outputs.get_list() == ["result.json"]
    assert builder.filenames.get_dict() == {"structure": STRUCTURE_FILE}


def test_no_outputs_requested_leaves_the_outputs_input_unset(script_code, structure):
    builder = _build(script_code, structure)
    assert "outputs" not in builder._inputs(prune=True)
    assert builder.arguments.get_list() == []


def test_the_structure_is_passed_as_a_file_that_reads_back(script_code, structure):
    builder = _build(script_code, structure)

    node = builder.nodes["structure"]
    assert isinstance(node, orm.SinglefileData)
    assert not node.is_stored
    assert node.filename == STRUCTURE_FILE
    assert node.base.attributes.get("source_structure_uuid") == structure.uuid
    atoms = read(io.StringIO(node.get_content()), format="extxyz")
    assert atoms.get_chemical_symbols() == ["Si", "Si"]
    assert atoms.cell.cellpar() == pytest.approx(structure.get_ase().cell.cellpar())
    assert atoms.pbc.all()


def test_scheduler_options_come_from_the_target(script_code, structure):
    builder = _build(script_code, structure, target=_target(queue_name="short"))

    options = builder.metadata.options
    assert options.resources == RESOURCES
    assert options.queue_name == "short"
    assert "max_wallclock_seconds" not in options


def test_the_wallclock_override_reaches_the_options(script_code, structure):
    builder = _build(script_code, structure, _inputs(max_wallclock_seconds=90))
    assert builder.metadata.options.max_wallclock_seconds == 90


def test_the_build_needs_the_stored_structure(script_code):
    with pytest.raises(ValueError, match="stored structure"):
        _build(script_code, None)


def test_a_dry_run_writes_the_structure_and_substitutes_the_placeholder(
    script_code, structure, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    builder = _build(script_code, structure, _inputs(arguments=["see", "{structure}"]))
    builder.metadata.dry_run = True
    builder.metadata.store_provenance = False

    _, node = run_get_node(builder)

    folder = tmp_path / "submit_test"
    (job,) = list(folder.iterdir())
    assert (job / STRUCTURE_FILE).read_text().startswith("2\n")
    script = (job / "_aiidasubmit.sh").read_text()
    assert f"'see' '{STRUCTURE_FILE}'" in script
    assert "echo $? > status" in script
    assert node.dry_run_info["folder"] == str(job)


# ---- results ------------------------------------------------------------------------------


def _shell_node(
    *,
    exit_status: int | None = 0,
    exit_message: str | None = None,
    state=ProcessState.FINISHED,
    files=("out.txt",),
):
    """A hand-built ShellJob node as the daemon would leave it: stdout, stderr and each file."""
    arguments = orm.List(["--in", "structure.xyz"]).store()
    node = orm.CalcJobNode()
    node.base.links.add_incoming(arguments, LinkType.INPUT_CALC, "arguments")
    node.store()
    node.set_process_state(state)
    if exit_status is not None:
        node.set_exit_status(exit_status)
    if exit_message is not None:
        node.set_exit_message(exit_message)
    produced = {
        "stdout": orm.SinglefileData(io.BytesIO(b"hello"), filename="stdout"),
        "stderr": orm.SinglefileData(io.BytesIO(b""), filename="stderr"),
        **{
            name.replace(".", "_"): orm.SinglefileData(io.BytesIO(b"data"), filename=name)
            for name in files
        },
    }
    for label, data in produced.items():
        data.base.links.add_incoming(node, LinkType.CREATE, label)
        data.store()
    return node


def test_a_finished_run_is_classified_finished_with_its_files(clean_db):
    node = _shell_node()
    task = ScriptShellTask()

    envelope = task.summarise(node)

    assert task.classify(node) == "finished"
    assert envelope.status == "finished"
    assert envelope.flags == {"completed": True}
    assert envelope.headline == {
        "exit_status": {
            "value": 0,
            "unit": "1",
            "cite": f"script.shell.v1 [[aiida:{node.uuid}]] (pk={node.pk})",
        }
    }
    assert set(envelope.outputs) == {"stdout", "stderr", "out_txt"}
    assert envelope.extra == {
        "arguments": ["--in", "structure.xyz"],
        "output_files": {"out_txt": "out.txt"},
    }


def test_a_failed_command_is_classified_failed_with_the_process_message(clean_db):
    message = "The command exited with a non-zero status: 2 boom."
    node = _shell_node(exit_status=400, exit_message=message, files=())
    task = ScriptShellTask()

    envelope = task.summarise(node)

    assert task.classify(node) == "failed"
    assert envelope.status == "failed"
    assert envelope.exit["code"] == 400
    assert envelope.exit["message"] == message
    assert envelope.headline["exit_status"]["value"] == 400
    assert envelope.extra["output_files"] == {}


def test_an_unfinished_run_has_no_headline(clean_db):
    node = _shell_node(exit_status=None, state=ProcessState.RUNNING, files=())
    envelope = ScriptShellTask().summarise(node)

    assert envelope.status == "running"
    assert envelope.headline == {}
    assert envelope.flags == {"completed": None}
