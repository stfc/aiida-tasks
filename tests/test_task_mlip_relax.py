"""mlip.relax.v1: schema, validation, predictions, builder against the process spec, envelopes."""

from __future__ import annotations

import io

import pytest
from aiida.common.links import LinkType
from aiida.engine import ProcessState
from aiida.orm import Bool, CalcJobNode, Dict, Float, Int, SinglefileData, Str, StructureData
from ase.build import bulk
from pydantic import ValidationError

from aiida_tasks.config import TargetConfig
from aiida_tasks.resolved import ResolvedStructure
from aiida_tasks.task import BuildContext, PredictedStructure, Prediction, StepContext
from aiida_tasks.tasks.mlip_relax import MlipRelaxInputs, MlipRelaxTask

TARGET = TargetConfig(
    name="local",
    computer="localhost",
    codes={"janus": "janus@localhost"},
    resources={"default": {"num_machines": 1, "num_mpiprocs_per_machine": 1}},
)

EV_PER_A3_TO_GPA = 160.21766208
ENERGY = -10.5
STRESS = [-0.01, -0.01, -0.01, 0.0, 0.0, 0.0]
FORCES = [[0.0, 0.0, 0.0], [0.3, 0.4, 0.0]]
RESULTS = {"info": {"mace_energy": ENERGY, "mace_stress": STRESS}, "mace_forces": FORCES}


def _structure() -> ResolvedStructure:
    return ResolvedStructure(atoms=bulk("Si", "diamond", a=5.43), source={"mp_id": "mp-149"})


def _inputs(**overrides) -> MlipRelaxInputs:
    return MlipRelaxInputs(**{"structure": {"mp_id": "mp-149"}, **overrides})


def _ctx(structure: ResolvedStructure | None = None, upstream=None) -> StepContext:
    return StepContext(target=TARGET, structure=structure, upstream=upstream or {})


def test_schema_is_flat_and_described():
    schema = MlipRelaxInputs.model_json_schema()
    props = schema["properties"]

    assert schema["additionalProperties"] is False
    assert set(props) == {"structure", "model", "relax_type", "fmax", "steps"}
    assert set(props["relax_type"]["enum"]) == {"positions", "positions_cell"}
    assert all(prop.get("description") for prop in props.values())
    assert MlipRelaxTask.input_model is MlipRelaxInputs


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        _inputs(cell_relax=True)


def test_defaults():
    inputs = _inputs()
    assert inputs.model == "mace-mp-0-medium"
    assert inputs.relax_type == "positions_cell"
    assert inputs.fmax == 0.01
    assert inputs.steps == 500


def test_relax_type_takes_only_the_two_known_values():
    with pytest.raises(ValidationError):
        _inputs(relax_type="cell")


def test_fmax_and_steps_must_be_positive():
    with pytest.raises(ValidationError):
        _inputs(fmax=0.0)
    with pytest.raises(ValidationError):
        _inputs(steps=0)


def test_validate_accepts_defaults_and_a_chained_step_with_a_structure():
    task = MlipRelaxTask()
    assert task.validate_inputs(_inputs(), _ctx(_structure())) == []
    upstream = {0: Prediction(structure=PredictedStructure(natoms=2))}
    chained = _inputs(structure={"step": 0, "output": "final_structure"})
    assert task.validate_inputs(chained, _ctx(None, upstream)) == []


def test_validate_refuses_a_chained_step_whose_upstream_has_no_structure():
    chained = _inputs(structure={"step": 0, "output": "final_structure"})
    upstream = {0: Prediction(quantities={"calcjobs": 1.0})}

    for ctx in (_ctx(), _ctx(None, upstream)):
        issues = MlipRelaxTask().validate_inputs(chained, ctx)
        assert [issue.code for issue in issues] == ["upstream_structure_missing"]


def test_validate_reports_each_bad_field_with_a_hint():
    issues = MlipRelaxTask().validate_inputs(_inputs(model="no-such-model"), _ctx())
    assert {issue.code for issue in issues} == {"structure_unresolved", "unknown_model"}
    assert all(issue.hint for issue in issues)


def test_predict_positions_cell_drops_the_cell_it_will_relax():
    prediction = MlipRelaxTask().predict(_inputs(), _ctx(_structure()))

    assert isinstance(prediction, Prediction)
    assert prediction.quantities == {"natoms": 2, "calcjobs": 1.0}
    assert prediction.structure.natoms == 2
    assert prediction.structure.symbols == ["Si"] * 2
    assert prediction.structure.cell is None


def test_predict_positions_keeps_the_fixed_cell():
    prediction = MlipRelaxTask().predict(_inputs(relax_type="positions"), _ctx(_structure()))

    assert prediction.structure.cell is not None
    assert len(prediction.structure.cell) == 3


def test_predict_chained_step_takes_the_upstream_structure():
    cell = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]
    upstream = Prediction(structure=PredictedStructure(natoms=8, cell=cell, symbols=["Si"] * 8))
    inputs = _inputs(structure={"step": 0, "output": "final_structure"}, relax_type="positions")

    prediction = MlipRelaxTask().predict(inputs, _ctx(upstream={0: upstream}))

    assert prediction.quantities == {"natoms": 8, "calcjobs": 1.0}
    assert prediction.structure.natoms == 8
    assert prediction.structure.cell == cell


def test_task_declares_its_contract():
    task = MlipRelaxTask()
    assert task.id == "mlip.relax.v1" and task.version == 1
    assert task.targets == ("local",)
    assert task.code_roles == ("janus",)
    assert task.allowlisted_fields == {"model": "model"}
    assert task.structure_field == "structure"
    assert set(task.headlines) == {"total_energy", "volume", "max_force", "pressure"}
    assert task.process_class().__name__ == "GeomOpt"


def test_output_types_cover_every_port_of_the_process_spec():
    spec = MlipRelaxTask.process_class().spec()
    ports = {name: port.valid_type.__name__ for name, port in spec.outputs.items()}
    assert MlipRelaxTask.output_types == ports


@pytest.mark.parametrize(
    "relax_type,cell_relaxed",
    [("positions_cell", True), ("positions", False)],
)
def test_build_inputs_passes_the_process_spec(
    aiida_localhost, aiida_code_installed, dummy_model, relax_type, cell_relaxed
):
    code = aiida_code_installed(default_calc_job_plugin="mlip.opt")
    structure = StructureData(ase=bulk("Si", "diamond", a=5.43))
    ctx = BuildContext(target=TARGET, structure=structure, codes={"janus": code})

    builder = MlipRelaxTask().build_inputs(
        _inputs(relax_type=relax_type, fmax=0.02, steps=300), ctx
    )

    spec = MlipRelaxTask.process_class().spec()
    assert spec.inputs.validate(builder._inputs(prune=True)) is None
    assert builder.struct.uuid == structure.uuid
    assert builder.code.uuid == code.uuid
    assert builder.model.architecture == "mace"
    assert builder.arch.value == "mace"
    assert builder.device.value == "cpu"
    assert builder.opt_cell_fully.value is cell_relaxed
    assert builder.fmax.value == 0.02
    assert builder.steps.value == 300
    assert builder.metadata.options.resources == {
        "num_machines": 1,
        "num_mpiprocs_per_machine": 1,
    }
    assert builder.metadata.options.max_wallclock_seconds > 0


def test_build_inputs_needs_the_stored_structure(
    aiida_localhost, aiida_code_installed, dummy_model
):
    code = aiida_code_installed(default_calc_job_plugin="mlip.opt")
    with pytest.raises(ValueError):
        MlipRelaxTask().build_inputs(
            _inputs(), BuildContext(target=TARGET, structure=None, codes={"janus": code})
        )


def _relax_node(
    *,
    max_force: str | None = "0.004",
    fmax: float = 0.01,
    cell: bool = True,
    state: ProcessState = ProcessState.FINISHED,
    exit_status: int | None = 0,
    results: dict | None = RESULTS,
    final_structure: bool = True,
):
    """Hand-built relax node with the inputs and outputs the parser would leave."""
    node = CalcJobNode()
    inputs = {
        "arch": Str("mace"),
        "fmax": Float(fmax),
        "steps": Int(500),
        "opt_cell_fully": Bool(cell),
    }
    for label, data in inputs.items():
        node.base.links.add_incoming(
            data.store(), link_type=LinkType.INPUT_CALC, link_label=label
        )
    node.store()
    node.set_process_state(state)
    if exit_status is not None:
        node.set_exit_status(exit_status)

    if max_force is not None:
        text = f"Final energy: -10.0\nMax force: {max_force}\n"
        log = SinglefileData(io.BytesIO(text.encode()), filename="aiida.log")
        log.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="log_output")
        log.store()

    if final_structure:
        final = StructureData(ase=bulk("Si", "diamond", a=5.43, cubic=True))
        final.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="final_structure")
        final.store()

    if results is not None:
        output = Dict(results)
        output.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="results_dict")
        output.store()
    return node


def test_converged_run_within_fmax_reports_the_headlines(aiida_profile):
    node = _relax_node(max_force="0.004")
    task = MlipRelaxTask()

    assert task.flags(node) == {"completed": True, "converged": True}
    env = task.summarise(node)

    assert env.status == "finished"
    assert env.warnings == []
    cite = f"mlip.relax.v1 [[aiida:{node.uuid}]] (pk={node.pk})"
    assert env.headline["total_energy"] == {"value": ENERGY, "unit": "eV", "cite": cite}
    assert env.headline["volume"]["value"] == pytest.approx(5.43**3)
    assert env.headline["volume"]["unit"] == "Å^3"
    assert env.headline["max_force"]["value"] == pytest.approx(0.5)
    assert env.headline["max_force"]["unit"] == "eV/Å"
    assert env.headline["pressure"]["value"] == pytest.approx(0.01 * EV_PER_A3_TO_GPA)
    assert env.headline["pressure"]["unit"] == "GPa"
    assert env.extra["relax_type"] == "positions_cell"
    assert env.extra["fmax"] == 0.01
    assert env.extra["steps"] == 500
    assert env.extra["log_max_force"] == 0.004


def test_fixed_cell_run_is_labelled_positions(aiida_profile):
    env = MlipRelaxTask().summarise(_relax_node(cell=False))
    assert env.extra["relax_type"] == "positions"


def test_run_stopped_above_fmax_is_not_converged(aiida_profile):
    node = _relax_node(max_force="0.2")
    env = MlipRelaxTask().summarise(node)

    assert env.flags == {"completed": True, "converged": False}
    assert len(env.warnings) == 1 and "0.2" in env.warnings[0]


def test_missing_max_force_leaves_convergence_unknown(aiida_profile):
    node = _relax_node(max_force=None)
    assert MlipRelaxTask().flags(node) == {"completed": True, "converged": None}


def test_missing_results_keep_only_the_geometric_headline(aiida_profile):
    env = MlipRelaxTask().summarise(_relax_node(results=None))
    assert set(env.headline) == {"volume"}


def test_missing_final_structure_drops_the_volume(aiida_profile):
    env = MlipRelaxTask().summarise(_relax_node(final_structure=False))
    assert "volume" not in env.headline
    assert "total_energy" in env.headline


def test_failed_run_has_no_convergence_and_reports_the_exit(aiida_profile):
    node = _relax_node(max_force="0.2", state=ProcessState.EXCEPTED, exit_status=305)
    task = MlipRelaxTask()

    assert task.classify(node) == "failed"
    assert task.flags(node) == {"completed": False, "converged": None}
    assert task.summarise(node).exit["code"] == 305


def test_unfinished_run_has_unknowable_flags(aiida_profile):
    node = CalcJobNode()
    node.store()
    node.set_process_state(ProcessState.RUNNING)
    assert MlipRelaxTask().flags(node) == {"completed": None, "converged": None}
