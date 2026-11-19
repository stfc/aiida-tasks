"""mlip.singlepoint.v1: schema, validation, predictions, builder against the process spec, and
envelopes."""

from __future__ import annotations

import pytest
from aiida.common.links import LinkType
from aiida.engine import ProcessState
from aiida.orm import CalcJobNode, Dict, Str, StructureData
from ase.build import bulk
from pydantic import ValidationError

from aiida_tasks.config import TargetConfig
from aiida_tasks.resolved import ResolvedStructure
from aiida_tasks.task import BuildContext, PredictedStructure, Prediction, StepContext
from aiida_tasks.tasks.janus_common import MODEL_REGISTRY
from aiida_tasks.tasks.mlip_singlepoint import MlipSinglepointInputs, MlipSinglepointTask

TARGET = TargetConfig(
    name="local",
    computer="localhost",
    codes={"janus": "janus@localhost"},
    resources={"default": {"num_machines": 1, "num_mpiprocs_per_machine": 1}},
)

EV_PER_A3_TO_GPA = 160.21766208
RESULTS = {
    "info": {
        "mace_energy": -10.5,
        "mace_stress": [-0.01, -0.01, -0.01, 0.0, 0.0, 0.0],
    },
    "mace_forces": [[0.0, 0.0, 0.0], [0.3, 0.4, 0.0]],
}


def _structure() -> ResolvedStructure:
    return ResolvedStructure(atoms=bulk("Si", "diamond", a=5.43), source={"mp_id": "mp-149"})


def _inputs(**overrides) -> MlipSinglepointInputs:
    return MlipSinglepointInputs(**{"structure": {"mp_id": "mp-149"}, **overrides})


def _ctx(structure: ResolvedStructure | None = None, upstream=None) -> StepContext:
    return StepContext(target=TARGET, structure=structure, upstream=upstream or {})


def test_schema_is_flat_and_described():
    schema = MlipSinglepointInputs.model_json_schema()
    props = schema["properties"]

    assert schema["additionalProperties"] is False
    assert set(props) == {"structure", "model"}
    assert all(prop.get("description") for prop in props.values())
    assert MlipSinglepointTask.input_model is MlipSinglepointInputs


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        _inputs(fmax=0.1)


def test_defaults():
    assert _inputs().model == "mace-mp-0-medium"
    assert "mace-mp-0-medium" in MODEL_REGISTRY


def test_validate_accepts_defaults():
    assert MlipSinglepointTask().validate_inputs(_inputs(), _ctx(_structure())) == []


def test_validate_reports_an_unknown_model_with_a_hint():
    issues = MlipSinglepointTask().validate_inputs(
        _inputs(model="no-such-model"), _ctx(_structure())
    )
    assert [issue.code for issue in issues] == ["unknown_model"]
    assert issues[0].field == "model"
    assert issues[0].hint


def test_validate_flags_unresolved_structure():
    issues = MlipSinglepointTask().validate_inputs(_inputs(), _ctx(None))
    assert [issue.code for issue in issues] == ["structure_unresolved"]


def test_validate_refuses_a_step_ref_whose_upstream_has_no_structure():
    inputs = _inputs(structure={"step": 0, "output": "final_structure"})
    issues = MlipSinglepointTask().validate_inputs(inputs, _ctx(None))
    assert [issue.code for issue in issues] == ["upstream_structure_missing"]


def test_validate_accepts_a_step_ref_whose_upstream_has_a_structure():
    upstream = {0: Prediction(structure=PredictedStructure(natoms=2))}
    inputs = _inputs(structure={"step": 0, "output": "final_structure"})
    assert MlipSinglepointTask().validate_inputs(inputs, _ctx(None, upstream)) == []


def test_predict_counts_the_atoms_of_the_structure():
    prediction = MlipSinglepointTask().predict(_inputs(), _ctx(_structure()))

    assert isinstance(prediction, Prediction)
    assert prediction.quantities == {"natoms": 2.0, "calcjobs": 1.0}
    assert prediction.structure is None


def test_predict_chained_step_takes_natoms_from_upstream():
    upstream = {0: Prediction(structure=PredictedStructure(natoms=8))}
    inputs = _inputs(structure={"step": 0, "output": "final_structure"})

    prediction = MlipSinglepointTask().predict(inputs, _ctx(None, upstream))

    assert prediction.quantities == {"natoms": 8.0, "calcjobs": 1.0}


def test_predict_without_a_structure_reports_only_the_job_count():
    prediction = MlipSinglepointTask().predict(_inputs(), _ctx(None))
    assert prediction.quantities == {"calcjobs": 1.0}


def test_task_declares_its_contract():
    task = MlipSinglepointTask()
    assert task.id == "mlip.singlepoint.v1" and task.version == 1
    assert task.targets == ("local",)
    assert task.code_roles == ("janus",)
    assert task.structure_field == "structure"
    assert task.allowlisted_fields == {"model": "model"}
    assert set(task.headlines) == {"total_energy", "max_force", "pressure"}
    assert task.process_class().__name__ == "Singlepoint"


def test_output_types_cover_every_port_of_the_process_spec():
    spec = MlipSinglepointTask.process_class().spec()
    ports = {name: port.valid_type.__name__ for name, port in spec.outputs.items()}
    assert MlipSinglepointTask.output_types == ports


def test_build_inputs_passes_the_process_spec(aiida_localhost, aiida_code_installed, dummy_model):
    code = aiida_code_installed(default_calc_job_plugin="mlip.sp")
    structure = StructureData(ase=bulk("Si", "diamond", a=5.43))
    ctx = BuildContext(target=TARGET, structure=structure, codes={"janus": code})

    builder = MlipSinglepointTask().build_inputs(_inputs(), ctx)

    spec = MlipSinglepointTask.process_class().spec()
    assert spec.inputs.validate(builder._inputs(prune=True)) is None
    assert builder.struct.uuid == structure.uuid
    assert builder.code.uuid == code.uuid
    assert builder.model.architecture == "mace"
    assert builder.arch.value == "mace"
    assert builder.device.value == "cpu"
    assert builder.metadata.options.resources == {
        "num_machines": 1,
        "num_mpiprocs_per_machine": 1,
    }
    assert builder.metadata.options.max_wallclock_seconds > 0


def test_build_inputs_needs_the_stored_structure(
    aiida_localhost, aiida_code_installed, dummy_model
):
    code = aiida_code_installed(default_calc_job_plugin="mlip.sp")
    with pytest.raises(ValueError):
        MlipSinglepointTask().build_inputs(
            _inputs(), BuildContext(target=TARGET, structure=None, codes={"janus": code})
        )


def _singlepoint_node(
    *,
    results: dict | None = RESULTS,
    state: ProcessState = ProcessState.FINISHED,
    exit_status: int | None = 0,
):
    """Hand-built single-point node with the inputs and outputs the parser would leave."""
    node = CalcJobNode()
    node.base.links.add_incoming(
        Str("mace").store(), link_type=LinkType.INPUT_CALC, link_label="arch"
    )
    node.store()
    node.set_process_state(state)
    if exit_status is not None:
        node.set_exit_status(exit_status)
    if results is not None:
        output = Dict(results)
        output.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="results_dict")
        output.store()
    return node


def test_finished_run_reports_energy_largest_force_and_pressure(aiida_profile):
    node = _singlepoint_node()
    task = MlipSinglepointTask()

    assert task.flags(node) == {"completed": True}
    env = task.summarise(node)

    cite = f"mlip.singlepoint.v1 [[aiida:{node.uuid}]] (pk={node.pk})"
    assert env.status == "finished"
    assert env.flags == {"completed": True}
    assert env.headline["total_energy"] == {"value": -10.5, "unit": "eV", "cite": cite}
    assert env.headline["max_force"]["value"] == pytest.approx(0.5)
    assert env.headline["max_force"]["unit"] == "eV/Å"
    assert env.headline["pressure"]["value"] == pytest.approx(0.01 * EV_PER_A3_TO_GPA)
    assert env.headline["pressure"]["unit"] == "GPa"
    assert env.outputs["results_dict"] == node.outputs.results_dict.uuid


@pytest.mark.parametrize(
    "stress",
    [
        [-0.01, -0.01, -0.01, 0.0, 0.0, 0.0],
        [[-0.01, 0.0, 0.0], [0.0, -0.01, 0.0], [0.0, 0.0, -0.01]],
    ],
    ids=["voigt", "tensor"],
)
def test_pressure_is_minus_the_mean_diagonal_stress_in_either_layout(aiida_profile, stress):
    results = {"info": {"mace_energy": -10.5, "mace_stress": stress}, "mace_forces": [[0, 0, 0]]}
    env = MlipSinglepointTask().summarise(_singlepoint_node(results=results))

    assert env.headline["pressure"]["value"] == pytest.approx(0.01 * EV_PER_A3_TO_GPA)


def test_results_without_forces_or_stress_keep_only_the_energy(aiida_profile):
    results = {"info": {"mace_energy": -10.5}}
    env = MlipSinglepointTask().summarise(_singlepoint_node(results=results))

    assert set(env.headline) == {"total_energy"}


def test_run_without_results_has_no_headline(aiida_profile):
    env = MlipSinglepointTask().summarise(_singlepoint_node(results=None))
    assert env.headline == {}


def test_failed_run_reports_the_exit_and_no_completion(aiida_profile):
    node = _singlepoint_node(results=None, state=ProcessState.EXCEPTED, exit_status=305)
    task = MlipSinglepointTask()

    assert task.classify(node) == "failed"
    assert task.flags(node) == {"completed": False}
    assert task.summarise(node).exit["code"] == 305
