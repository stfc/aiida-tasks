"""mlip.md.v1: schema, validation, predictions, builder against the process spec, and envelopes."""

from __future__ import annotations

import json

import pytest
from aiida.common.links import LinkType
from aiida.engine import ProcessState
from aiida.orm import CalcJobNode, Dict, Str, StructureData, TrajectoryData
from ase import Atoms
from ase.build import bulk
from pydantic import ValidationError

from aiida_tasks.config import TargetConfig
from aiida_tasks.resolved import ResolvedStructure
from aiida_tasks.task import BuildContext, PredictedStructure, Prediction, StepContext
from aiida_tasks.tasks import janus_common
from aiida_tasks.tasks.janus_common import MODEL_REGISTRY
from aiida_tasks.tasks.mlip_md import MlipMdInputs, MlipMdTask

JANUS_ENSEMBLES = [
    "nph",
    "npt",
    "nve",
    "nvt",
    "nvt-nh",
    "nvt-csvr",
    "npt-mtk",
    "npt-mtk-iso",
    "npt-mtk-aniso",
]


def _target(**overrides) -> TargetConfig:
    fields = {
        "name": "local",
        "computer": "localhost",
        "codes": {"janus": "janus@localhost"},
        "resources": {"default": {"num_machines": 1, "num_mpiprocs_per_machine": 1}},
        **overrides,
    }
    return TargetConfig(**fields)


TARGET = _target()


def _structure(natoms_repeat: tuple[int, int, int] = (1, 1, 1)) -> ResolvedStructure:
    atoms = bulk("Si", "diamond", a=5.43).repeat(natoms_repeat)
    return ResolvedStructure(atoms=atoms, source={"mp_id": "mp-149"})


def _inputs(**overrides) -> MlipMdInputs:
    fields = {"structure": {"mp_id": "mp-149"}, **overrides}
    return MlipMdInputs(**fields)


def _ctx(structure: ResolvedStructure | None = None, upstream=None) -> StepContext:
    return StepContext(target=TARGET, structure=structure, upstream=upstream or {})


def test_schema_is_flat_and_described():
    schema = MlipMdInputs.model_json_schema()
    props = schema["properties"]

    assert schema["additionalProperties"] is False
    assert set(props) == {
        "structure",
        "supercell",
        "ensemble",
        "temperature",
        "steps",
        "timestep",
        "model",
        "traj_every",
        "stats_every",
    }
    assert props["ensemble"]["enum"] == JANUS_ENSEMBLES
    assert props["ensemble"]["default"] == "nvt"
    assert all(prop.get("description") for prop in props.values())
    assert MlipMdTask.input_model is MlipMdInputs


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        _inputs(thermostat="nose")


def test_defaults():
    inputs = _inputs()
    assert inputs.supercell == (1, 1, 1)
    assert inputs.ensemble == "nvt"
    assert inputs.model == "mace-mp-0-medium"
    assert inputs.traj_every is None and inputs.stats_every is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("temperature", 0.0),
        ("steps", 0),
        ("timestep", -1.0),
        ("traj_every", 0),
        ("stats_every", 0),
    ],
)
def test_non_positive_values_are_rejected_by_the_schema(field, value):
    with pytest.raises(ValidationError):
        _inputs(**{field: value})


def test_validate_accepts_defaults():
    assert MlipMdTask().validate_inputs(_inputs(), _ctx(_structure())) == []


def test_validate_reports_supercell_and_model_issues_with_hints():
    issues = MlipMdTask().validate_inputs(
        _inputs(supercell=(0, 1, 1), model="no-such-model"), _ctx(_structure())
    )

    assert {issue.code for issue in issues} == {"supercell_not_positive", "unknown_model"}
    assert all(issue.hint for issue in issues)
    assert all(issue.severity == "error" for issue in issues)


def test_validate_rejects_traj_every_above_steps():
    issues = MlipMdTask().validate_inputs(_inputs(steps=50, traj_every=60), _ctx(_structure()))
    assert [issue.code for issue in issues] == ["traj_every_exceeds_steps"]
    assert issues[0].field == "traj_every"


def test_validate_flags_unresolved_structure():
    issues = MlipMdTask().validate_inputs(_inputs(), _ctx(None))
    assert [issue.code for issue in issues] == ["structure_unresolved"]


def test_validate_refuses_a_step_ref_whose_upstream_has_no_structure():
    inputs = _inputs(structure={"step": 0, "output": "final_structure"})
    issues = MlipMdTask().validate_inputs(inputs, _ctx(None))
    assert [issue.code for issue in issues] == ["upstream_structure_missing"]


def test_validate_accepts_a_step_ref_whose_upstream_has_a_structure():
    upstream = {0: Prediction(structure=PredictedStructure(natoms=2))}
    inputs = _inputs(structure={"step": 0, "output": "final_structure"})
    assert MlipMdTask().validate_inputs(inputs, _ctx(None, upstream)) == []


def test_predict_defaults_give_about_150_frames_including_step_0():
    prediction = MlipMdTask().predict(_inputs(steps=1000), _ctx(_structure()))
    # ceil(1000 / 150) = 7, and 1000 // 7 + 1 = 143 stored frames.
    assert prediction.shapes["traj_output"]["n_frames"] == 143
    assert prediction.quantities["steps"] == 1000
    assert prediction.quantities["natoms"] == 2
    assert prediction.quantities["calcjobs"] == 1


def test_predict_frame_count_matches_janus_behaviour():
    # janus stores steps 0, traj_every, 2*traj_every, ... up to steps (verified in its
    # tests: steps=4, traj_every=3 gives 2 frames; steps=4, traj_every=1 gives 5).
    task = MlipMdTask()
    assert (
        task.predict(_inputs(steps=4, traj_every=3), _ctx(_structure())).shapes["traj_output"][
            "n_frames"
        ]
        == 2
    )
    assert (
        task.predict(_inputs(steps=4, traj_every=1), _ctx(_structure())).shapes["traj_output"][
            "n_frames"
        ]
        == 5
    )


def test_predict_shapes_and_bytes_use_structure_atoms():
    structure = _structure((2, 2, 2))  # 16 atoms
    prediction = MlipMdTask().predict(_inputs(steps=100, traj_every=10), _ctx(structure))
    traj = prediction.shapes["traj_output"]

    assert traj["n_frames"] == 11
    assert traj["natoms"] == 16
    assert traj["symbols"] == ["Si"] * 16
    assert prediction.quantities["natoms"] == 16
    # float64 xyz, stored twice (traj_file and traj_output)
    assert prediction.quantities["stored_bytes"] == 16 * 11 * 3 * 8 * 2


def test_predict_without_structure_has_no_atom_numbers():
    prediction = MlipMdTask().predict(_inputs(steps=100, traj_every=10), _ctx(None))
    assert prediction.shapes["traj_output"] == {"n_frames": 11, "periodic": None}
    assert "natoms" not in prediction.quantities
    assert "stored_bytes" not in prediction.quantities
    assert prediction.structure is None


def test_predict_chained_step_takes_natoms_from_upstream_and_supercell():
    upstream = {0: Prediction(quantities={"natoms": 2}, structure=PredictedStructure(natoms=2))}
    inputs = _inputs(
        structure={"step": 0, "output": "final_structure"},
        supercell=(2, 2, 1),
        steps=100,
        traj_every=10,
    )
    prediction = MlipMdTask().predict(inputs, _ctx(None, upstream))

    assert prediction.quantities["natoms"] == 8
    assert prediction.structure.natoms == 8
    assert "symbols" not in prediction.shapes["traj_output"]


def test_predict_periodic_flag_needs_pbc_and_a_nonzero_cell():
    task = MlipMdTask()
    inputs = _inputs(steps=100, traj_every=10)

    periodic = task.predict(inputs, _ctx(_structure())).shapes["traj_output"]["periodic"]
    assert periodic is True

    molecule = bulk("Si", "diamond", a=5.43)
    molecule.pbc = False
    cluster = ResolvedStructure(atoms=molecule, source={"cif": "x"})
    assert task.predict(inputs, _ctx(cluster)).shapes["traj_output"]["periodic"] is False

    zero_cell = Atoms("Si2", positions=[[0, 0, 0], [1, 1, 1]], pbc=True)
    no_cell = ResolvedStructure(atoms=zero_cell, source={"cif": "x"})
    assert task.predict(inputs, _ctx(no_cell)).shapes["traj_output"]["periodic"] is False


def test_task_declares_its_contract():
    assert MlipMdTask.id == "mlip.md.v1"
    assert MlipMdTask.version == 1
    assert MlipMdTask.targets == ("local", "scarf")
    assert MlipMdTask.code_roles == ("janus",)
    assert MlipMdTask.structure_field == "structure"
    assert MlipMdTask.supercell_field == "supercell"
    assert MlipMdTask.allowlisted_fields == {"model": "model"}
    assert set(MlipMdTask.quantities) >= {"natoms", "steps"}
    assert MlipMdTask.output_types["traj_output"] == "TrajectoryData"
    assert MlipMdTask.units["n_frames"] == "frames"


def test_pins_are_json_clean_and_name_the_model_registry():
    assert json.loads(json.dumps(MlipMdTask.pins)) == MlipMdTask.pins
    assert MlipMdTask.pins["models"] == MODEL_REGISTRY


def test_output_types_cover_every_port_of_the_process_spec():
    spec = MlipMdTask.process_class().spec()
    ports = {name: port.valid_type.__name__ for name, port in spec.outputs.items()}
    assert MlipMdTask.output_types == ports


def test_build_inputs_passes_the_process_spec(aiida_localhost, aiida_code_installed, dummy_model):
    code = aiida_code_installed(default_calc_job_plugin="mlip.md")
    structure = StructureData(ase=bulk("Si", "diamond", a=5.43))
    ctx = BuildContext(target=TARGET, structure=structure, codes={"janus": code})

    builder = MlipMdTask().build_inputs(
        _inputs(steps=100, traj_every=10, temperature=500.0, timestep=0.5), ctx
    )

    spec = MlipMdTask.process_class().spec()
    assert spec.inputs.validate(builder._inputs(prune=True)) is None

    assert builder.struct.uuid == structure.uuid
    assert builder.code.uuid == code.uuid
    assert builder.model.architecture == "mace"
    assert builder.arch.value == "mace"
    assert builder.ensemble.value == "nvt"
    assert builder.device.value == "cpu"
    assert builder.md_kwargs.get_dict() == {
        "steps": 100,
        "temp": 500.0,
        "timestep": 0.5,
        "traj-every": 10,
        "stats-every": 1,
        "traj-file": "aiida-traj.xyz",
        "stats-file": "aiida-stats.dat",
    }
    assert builder.metadata.options.max_wallclock_seconds > 0


def test_build_inputs_takes_resources_from_the_target_role(
    aiida_localhost, aiida_code_installed, dummy_model
):
    code = aiida_code_installed(default_calc_job_plugin="mlip.md")
    target = _target(
        resources={
            "default": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            "janus": {"num_machines": 2, "num_mpiprocs_per_machine": 8, "queue_name": "gpu"},
        }
    )
    ctx = BuildContext(
        target=target,
        structure=StructureData(ase=bulk("Si", "diamond", a=5.43)),
        codes={"janus": code},
    )

    builder = MlipMdTask().build_inputs(_inputs(steps=100, traj_every=10), ctx)

    assert builder.metadata.options.resources == {
        "num_machines": 2,
        "num_mpiprocs_per_machine": 8,
    }
    assert builder.metadata.options.queue_name == "gpu"
    assert builder.metadata.options.max_wallclock_seconds == janus_common.MAX_WALLCLOCK_S


def test_build_inputs_falls_back_to_the_target_default_resources(
    aiida_localhost, aiida_code_installed, dummy_model
):
    code = aiida_code_installed(default_calc_job_plugin="mlip.md")
    target = _target(resources={"default": {"num_machines": 1, "num_mpiprocs_per_machine": 4}})
    ctx = BuildContext(
        target=target,
        structure=StructureData(ase=bulk("Si", "diamond", a=5.43)),
        codes={"janus": code},
    )

    builder = MlipMdTask().build_inputs(_inputs(steps=100, traj_every=10), ctx)

    assert builder.metadata.options.resources == {
        "num_machines": 1,
        "num_mpiprocs_per_machine": 4,
    }


def test_build_inputs_writes_defaults_explicitly(
    aiida_localhost, aiida_code_installed, dummy_model
):
    code = aiida_code_installed(default_calc_job_plugin="mlip.md")
    ctx = BuildContext(
        target=TARGET,
        structure=StructureData(ase=bulk("Si", "diamond", a=5.43)),
        codes={"janus": code},
    )
    md = MlipMdTask().build_inputs(_inputs(steps=1000), ctx).md_kwargs.get_dict()
    assert md["traj-every"] == 7
    assert md["stats-every"] == 7


def test_build_inputs_records_the_defaults_it_used(
    aiida_localhost, aiida_code_installed, dummy_model
):
    code = aiida_code_installed(default_calc_job_plugin="mlip.md")
    ctx = BuildContext(
        target=TARGET,
        structure=StructureData(ase=bulk("Si", "diamond", a=5.43)),
        codes={"janus": code},
    )
    MlipMdTask().build_inputs(_inputs(steps=1000, ensemble="npt", timestep=0.5), ctx)
    assert ctx.provenance == {
        "protocol": None,
        "overrides": {"ensemble": "npt", "timestep": 0.5, "traj_every": 7},
        "clean_workdir": "unsupported",
    }


def test_build_inputs_needs_the_stored_structure(
    aiida_localhost, aiida_code_installed, dummy_model
):
    code = aiida_code_installed(default_calc_job_plugin="mlip.md")
    with pytest.raises(ValueError):
        MlipMdTask().build_inputs(
            _inputs(), BuildContext(target=TARGET, structure=None, codes={"janus": code})
        )


def _md_node(
    *,
    traj_frames: int | None,
    steps: int = 100,
    traj_every: int = 10,
    state: ProcessState = ProcessState.FINISHED,
    exit_status: int | None = 0,
    with_results: bool = True,
):
    """Hand-built MD node with stored inputs and outputs, as the parser would leave them."""
    md_kwargs = Dict(
        {
            "steps": steps,
            "temp": 300.0,
            "timestep": 1.0,
            "traj-every": traj_every,
            "stats-every": 1,
            "traj-file": "aiida-traj.xyz",
            "stats-file": "aiida-stats.dat",
        }
    ).store()
    node = CalcJobNode()
    node.base.links.add_incoming(md_kwargs, link_type=LinkType.INPUT_CALC, link_label="md_kwargs")
    node.base.links.add_incoming(
        Str("nvt").store(), link_type=LinkType.INPUT_CALC, link_label="ensemble"
    )
    node.store()
    node.set_process_state(state)
    if exit_status is not None:
        node.set_exit_status(exit_status)

    if traj_frames is not None:
        atoms = bulk("Si", "diamond", a=5.43)
        traj = TrajectoryData([StructureData(ase=atoms) for _ in range(traj_frames)])
        traj.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="traj_output")
        traj.store()

    if with_results:
        results = Dict(
            {
                "info": {"struct": {"n_atoms": 2, "formula": "Si2"}},
                "start_time": "05/11/2026, 10:00:00",
                "end_time": "05/11/2026, 10:01:30",
            }
        )
        results.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="results_dict")
        results.store()
    return node


def test_finished_run_with_expected_frames(aiida_profile):
    node = _md_node(traj_frames=11)
    task = MlipMdTask()

    assert task.flags(node) == {"completed": True, "n_frames_ok": True}
    env = task.summarise(node)

    assert env.task_id == "mlip.md.v1"
    assert env.task_version == 1
    assert env.status == "finished"
    assert env.exit == {"code": 0, "message": None}
    assert env.flags == {"completed": True, "n_frames_ok": True}
    assert env.warnings == []
    assert env.headline["n_frames"] == {
        "value": 11,
        "unit": "frames",
        "cite": f"mlip.md.v1 [[aiida:{node.uuid}]] (pk={node.pk})",
    }
    assert env.headline["n_atoms"]["value"] == 2
    assert env.headline["n_atoms"]["unit"] == "atoms"
    assert env.headline["wall_time"]["value"] == 90.0
    assert env.headline["wall_time"]["unit"] == "s"
    assert env.outputs["traj_output"] == node.outputs.traj_output.uuid
    assert env.outputs["results_dict"] == node.outputs.results_dict.uuid
    assert env.extra["formula"] == "Si2"
    assert env.extra["ensemble"] == "nvt"


def test_classify_maps_a_finished_and_a_failed_run(aiida_profile):
    task = MlipMdTask()
    assert task.classify(_md_node(traj_frames=11)) == "finished"
    assert task.classify(_md_node(traj_frames=None, exit_status=305, with_results=False)) == (
        "failed"
    )


def test_frame_mismatch_fails_the_flag_and_warns(aiida_profile):
    node = _md_node(traj_frames=5)
    flags = MlipMdTask().flags(node)
    env = MlipMdTask().summarise(node)

    assert flags == {"completed": True, "n_frames_ok": False}
    assert env.flags == flags
    assert env.warnings == ["stored trajectory has 5 frames, expected 11"]


def test_failed_run_reports_the_spec_exit_message(aiida_profile):
    node = _md_node(traj_frames=None, exit_status=305, with_results=False)
    task = MlipMdTask()
    env = task.summarise(node)

    expected_message = (
        MlipMdTask.process_class().spec().exit_codes["ERROR_MISSING_OUTPUT_FILES"].message
    )
    assert env.status == "failed"
    assert env.exit == {"code": 305, "message": expected_message}
    assert task.flags(node) == {"completed": False, "n_frames_ok": None}
    assert env.headline == {}


def test_unfinished_run_has_unknowable_flags(aiida_profile):
    node = _md_node(traj_frames=None, state=ProcessState.RUNNING, exit_status=None)
    env = MlipMdTask().summarise(node)

    assert MlipMdTask().flags(node) == {"completed": None, "n_frames_ok": None}
    assert env.status == "running"
    assert env.exit == {"code": None, "message": None}


def test_observed_shapes_read_the_stored_trajectory(aiida_profile):
    node = _md_node(traj_frames=3)

    shapes = MlipMdTask().observed_shapes(node)

    assert shapes["traj_output"]["n_frames"] == 3
    assert shapes["traj_output"]["symbols"] == ["Si", "Si"]
    assert shapes["traj_output"]["natoms"] == 2
    assert shapes["traj_output"]["periodic"] is True


def test_observed_shapes_are_empty_without_a_trajectory(aiida_profile):
    assert MlipMdTask().observed_shapes(_md_node(traj_frames=None)) == {}
