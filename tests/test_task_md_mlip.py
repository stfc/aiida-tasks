"""md.mlip.v1: schema, validation, predictions, builder against the process spec, and envelopes."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from aiida.common.links import LinkType
from aiida.engine import ProcessState
from aiida.orm import CalcJobNode, Dict, Str, StructureData, TrajectoryData
from ase import Atoms
from ase.build import bulk
from packaging.specifiers import SpecifierSet
from pydantic import ValidationError

from aiida_tasks.config import TargetConfig
from aiida_tasks.resolved import ResolvedStructure
from aiida_tasks.task import BuildContext, PredictedStructure, Prediction, StepContext
from aiida_tasks.tasks import md_mlip
from aiida_tasks.tasks.md_mlip import MODEL_REGISTRY, MdMlipInput, MdMlipTask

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


def _inputs(**overrides) -> MdMlipInput:
    fields = {"structure": {"mp_id": "mp-149"}, **overrides}
    return MdMlipInput(**fields)


def _ctx(structure: ResolvedStructure | None = None, upstream=None) -> StepContext:
    return StepContext(target=TARGET, structure=structure, upstream=upstream or {})


def test_schema_is_flat_and_described():
    schema = MdMlipInput.model_json_schema()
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
    assert MdMlipTask.input_model is MdMlipInput


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        _inputs(thermostat="nose")


def test_defaults():
    inputs = _inputs()
    assert inputs.supercell == (1, 1, 1)
    assert inputs.ensemble == "nvt"
    assert inputs.model == "mace-mp-0-medium"
    assert inputs.traj_every is None and inputs.stats_every is None


def test_registry_entry_is_mace_mp_0_medium():
    entry = MODEL_REGISTRY["mace-mp-0-medium"]
    assert entry["family"] == "mace"
    assert entry["architecture"] == "mace"
    assert entry["uri"].endswith("2023-12-03-mace-128-L1_epoch-199.model")


def test_validate_accepts_defaults():
    assert MdMlipTask().validate_inputs(_inputs(), _ctx(_structure())) == []


def test_validate_reports_each_bad_field_with_a_hint():
    task = MdMlipTask()
    bad = _inputs(
        temperature=0.0,
        steps=0,
        timestep=-1.0,
        supercell=(0, 1, 1),
        model="no-such-model",
        traj_every=0,
        stats_every=0,
    )
    issues = task.validate_inputs(bad, _ctx(_structure()))
    codes = {issue.code for issue in issues}

    assert codes == {
        "temperature_not_positive",
        "steps_not_positive",
        "timestep_not_positive",
        "supercell_not_positive",
        "unknown_model",
        "traj_every_not_positive",
        "stats_every_not_positive",
    }
    assert all(issue.hint for issue in issues)
    assert all(issue.severity == "error" for issue in issues)


def test_validate_rejects_traj_every_above_steps():
    issues = MdMlipTask().validate_inputs(_inputs(steps=50, traj_every=60), _ctx(_structure()))
    assert [issue.code for issue in issues] == ["traj_every_exceeds_steps"]
    assert issues[0].field == "traj_every"


def test_validate_flags_unresolved_structure():
    issues = MdMlipTask().validate_inputs(_inputs(), _ctx(None))
    assert [issue.code for issue in issues] == ["structure_unresolved"]


def test_validate_accepts_a_step_ref_whose_producer_has_not_run():
    inputs = _inputs(structure={"step": 0, "output": "final_structure"})
    assert MdMlipTask().validate_inputs(inputs, _ctx(None)) == []


def test_predict_defaults_give_about_150_frames_including_step_0():
    prediction = MdMlipTask().predict(_inputs(steps=1000), _ctx(_structure()))
    # ceil(1000 / 150) = 7, and 1000 // 7 + 1 = 143 stored frames.
    assert prediction.shapes["traj_output"]["n_frames"] == 143
    assert prediction.quantities["steps"] == 1000
    assert prediction.quantities["natoms"] == 2
    assert prediction.quantities["calcjobs"] == 1


def test_predict_frame_count_matches_janus_behaviour():
    # janus stores steps 0, traj_every, 2*traj_every, ... up to steps (verified in its
    # tests: steps=4, traj_every=3 gives 2 frames; steps=4, traj_every=1 gives 5).
    task = MdMlipTask()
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
    prediction = MdMlipTask().predict(_inputs(steps=100, traj_every=10), _ctx(structure))
    traj = prediction.shapes["traj_output"]

    assert traj["n_frames"] == 11
    assert traj["natoms"] == 16
    assert traj["symbols"] == ["Si"] * 16
    assert prediction.quantities["natoms"] == 16
    # float64 xyz, stored twice (traj_file and traj_output)
    assert prediction.quantities["stored_bytes"] == 16 * 11 * 3 * 8 * 2


def test_predict_without_structure_has_no_atom_numbers():
    prediction = MdMlipTask().predict(_inputs(steps=100, traj_every=10), _ctx(None))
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
    prediction = MdMlipTask().predict(inputs, _ctx(None, upstream))

    assert prediction.quantities["natoms"] == 8
    assert prediction.structure.natoms == 8
    assert "symbols" not in prediction.shapes["traj_output"]


def test_predict_periodic_flag_needs_pbc_and_a_nonzero_cell():
    task = MdMlipTask()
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
    assert MdMlipTask.id == "md.mlip.v1"
    assert MdMlipTask.version == 1
    assert MdMlipTask.targets == ("local", "scarf")
    assert MdMlipTask.code_roles == ("janus",)
    assert MdMlipTask.structure_field == "structure"
    assert MdMlipTask.supercell_field == "supercell"
    assert MdMlipTask.allowlisted_fields == {"model": "model"}
    assert set(MdMlipTask.quantities) >= {"natoms", "steps"}
    assert MdMlipTask.output_types["traj_output"] == "TrajectoryData"
    assert MdMlipTask.units["n_frames"] == "frames"


def test_pins_are_json_clean_and_name_the_model_registry():
    assert json.loads(json.dumps(MdMlipTask.pins)) == MdMlipTask.pins
    assert MdMlipTask.pins["models"] == MODEL_REGISTRY


def test_output_types_cover_every_port_of_the_process_spec():
    spec = MdMlipTask.process_class().spec()
    ports = {name: port.valid_type.__name__ for name, port in spec.outputs.items()}
    assert MdMlipTask.output_types == ports


def test_module_import_loads_no_mlip_runtime():
    code = (
        "import sys, aiida_tasks.tasks.md_mlip as m;"
        "bad = [n for n in ('torch', 'mace', 'janus_core') if n in sys.modules];"
        "print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_preflight_flags_a_target_without_a_janus_code():
    issues = MdMlipTask().preflight(_target(codes={}))
    assert [issue.code for issue in issues] == ["janus_unavailable"]
    assert issues[0].severity == "error"


def test_preflight_passes_the_target_janus_label_to_the_check(monkeypatch):
    seen = []

    def fake_check(label):
        seen.append(label)
        return True, "janus-core 0.9.1 satisfies"

    monkeypatch.setattr(md_mlip, "_janus_check", fake_check)
    target = _target(codes={"janus": "janus-scarf@scarf"})

    assert MdMlipTask().preflight(target) == []
    assert seen == ["janus-scarf@scarf"]


def test_preflight_reports_a_failed_check_as_an_error_issue(monkeypatch):
    monkeypatch.setattr(md_mlip, "_janus_check", lambda label: (False, "janus is too old"))

    issues = MdMlipTask().preflight(TARGET)

    assert [issue.code for issue in issues] == ["janus_unavailable"]
    assert issues[0].message == "janus is too old"
    assert issues[0].severity == "error"


def test_preflight_turns_an_unexpected_exception_into_an_issue(monkeypatch):
    def boom(label):
        raise RuntimeError("docker daemon is down")

    monkeypatch.setattr(md_mlip, "_janus_check", boom)

    issues = MdMlipTask().preflight(TARGET)

    assert [issue.code for issue in issues] == ["janus_unavailable"]
    assert "docker daemon is down" in issues[0].message


def test_janus_version_verdict_accepts_a_matching_janus():
    ok, message = md_mlip._janus_version_verdict(
        0, "janus-core 0.9.1\n", "janus:0.9", SpecifierSet(">=0.9,<0.10"), ["docker"]
    )
    assert ok is True
    assert "0.9.1" in message


def test_janus_version_verdict_rejects_a_mismatched_janus():
    ok, message = md_mlip._janus_version_verdict(
        0, "janus-core 0.8.0\n", "janus:0.8", SpecifierSet(">=0.9,<0.10"), ["docker"]
    )
    assert ok is False
    assert "janus:0.8" in message


def test_janus_version_verdict_rejects_a_failed_or_silent_run():
    required = SpecifierSet(">=0.9,<0.10")
    failed, _ = md_mlip._janus_version_verdict(1, "boom", "janus:0.9", required, ["docker"])
    silent, _ = md_mlip._janus_version_verdict(0, "no numbers", "janus:0.9", required, ["docker"])
    assert failed is False
    assert silent is False


@pytest.fixture
def dummy_model(tmp_path, monkeypatch):
    """Replace the MACE download with a local placeholder file."""
    from aiida_mlip.data.model import ModelData

    path = tmp_path / "dummy.model"
    path.write_bytes(b"not a real model")

    def fake_from_uri(uri, architecture, **kwargs):
        return ModelData.from_local(path, architecture=architecture)

    monkeypatch.setattr(ModelData, "from_uri", fake_from_uri)
    return path


def test_build_inputs_passes_the_process_spec(aiida_localhost, aiida_code_installed, dummy_model):
    code = aiida_code_installed(default_calc_job_plugin="mlip.md")
    structure = StructureData(ase=bulk("Si", "diamond", a=5.43))
    ctx = BuildContext(target=TARGET, structure=structure, codes={"janus": code})

    builder = MdMlipTask().build_inputs(
        _inputs(steps=100, traj_every=10, temperature=500.0, timestep=0.5), ctx
    )

    spec = MdMlipTask.process_class().spec()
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

    builder = MdMlipTask().build_inputs(_inputs(steps=100, traj_every=10), ctx)

    assert builder.metadata.options.resources == {
        "num_machines": 2,
        "num_mpiprocs_per_machine": 8,
    }
    assert builder.metadata.options.queue_name == "gpu"
    assert builder.metadata.options.max_wallclock_seconds == md_mlip.MAX_WALLCLOCK_S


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

    builder = MdMlipTask().build_inputs(_inputs(steps=100, traj_every=10), ctx)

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
    md = MdMlipTask().build_inputs(_inputs(steps=1000), ctx).md_kwargs.get_dict()
    assert md["traj-every"] == 7
    assert md["stats-every"] == 7


def test_build_inputs_needs_the_stored_structure(
    aiida_localhost, aiida_code_installed, dummy_model
):
    code = aiida_code_installed(default_calc_job_plugin="mlip.md")
    with pytest.raises(ValueError):
        MdMlipTask().build_inputs(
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
    task = MdMlipTask()

    assert task.flags(node) == {"completed": True, "n_frames_ok": True}
    env = task.summarise(node)

    assert env.task_id == "md.mlip.v1"
    assert env.task_version == 1
    assert env.status == "finished"
    assert env.exit == {"code": 0, "message": None}
    assert env.flags == {"completed": True, "n_frames_ok": True}
    assert env.warnings == []
    assert env.headline["n_frames"] == {
        "value": 11,
        "unit": "frames",
        "cite": f"md.mlip.v1 pk={node.pk}",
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
    task = MdMlipTask()
    assert task.classify(_md_node(traj_frames=11)) == "finished"
    assert task.classify(_md_node(traj_frames=None, exit_status=305, with_results=False)) == (
        "failed"
    )


def test_frame_mismatch_fails_the_flag_and_warns(aiida_profile):
    node = _md_node(traj_frames=5)
    flags = MdMlipTask().flags(node)
    env = MdMlipTask().summarise(node)

    assert flags == {"completed": True, "n_frames_ok": False}
    assert env.flags == flags
    assert env.warnings == ["stored trajectory has 5 frames, expected 11"]


def test_failed_run_reports_the_spec_exit_message(aiida_profile):
    node = _md_node(traj_frames=None, exit_status=305, with_results=False)
    task = MdMlipTask()
    env = task.summarise(node)

    expected_message = (
        MdMlipTask.process_class().spec().exit_codes["ERROR_MISSING_OUTPUT_FILES"].message
    )
    assert env.status == "failed"
    assert env.exit == {"code": 305, "message": expected_message}
    assert task.flags(node) == {"completed": False, "n_frames_ok": None}
    assert env.headline == {}


def test_unfinished_run_has_unknowable_flags(aiida_profile):
    node = _md_node(traj_frames=None, state=ProcessState.RUNNING, exit_status=None)
    env = MdMlipTask().summarise(node)

    assert MdMlipTask().flags(node) == {"completed": None, "n_frames_ok": None}
    assert env.status == "running"
    assert env.exit == {"code": None, "message": None}


def test_observed_shapes_read_the_stored_trajectory(aiida_profile):
    node = _md_node(traj_frames=3)

    shapes = MdMlipTask().observed_shapes(node)

    assert shapes["traj_output"]["n_frames"] == 3
    assert shapes["traj_output"]["symbols"] == ["Si", "Si"]
    assert shapes["traj_output"]["natoms"] == 2
    assert shapes["traj_output"]["periodic"] is True


def test_observed_shapes_are_empty_without_a_trajectory(aiida_profile):
    assert MdMlipTask().observed_shapes(_md_node(traj_frames=None)) == {}
