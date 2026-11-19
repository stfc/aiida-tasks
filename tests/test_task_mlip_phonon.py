"""mlip.phonon.v1: schema, validation, predictions, builder against the process spec, envelopes."""

from __future__ import annotations

import io
import lzma

import h5py
import numpy as np
import pytest
import yaml
from aiida.common.links import LinkType
from aiida.engine import ProcessState
from aiida.orm import CalcJobNode, Dict, Float, SinglefileData, Str, StructureData
from ase.build import bulk
from pydantic import ValidationError

from aiida_tasks.config import TargetConfig
from aiida_tasks.resolved import ResolvedStructure
from aiida_tasks.task import BuildContext, PredictedStructure, Prediction, StepContext
from aiida_tasks.tasks import mlip_phonon
from aiida_tasks.tasks.mlip_phonon import MlipPhononInputs, MlipPhononTask

TARGET = TargetConfig(
    name="local",
    computer="localhost",
    codes={"janus": "janus@localhost"},
    resources={"default": {"num_machines": 1, "num_mpiprocs_per_machine": 1}},
)


def _structure() -> ResolvedStructure:
    return ResolvedStructure(atoms=bulk("Si", "diamond", a=5.43), source={"mp_id": "mp-149"})


def _inputs(**overrides) -> MlipPhononInputs:
    fields = {"structure": {"mp_id": "mp-149"}, "supercell": [2, 2, 2], **overrides}
    return MlipPhononInputs(**fields)


def _ctx(structure: ResolvedStructure | None = None, upstream=None) -> StepContext:
    return StepContext(target=TARGET, structure=structure, upstream=upstream or {})


def test_schema_is_flat_and_described():
    schema = MlipPhononInputs.model_json_schema()
    props = schema["properties"]

    assert schema["additionalProperties"] is False
    assert set(props) == {"structure", "supercell", "displacement", "model"}
    assert "supercell" in schema["required"]
    assert all(prop.get("description") for prop in props.values())
    assert MlipPhononTask.input_model is MlipPhononInputs


def test_supercell_is_required():
    with pytest.raises(ValidationError):
        MlipPhononInputs(structure={"mp_id": "mp-149"})


def test_defaults():
    inputs = _inputs()
    assert inputs.displacement == 0.01
    assert inputs.model == "mace-mp-0-medium"


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        _inputs(dos=True)


def test_validate_accepts_defaults_and_flags_bad_supercells():
    task = MlipPhononTask()
    assert task.validate_inputs(_inputs(), _ctx(_structure())) == []

    issues = task.validate_inputs(_inputs(supercell=[0, 2, 2]), _ctx(_structure()))
    assert [issue.code for issue in issues] == ["supercell_not_positive"]
    assert issues[0].field == "supercell"


def test_validate_flags_unresolved_structure_and_unknown_model():
    issues = MlipPhononTask().validate_inputs(_inputs(model="nope"), _ctx())
    assert {issue.code for issue in issues} == {"structure_unresolved", "unknown_model"}


def test_predict_counts_the_displaced_supercell_atoms():
    prediction = MlipPhononTask().predict(_inputs(), _ctx(_structure()))

    assert prediction.quantities == {"natoms": 2 * 8, "calcjobs": 1.0}
    assert prediction.structure is None


def test_predict_chained_step_takes_natoms_from_upstream():
    upstream = Prediction(structure=PredictedStructure(natoms=2))
    inputs = _inputs(structure={"step": 0, "output": "final_structure"}, supercell=[3, 3, 3])

    prediction = MlipPhononTask().predict(inputs, _ctx(upstream={0: upstream}))

    assert prediction.quantities == {"natoms": 2 * 27, "calcjobs": 1.0}


def test_chained_step_without_an_upstream_structure_is_refused():
    inputs = _inputs(structure={"step": 0, "output": "final_structure"})
    issues = MlipPhononTask().validate_inputs(inputs, _ctx())
    assert [issue.code for issue in issues] == ["upstream_structure_missing"]


def test_predict_without_any_structure_leaves_natoms_out():
    prediction = MlipPhononTask().predict(_inputs(), _ctx())
    assert prediction.quantities == {"calcjobs": 1.0}


def test_no_supercell_is_derived_by_the_kernel():
    assert MlipPhononTask.supercell_field is None
    assert MlipPhononTask().derive_structure(_structure().atoms, _inputs()) is None


def test_task_declares_its_contract():
    task = MlipPhononTask()
    assert task.id == "mlip.phonon.v1" and task.version == 1
    assert task.targets == ("local",)
    assert task.code_roles == ("janus",)
    assert task.allowlisted_fields == {"model": "model"}
    assert task.process_class().__name__ == "Phonons"


def test_pins_hold_the_settings_the_plugin_requires():
    pins = MlipPhononTask.pins
    assert pins["bands"] is True
    assert pins["dos"] is False and pins["pdos"] is False
    assert pins["n_qpoints"] == 51
    assert pins["imaginary_tolerance_thz"] == mlip_phonon.IMAGINARY_TOLERANCE_THZ


def test_output_types_cover_every_port_of_the_process_spec():
    spec = MlipPhononTask.process_class().spec()
    for port in ("phonon_output", "force_constants", "dos", "pdos", "band_structure"):
        assert port in spec.outputs
        assert port in MlipPhononTask.output_types


def test_build_inputs_passes_the_process_spec(aiida_localhost, aiida_code_installed, dummy_model):
    code = aiida_code_installed(default_calc_job_plugin="mlip.ph")
    structure = StructureData(ase=bulk("Si", "diamond", a=5.43))
    ctx = BuildContext(target=TARGET, structure=structure, codes={"janus": code})

    builder = MlipPhononTask().build_inputs(_inputs(supercell=[3, 2, 2], displacement=0.02), ctx)

    spec = MlipPhononTask.process_class().spec()
    assert spec.inputs.validate(builder._inputs(prune=True)) is None
    assert builder.struct.uuid == structure.uuid
    assert builder.code.uuid == code.uuid
    assert builder.supercell.value == "3 2 2"
    assert builder.displacement.value == 0.02
    assert builder.n_qpoints.value == 51
    assert builder.bands.value is True
    assert builder.dos.value is False
    assert builder.no_hdf5.value is False
    assert builder.metadata.options.resources == {
        "num_machines": 1,
        "num_mpiprocs_per_machine": 1,
    }


def test_build_inputs_needs_the_stored_structure(
    aiida_localhost, aiida_code_installed, dummy_model
):
    code = aiida_code_installed(default_calc_job_plugin="mlip.ph")
    with pytest.raises(ValueError):
        MlipPhononTask().build_inputs(
            _inputs(), BuildContext(target=TARGET, structure=None, codes={"janus": code})
        )


def _bands_document(frequencies_per_point: list[list[float]]) -> bytes:
    document = {
        "phonon": [
            {
                "q-position": [0.0, 0.0, float(i)],
                "distance": float(i),
                "band": [{"frequency": f} for f in point],
            }
            for i, point in enumerate(frequencies_per_point)
        ]
    }
    return yaml.safe_dump(document).encode()


def _bands_hdf5(frequencies_per_point: list[list[float]]) -> bytes:
    """A band file laid out like janus-core's: frequency is (path, q-point, band)."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as bands:
        bands["frequency"] = np.array([frequencies_per_point])
    return buffer.getvalue()


def _phonon_node(
    *,
    bands: bytes | None,
    compressed: bool = True,
    name: str | None = None,
    state: ProcessState = ProcessState.FINISHED,
    exit_status: int | None = 0,
    supercell_matrix: list[list[int]] | None = None,
):
    """Hand-built phonon node with the inputs and outputs the parser would leave."""
    node = CalcJobNode()
    node.base.links.add_incoming(
        Str("2 2 2").store(), link_type=LinkType.INPUT_CALC, link_label="supercell"
    )
    node.base.links.add_incoming(
        Float(0.01).store(), link_type=LinkType.INPUT_CALC, link_label="displacement"
    )
    node.store()
    node.set_process_state(state)
    if exit_status is not None:
        node.set_exit_status(exit_status)

    if bands is not None:
        if name is not None:
            content = bands
        elif compressed:
            name, content = "aiida-auto_bands.yml.xz", lzma.compress(bands)
        else:
            name, content = "aiida-auto_bands.yml", bands
        output = SinglefileData(io.BytesIO(content), filename=name)
        output.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="band_structure")
        output.store()

    matrix = supercell_matrix or [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    results = Dict({"supercell_matrix": matrix})
    results.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="results_dict")
    results.store()
    return node


STABLE_BANDS = [[0.0, 1.2, 4.5], [-0.01, 1.0, 4.4], [0.0, 1.1, 4.6]]
UNSTABLE_BANDS = [[0.0, 1.2, 4.5], [-0.5, -0.3, 4.4], [-0.02, 1.1, 4.6]]


def test_stable_run_reports_minimum_frequency_and_no_imaginary_modes(aiida_profile):
    node = _phonon_node(bands=_bands_document(STABLE_BANDS))
    task = MlipPhononTask()

    assert task.flags(node) == {"completed": True, "stable": True}
    env = task.summarise(node)

    assert env.status == "finished"
    assert env.headline["supercell"]["value"] == [2, 2, 2]
    assert env.headline["imaginary_modes"] == {
        "value": 0,
        "unit": "modes",
        "cite": f"mlip.phonon.v1 [[aiida:{node.uuid}]] (pk={node.pk})",
    }
    assert env.headline["min_frequency"]["value"] == pytest.approx(-0.01)
    assert env.headline["min_frequency"]["unit"] == "THz"
    assert env.extra["supercell"] == [2, 2, 2]
    assert env.extra["displacement"] == 0.01


def test_imaginary_modes_are_counted_per_band_and_q_point(aiida_profile):
    node = _phonon_node(bands=_bands_document(UNSTABLE_BANDS))
    env = MlipPhononTask().summarise(node)

    assert env.headline["imaginary_modes"]["value"] == 2
    assert env.headline["min_frequency"]["value"] == pytest.approx(-0.5)
    assert env.flags == {"completed": True, "stable": False}


def test_plain_band_file_is_read_as_well(aiida_profile):
    node = _phonon_node(bands=_bands_document(STABLE_BANDS), compressed=False)
    assert MlipPhononTask().flags(node) == {"completed": True, "stable": True}


def test_hdf5_band_file_is_read_as_well(aiida_profile):
    stable = _phonon_node(bands=_bands_hdf5(STABLE_BANDS), name="aiida-auto_bands.hdf5")
    assert MlipPhononTask().flags(stable) == {"completed": True, "stable": True}

    unstable = _phonon_node(bands=_bands_hdf5(UNSTABLE_BANDS), name="aiida-auto_bands.hdf5")
    env = MlipPhononTask().summarise(unstable)
    assert env.headline["imaginary_modes"]["value"] == 2
    assert env.headline["min_frequency"]["value"] == pytest.approx(-0.5)


def test_missing_band_file_leaves_stability_unknown(aiida_profile):
    node = _phonon_node(bands=None)
    env = MlipPhononTask().summarise(node)

    assert env.flags == {"completed": True, "stable": None}
    assert "imaginary_modes" not in env.headline
    assert env.warnings == ["the run finished without a band structure file"]


def test_failed_run_reports_the_exit_and_no_stability(aiida_profile):
    node = _phonon_node(bands=None, state=ProcessState.EXCEPTED, exit_status=305)
    task = MlipPhononTask()

    assert task.classify(node) == "failed"
    assert task.flags(node) == {"completed": False, "stable": None}
    assert task.summarise(node).exit["code"] == 305
