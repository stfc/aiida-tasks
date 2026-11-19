"""dft.bands.v1: the SCF and bands namespaces, pinned inputs, the band gap and envelopes. No pw.x
runs; builders are checked against the spec."""

from __future__ import annotations

import json
from importlib.metadata import entry_points

import numpy as np
import pytest
import yaml
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import ProcessState
from ase.build import bulk
from pydantic import ValidationError
from task_fixtures import CUTOFFS_RY, sssp_family

from aiida_tasks.compute import PRESET_PATH
from aiida_tasks.config import TargetConfig
from aiida_tasks.models import TaskError
from aiida_tasks.resolved import ResolvedStructure
from aiida_tasks.structure import to_structure_data
from aiida_tasks.task import BuildContext, PredictedStructure, Prediction, StepContext
from aiida_tasks.tasks.dft_bands import (
    BANDS_KPOINTS_DISTANCE,
    NBANDS_FACTOR,
    DftBandsInputs,
    DftBandsTask,
)
from aiida_tasks.tasks.qe_common import PSEUDO_FAMILY
from aiida_tasks.tasks.workchain import check_pinned

NAMESPACES = ("scf", "bands")


def _resolved(pbc: bool = True) -> ResolvedStructure:
    atoms = bulk("Fe", "bcc", a=2.87)
    atoms.pbc = pbc
    return ResolvedStructure(atoms=atoms, source={"mp_id": "mp-1"})


def _target(resources: dict | None = None) -> TargetConfig:
    return TargetConfig(
        name="local",
        computer="localhost",
        codes={"pw": "pw@localhost"},
        resources=resources or {"default": {"num_machines": 1, "num_mpiprocs_per_machine": 1}},
    )


def _step(structure: ResolvedStructure | None = None, upstream: dict | None = None) -> StepContext:
    return StepContext(target=_target(), structure=structure, upstream=upstream or {})


def _inputs(**kwargs) -> DftBandsInputs:
    return DftBandsInputs(structure={"mp_id": "mp-13"}, **kwargs)


def _build(code, inputs=None, target: TargetConfig | None = None):
    structure = to_structure_data(_resolved()).store()
    ctx = BuildContext(target=target or _target(), structure=structure, codes={"pw": code})
    return DftBandsTask().build_inputs(inputs or _inputs(), ctx)


@pytest.fixture
def clean_db(aiida_profile_clean):
    return aiida_profile_clean


@pytest.fixture
def fe_family(clean_db):
    return sssp_family({"Fe": 8.0})


@pytest.fixture
def pw_code(clean_db, bare_localhost):
    return orm.InstalledCode(
        label="dry-run-pw",
        computer=bare_localhost,
        filepath_executable="/bin/true",
        default_calc_job_plugin="quantumespresso.pw",
    ).store()


def test_contract_and_entry_point(clean_db):
    assert DftBandsTask.id == "dft.bands.v1"
    assert DftBandsTask.version == 1
    assert DftBandsTask.targets == ("local",)
    assert DftBandsTask.code_roles == ("pw",)
    assert DftBandsTask.structure_field == "structure"
    spec = DftBandsTask.process_class().spec()
    assert DftBandsTask.output_types == {
        name: port.valid_type.__name__ for name, port in spec.outputs.items()
    }
    registered = {ep.name: ep.value for ep in entry_points(group="aiida_tasks.tasks")}
    assert registered["dft.bands.v1"] == "aiida_tasks.tasks.dft_bands:DftBandsTask"


def test_input_is_a_structure_and_parallel_settings_only():
    schema = DftBandsInputs.model_json_schema()
    assert set(schema["properties"]) == {"structure", "mpi_procs", "omp_threads"}
    with pytest.raises(ValidationError):
        _inputs(bands_kpoints_distance=0.01)


def test_pins_are_json_clean_and_name_the_bands_settings():
    assert json.loads(json.dumps(DftBandsTask.pins)) == DftBandsTask.pins
    assert DftBandsTask.pins["bands_kpoints_distance"] == BANDS_KPOINTS_DISTANCE
    assert DftBandsTask.pins["nbands_factor"] == NBANDS_FACTOR
    assert set(DftBandsTask.pins["pinned_inputs"]) == {f"{n}.pw.parameters" for n in NAMESPACES}


def test_predict_counts_two_calcjobs_and_the_input_atoms():
    prediction = DftBandsTask().predict(_inputs(), _step(_resolved()))

    assert prediction.quantities == {"calcjobs": 2.0, "natoms": 1.0}
    assert prediction.structure is None


def test_predict_chains_the_upstream_structure():
    inputs = DftBandsInputs(structure={"step": 0, "output": "output_structure"})
    upstream = {0: Prediction(structure=PredictedStructure(natoms=4, symbols=["Fe"] * 4))}

    prediction = DftBandsTask().predict(inputs, _step(upstream=upstream))

    assert prediction.quantities == {"calcjobs": 2.0, "natoms": 4.0}


def test_validate_refuses_a_structure_that_is_not_periodic(fe_family):
    issues = DftBandsTask().validate_inputs(_inputs(), _step(_resolved(pbc=False)))
    assert [i.code for i in issues] == ["structure_not_periodic"]
    assert DftBandsTask().validate_inputs(_inputs(), _step(_resolved())) == []


def test_validate_checks_the_family(clean_db):
    issues = DftBandsTask().validate_inputs(_inputs(), _step(_resolved()))
    assert [i.code for i in issues] == ["pseudo_family_missing"]


def test_build_sets_pseudos_and_cutoffs_in_both_calculations(fe_family, pw_code):
    builder = _build(pw_code)

    for namespace in NAMESPACES:
        pw = builder[namespace]["pw"]
        assert pw["pseudos"]["Fe"].uuid == fe_family.get_pseudo("Fe").uuid
        system = pw["parameters"].get_dict()["SYSTEM"]
        assert system["ecutwfc"] == pytest.approx(CUTOFFS_RY["cutoff_wfc"])
        assert system["ecutrho"] == pytest.approx(CUTOFFS_RY["cutoff_rho"])


def test_build_runs_scf_then_bands_with_the_pinned_settings(fe_family, pw_code):
    builder = _build(pw_code)

    assert builder.scf.pw.parameters.get_dict()["CONTROL"]["calculation"] == "scf"
    assert builder.bands.pw.parameters.get_dict()["CONTROL"]["calculation"] == "bands"
    assert builder.bands_kpoints_distance.value == pytest.approx(BANDS_KPOINTS_DISTANCE)
    assert builder.nbands_factor.value == pytest.approx(NBANDS_FACTOR)


def test_pinned_values_missing_from_the_bands_namespace_are_refused(fe_family, pw_code):
    builder = _build(pw_code)
    builder.bands.pw.parameters = orm.Dict({"CONTROL": {"calculation": "bands"}})

    with pytest.raises(TaskError) as excinfo:
        check_pinned("dft.bands.v1", builder, DftBandsTask.pinned)
    (issue,) = excinfo.value.issues
    assert "bands.pw.parameters" in issue.message


def test_build_applies_the_target_options_to_both_calculations(fe_family, pw_code):
    target = _target({"default": {"num_machines": 2, "num_mpiprocs_per_machine": 4}})
    builder = _build(pw_code, _inputs(mpi_procs=8, omp_threads=2), target)

    for namespace in NAMESPACES:
        options = builder[namespace]["pw"]["metadata"]["options"]
        assert options["resources"] == {"num_machines": 2, "num_mpiprocs_per_machine": 8}
        assert options["prepend_text"] == "export OMP_NUM_THREADS=2"


def test_builder_satisfies_the_workchain_spec(fe_family, pw_code):
    builder = _build(pw_code)
    assert DftBandsTask.process_class().spec().inputs.validate(builder._inputs(prune=True)) is None


def test_build_refuses_a_missing_family(clean_db, pw_code):
    with pytest.raises(TaskError) as excinfo:
        _build(pw_code)
    assert [i.code for i in excinfo.value.issues] == ["pseudo_family_missing"]


def _bands_node(
    bands: list[list[float]] | None,
    *,
    electrons: float | None = 8.0,
    fermi_energy: float = 5.2,
    exit_status: int = 0,
):
    """A hand-built PwBandsWorkChain node with an SCF Dict and, unless `bands` is None, a
    BandsData (k-points x bands)."""
    node = orm.WorkChainNode().store()
    node.set_process_state(ProcessState.FINISHED)
    node.set_exit_status(exit_status)
    outputs: dict[str, orm.Data] = {}
    if bands is not None:
        data = orm.BandsData()
        data.set_kpoints([[0.0, 0.0, 0.0]] * len(bands))
        data.set_bands(np.array(bands), units="eV")
        outputs["band_structure"] = data
        scf = {"fermi_energy": fermi_energy, "fermi_energy_units": "eV"}
        if electrons is not None:
            scf["number_of_electrons"] = electrons
        outputs["scf_parameters"] = orm.Dict(scf)
    for label, output in outputs.items():
        output.store()
        output.base.links.add_incoming(node, LinkType.RETURN, label)
    return node


INSULATOR = [[-5.0, -4.0, -3.0, -2.0, 3.0, 4.0], [-5.0, -4.0, -3.0, -1.0, 2.5, 5.0]]


def _gap(node):
    return DftBandsTask().summarise(node).headline.get("band_gap", {}).get("value")


def test_band_gap_is_the_conduction_minimum_minus_the_valence_maximum(clean_db):
    assert _gap(_bands_node(INSULATOR)) == pytest.approx(3.5)


def test_band_gap_does_not_depend_on_where_smearing_puts_the_fermi_energy(clean_db):
    inside_the_valence_band = _bands_node(INSULATOR, fermi_energy=-1.2)
    assert _gap(inside_the_valence_band) == pytest.approx(3.5)


def test_overlapping_bands_have_no_gap(clean_db):
    overlap = [[-5.0, -4.0, -3.0, -2.0, -1.5, 4.0], [-5.0, -4.0, -3.0, 1.0, 2.0, 5.0]]
    assert _gap(_bands_node(overlap)) == 0.0


def test_an_odd_electron_count_is_a_metal(clean_db):
    assert _gap(_bands_node(INSULATOR, electrons=7.0)) == 0.0


def test_band_gap_is_absent_without_conduction_bands_or_an_electron_count(clean_db):
    assert _gap(_bands_node([[-5.0, -4.0, -3.0, -2.0]])) is None
    assert _gap(_bands_node(INSULATOR, electrons=None)) is None


def test_finished_run_envelope_reports_fermi_energy_and_gap(clean_db):
    node = _bands_node(INSULATOR)
    envelope = DftBandsTask().summarise(node)

    assert envelope.task_id == "dft.bands.v1"
    assert envelope.status == "finished"
    assert envelope.flags == {"completed": True}
    assert envelope.headline["fermi_energy"] == {
        "value": 5.2,
        "unit": "eV",
        "cite": f"dft.bands.v1 [[aiida:{node.uuid}]] (pk={node.pk})",
    }
    assert envelope.headline["band_gap"]["unit"] == "eV"
    assert {"band_structure", "scf_parameters"} <= set(envelope.outputs)
    assert envelope.extra["pseudo_family"] == PSEUDO_FAMILY


def test_failed_run_has_no_headline(clean_db):
    node = _bands_node(None, exit_status=403)
    envelope = DftBandsTask().summarise(node)

    assert DftBandsTask().classify(node) == "failed"
    assert envelope.headline == {}
    assert envelope.exit["code"] == 403


def test_the_policy_example_limits_calcjobs_to_the_prediction():
    policy = yaml.safe_load((PRESET_PATH.parent / "policy.example.yaml").read_text())
    limits = policy["tasks"]["dft.bands.v1@1"]["limits"]
    assert limits["calcjobs"] == DftBandsTask().predict(_inputs(), _step(_resolved())).quantities[
        "calcjobs"
    ]
