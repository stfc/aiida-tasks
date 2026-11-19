"""dft.relax.v1: relax types, pinned inputs, both PwBaseWorkChain namespaces, prediction and
envelopes. No pw.x runs; builders are checked against the spec."""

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
from aiida_tasks.tasks.dft_relax import (
    MAX_META_ITERATIONS,
    NAMESPACES,
    DftRelaxInputs,
    DftRelaxTask,
)
from aiida_tasks.tasks.qe_common import PSEUDO_FAMILY
from aiida_tasks.tasks.workchain import check_pinned


def _resolved() -> ResolvedStructure:
    return ResolvedStructure(atoms=bulk("Fe", "bcc", a=2.87), source={"mp_id": "mp-1"})


def _stored_structure():
    return to_structure_data(_resolved()).store()


def _target(resources: dict | None = None) -> TargetConfig:
    return TargetConfig(
        name="local",
        computer="localhost",
        codes={"pw": "pw@localhost"},
        resources=resources or {"default": {"num_machines": 1, "num_mpiprocs_per_machine": 1}},
    )


def _step(structure: ResolvedStructure | None = None, upstream: dict | None = None) -> StepContext:
    return StepContext(target=_target(), structure=structure, upstream=upstream or {})


def _inputs(**kwargs) -> DftRelaxInputs:
    return DftRelaxInputs(structure={"mp_id": "mp-13"}, **kwargs)


def _build(code, inputs=None, target: TargetConfig | None = None):
    ctx = BuildContext(
        target=target or _target(), structure=_stored_structure(), codes={"pw": code}
    )
    return DftRelaxTask().build_inputs(inputs or _inputs(), ctx)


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
    assert DftRelaxTask.id == "dft.relax.v1"
    assert DftRelaxTask.version == 1
    assert DftRelaxTask.targets == ("local",)
    assert DftRelaxTask.code_roles == ("pw",)
    assert DftRelaxTask.structure_field == "structure"
    spec = DftRelaxTask.process_class().spec()
    assert DftRelaxTask.output_types == {
        name: port.valid_type.__name__ for name, port in spec.outputs.items()
    }
    registered = {ep.name: ep.value for ep in entry_points(group="aiida_tasks.tasks")}
    assert registered["dft.relax.v1"] == "aiida_tasks.tasks.dft_relax:DftRelaxTask"


def test_input_is_a_structure_a_relax_type_and_parallel_settings():
    schema = DftRelaxInputs.model_json_schema()
    assert set(schema["properties"]) == {"structure", "mpi_procs", "omp_threads", "relax_type"}
    assert schema["additionalProperties"] is False
    assert _inputs().relax_type == "positions_cell"
    for relax_type in ("volume", "shape", "cell"):
        with pytest.raises(ValidationError):
            _inputs(relax_type=relax_type)


def test_pins_are_json_clean_and_name_the_protocol_loop_and_family():
    assert json.loads(json.dumps(DftRelaxTask.pins)) == DftRelaxTask.pins
    assert DftRelaxTask.pins["pseudo_family"] == PSEUDO_FAMILY
    assert DftRelaxTask.pins["max_meta_convergence_iterations"] == MAX_META_ITERATIONS
    assert set(DftRelaxTask.pins["pinned_inputs"]) == {
        f"{namespace}.pw.parameters" for namespace in NAMESPACES
    }


def test_predict_bounds_the_calcjobs_and_counts_the_atoms():
    prediction = DftRelaxTask().predict(_inputs(), _step(_resolved()))

    assert prediction.quantities == {"calcjobs": 6.0, "natoms": 1.0}
    assert prediction.structure.symbols == ["Fe"]


def test_predicted_structure_has_an_unknown_cell_only_when_the_cell_relaxes():
    variable = DftRelaxTask().predict(_inputs(), _step(_resolved()))
    fixed = DftRelaxTask().predict(_inputs(relax_type="positions"), _step(_resolved()))

    assert variable.structure.cell is None
    assert fixed.structure.cell == [[float(x) for x in row] for row in _resolved().atoms.cell[:]]


def test_predict_chains_the_upstream_structure():
    inputs = DftRelaxInputs(structure={"step": 0, "output": "final_structure"})
    upstream = {0: Prediction(structure=PredictedStructure(natoms=4, symbols=["Fe"] * 4))}

    prediction = DftRelaxTask().predict(inputs, _step(upstream=upstream))

    assert prediction.quantities == {"calcjobs": 6.0, "natoms": 4.0}
    assert prediction.structure.symbols == ["Fe"] * 4


def test_validate_checks_the_family(clean_db):
    issues = DftRelaxTask().validate_inputs(_inputs(), _step(_resolved()))
    assert [i.code for i in issues] == ["pseudo_family_missing"]


def test_validate_accepts_a_covered_structure(fe_family):
    assert DftRelaxTask().validate_inputs(_inputs(), _step(_resolved())) == []


def test_build_sets_pseudos_and_cutoffs_in_both_namespaces(fe_family, pw_code):
    builder = _build(pw_code)

    for namespace in NAMESPACES:
        pw = builder[namespace]["pw"]
        assert pw["pseudos"]["Fe"].uuid == fe_family.get_pseudo("Fe").uuid
        system = pw["parameters"].get_dict()["SYSTEM"]
        assert system["ecutwfc"] == pytest.approx(CUTOFFS_RY["cutoff_wfc"])
        assert system["ecutrho"] == pytest.approx(CUTOFFS_RY["cutoff_rho"])


def test_build_a_variable_cell_relax_is_a_vc_relax_with_a_pressure_threshold(fe_family, pw_code):
    builder = _build(pw_code)

    for namespace in NAMESPACES:
        parameters = builder[namespace]["pw"]["parameters"].get_dict()
        assert parameters["CONTROL"]["calculation"] == "vc-relax"
        assert parameters["CELL"]["press_conv_thr"] > 0
    assert builder.meta_convergence.value is True
    assert builder.max_meta_convergence_iterations.value == MAX_META_ITERATIONS


def test_build_a_fixed_cell_relax_has_no_cell_namelist(fe_family, pw_code):
    builder = _build(pw_code, _inputs(relax_type="positions"))

    for namespace in NAMESPACES:
        parameters = builder[namespace]["pw"]["parameters"].get_dict()
        assert parameters["CONTROL"]["calculation"] == "relax"
        assert "CELL" not in parameters


def test_build_pins_the_inherited_values_in_both_namespaces(fe_family, pw_code):
    builder = _build(pw_code)

    for namespace in NAMESPACES:
        parameters = builder[namespace]["pw"]["parameters"].get_dict()
        assert parameters["SYSTEM"]["smearing"] == "cold"
        assert parameters["ELECTRONS"]["electron_maxstep"] == 80
        assert parameters["CONTROL"]["forc_conv_thr"] > 0


def test_pinned_values_missing_from_a_namespace_are_refused(fe_family, pw_code):
    builder = _build(pw_code)
    builder.base_init_relax.pw.parameters = orm.Dict({"CONTROL": {}, "SYSTEM": {}})

    with pytest.raises(TaskError) as excinfo:
        check_pinned("dft.relax.v1", builder, DftRelaxTask.pinned)
    (issue,) = excinfo.value.issues
    assert issue.code == "pinned_input_missing"
    assert "base_init_relax.pw.parameters" in issue.message


def test_build_applies_the_target_options_to_every_calculation(fe_family, pw_code):
    target = _target({"default": {"num_machines": 2, "num_mpiprocs_per_machine": 4}})
    inputs = _inputs(mpi_procs=8, omp_threads=2)
    builder = _build(pw_code, inputs, target)

    for namespace in NAMESPACES:
        options = builder[namespace]["pw"]["metadata"]["options"]
        assert options["resources"] == {"num_machines": 2, "num_mpiprocs_per_machine": 8}
        assert options["prepend_text"] == "export OMP_NUM_THREADS=2"


@pytest.mark.parametrize("relax_type", ["positions_cell", "positions"])
def test_builder_satisfies_the_workchain_spec(fe_family, pw_code, relax_type):
    builder = _build(pw_code, _inputs(relax_type=relax_type))
    spec_inputs = DftRelaxTask.process_class().spec().inputs
    assert spec_inputs.validate(builder._inputs(prune=True)) is None


def test_build_refuses_a_missing_family(clean_db, pw_code):
    with pytest.raises(TaskError) as excinfo:
        _build(pw_code)
    assert [i.code for i in excinfo.value.issues] == ["pseudo_family_missing"]


def _relax_node(*, exit_status: int | None = 0, with_output: bool = True):
    """A hand-built PwRelaxWorkChain node with the outputs a finished relax leaves."""
    parameters = orm.Dict({"CONTROL": {"calculation": "vc-relax"}}).store()
    node = orm.WorkChainNode()
    node.base.links.add_incoming(parameters, LinkType.INPUT_WORK, "base_relax__pw__parameters")
    node.store()
    node.set_process_state(ProcessState.FINISHED)
    if exit_status is not None:
        node.set_exit_status(exit_status)
    if not with_output:
        return node
    trajectory = orm.TrajectoryData()
    trajectory.set_trajectory(
        symbols=["Fe", "Fe"],
        positions=np.zeros((2, 2, 3)),
        stepids=np.arange(2),
        cells=np.tile(np.eye(3) * 2.87, (2, 1, 1)),
    )
    first, last = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]], [[0.0, 0.0, 0.01], [0.03, 0.04, 0.0]]
    trajectory.set_array("forces", np.array([first, last]))
    trajectory.set_array("stress", np.array([np.eye(3) * 9.0, np.diag([1.0, 2.0, 3.0])]))
    outputs = {
        "output_parameters": orm.Dict({"energy": -65.1, "energy_units": "eV"}),
        "output_structure": _stored_structure(),
        "output_trajectory": trajectory,
    }
    for label, output in outputs.items():
        output.store()
        output.base.links.add_incoming(node, LinkType.RETURN, label)
    return node


def test_finished_run_envelope_reports_the_last_frame(clean_db):
    node = _relax_node()
    envelope = DftRelaxTask().summarise(node)

    assert envelope.task_id == "dft.relax.v1"
    assert envelope.status == "finished"
    assert envelope.flags == {"completed": True}
    headline = {name: (item["value"], item["unit"]) for name, item in envelope.headline.items()}
    assert headline == {
        "total_energy": (-65.1, "eV"),
        "volume": (pytest.approx(2.87**3 / 2), "Å^3"),
        "max_force": (pytest.approx(0.05), "eV/Å"),
        "pressure": (pytest.approx(2.0), "GPa"),
    }
    cite = f"dft.relax.v1 [[aiida:{node.uuid}]] (pk={node.pk})"
    assert envelope.headline["total_energy"]["cite"] == cite
    assert {"output_structure", "output_parameters"} <= set(envelope.outputs)
    assert envelope.extra["parameters"]["CONTROL"]["calculation"] == "vc-relax"
    assert envelope.extra["pseudo_family"] == PSEUDO_FAMILY


def test_failed_run_has_no_headline(clean_db):
    node = _relax_node(exit_status=401, with_output=False)
    envelope = DftRelaxTask().summarise(node)

    assert DftRelaxTask().classify(node) == "failed"
    assert envelope.headline == {}
    assert envelope.flags == {"completed": False}
    assert envelope.exit["code"] == 401


def test_the_relaxed_structure_can_be_chained_into_the_next_step():
    assert DftRelaxTask.output_types["output_structure"] == "StructureData"


def test_the_policy_example_limits_calcjobs_to_the_upper_bound():
    policy = yaml.safe_load((PRESET_PATH.parent / "policy.example.yaml").read_text())
    limits = policy["tasks"]["dft.relax.v1@1"]["limits"]
    assert limits["calcjobs"] >= DftRelaxTask().predict(_inputs(), _step(_resolved())).quantities[
        "calcjobs"
    ]
