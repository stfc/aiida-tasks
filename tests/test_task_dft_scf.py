"""dft.scf.v1: family and cutoffs, pinned inputs, validation, submit and envelopes. No pw.x runs;
builders are checked against the spec."""

from __future__ import annotations

import io
import json
from importlib import metadata
from importlib.metadata import entry_points

import pytest
import yaml
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import ProcessState
from aiida.engine.launch import instantiate_process
from aiida.manage import manager
from aiida.plugins import WorkflowFactory
from aiida_pseudo.data.pseudo import UpfData
from aiida_pseudo.groups.family import SsspFamily
from ase.build import bulk
from pydantic import ValidationError

from aiida_tasks.compute import PRESET_PATH
from aiida_tasks.config import TargetConfig
from aiida_tasks.models import TaskError
from aiida_tasks.resolved import ResolvedStructure
from aiida_tasks.structure import to_structure_data
from aiida_tasks.task import BuildContext, PredictedStructure, Prediction, StepContext
from aiida_tasks.tasks import qe_common
from aiida_tasks.tasks.dft_scf import PROTOCOL, DftScfInputs, DftScfTask, _overrides
from aiida_tasks.tasks.qe_common import PSEUDO_FAMILY
from aiida_tasks.tasks.workchain import check_pinned

UPF = """<UPF version="2.0.1">
  <PP_HEADER
    element="{element}"
    z_valence="{z_valence}"
    core_correction="F"
  />
</UPF>
"""
CUTOFFS_RY = {"cutoff_wfc": 45.0, "cutoff_rho": 360.0}


def _family(elements: dict[str, float]) -> SsspFamily:
    """A stored SSSP-labelled family with one pseudo per element and cutoffs in Ry."""
    family = SsspFamily(label=PSEUDO_FAMILY).store()
    pseudos = []
    for element, z_valence in elements.items():
        content = UPF.format(element=element, z_valence=z_valence).encode()
        pseudos.append(UpfData(io.BytesIO(content), filename=f"{element}.upf").store())
    family.add_nodes(pseudos)
    family.set_cutoffs(
        {el: dict(CUTOFFS_RY) for el in elements}, stringency="efficiency", unit="Ry"
    )
    return family


def _resolved(symbol: str = "Fe", structure: str = "bcc", a: float = 2.87) -> ResolvedStructure:
    return ResolvedStructure(atoms=bulk(symbol, structure, a=a), source={"mp_id": "mp-1"})


def _stored_structure(symbol: str = "Fe", structure: str = "bcc", a: float = 2.87):
    return to_structure_data(_resolved(symbol, structure, a)).store()


def _inputs() -> DftScfInputs:
    return DftScfInputs(structure={"mp_id": "mp-13"})


def _target(resources: dict | None = None) -> TargetConfig:
    return TargetConfig(
        name="local",
        computer="localhost",
        codes={"pw": "pw@localhost"},
        resources=resources or {"default": {"num_machines": 1}},
    )


def _step(structure: ResolvedStructure | None = None, upstream: dict | None = None) -> StepContext:
    return StepContext(target=_target(), structure=structure, upstream=upstream or {})


def _build(structure, code, target: TargetConfig | None = None, inputs=None):
    ctx = BuildContext(target=target or _target(), structure=structure, codes={"pw": code})
    return DftScfTask().build_inputs(inputs or _inputs(), ctx)


@pytest.fixture
def clean_db(aiida_profile_clean):
    return aiida_profile_clean


@pytest.fixture
def fe_family(clean_db):
    return _family({"Fe": 8.0})


@pytest.fixture
def pw_code(clean_db, aiida_localhost):
    return orm.InstalledCode(
        label="dry-run-pw",
        computer=aiida_localhost,
        filepath_executable="/bin/true",
        default_calc_job_plugin="quantumespresso.pw",
    ).store()


def _protocol_inputs() -> dict:
    return WorkflowFactory("quantumespresso.pw.base").get_protocol_inputs(PROTOCOL)


def test_contract_and_entry_point(clean_db):
    assert DftScfTask.id == "dft.scf.v1"
    assert DftScfTask.version == 1
    assert DftScfTask.targets == ("local",)
    assert DftScfTask.code_roles == ("pw",)
    assert DftScfTask.input_model is DftScfInputs
    assert DftScfTask.structure_field == "structure"
    assert DftScfTask.supercell_field is None
    assert DftScfTask.quantities == ("natoms", "calcjobs")
    spec = DftScfTask.process_class().spec()
    assert DftScfTask.output_types == {
        name: port.valid_type.__name__ for name, port in spec.outputs.items()
    }

    registered = {ep.name: ep.value for ep in entry_points(group="aiida_tasks.tasks")}
    assert registered["dft.scf.v1"] == "aiida_tasks.tasks.dft_scf:DftScfTask"


def test_input_is_a_structure_and_parallel_settings_only():
    schema = DftScfInputs.model_json_schema()
    assert set(schema["properties"]) == {"structure", "mpi_procs", "omp_threads"}
    assert schema["additionalProperties"] is False
    with pytest.raises(ValidationError):
        DftScfInputs(structure={"mp_id": "mp-13"}, degauss=0.02)


def test_validate_reports_a_missing_family(clean_db):
    issues = DftScfTask().validate_inputs(_inputs(), _step(_resolved()))
    assert [i.code for i in issues] == ["pseudo_family_missing"]
    assert "aiida-pseudo install sssp" in issues[0].hint


def test_validate_reports_an_element_without_a_pseudo(fe_family):
    issues = DftScfTask().validate_inputs(_inputs(), _step(_resolved("Cu", "fcc", 3.61)))
    assert [i.code for i in issues] == ["pseudo_missing"]
    assert issues[0].severity == "error"


def test_validate_accepts_a_covered_structure(fe_family):
    assert DftScfTask().validate_inputs(_inputs(), _step(_resolved())) == []


def test_validate_flags_an_unresolved_structure(fe_family):
    issues = DftScfTask().validate_inputs(_inputs(), _step(None))
    assert [i.code for i in issues] == ["structure_unresolved"]


def test_validate_needs_an_upstream_structure_for_a_step_ref():
    inputs = DftScfInputs(structure={"step": 0, "output": "output_structure"})
    issues = DftScfTask().validate_inputs(inputs, _step(upstream={0: Prediction()}))
    assert [i.code for i in issues] == ["upstream_structure_missing"]


def test_validate_accepts_a_step_ref_to_a_predicted_structure():
    inputs = DftScfInputs(structure={"step": 0, "output": "output_structure"})
    upstream = {0: Prediction(structure=PredictedStructure(natoms=2))}
    assert DftScfTask().validate_inputs(inputs, _step(upstream=upstream)) == []


def test_validate_checks_pseudo_coverage_of_a_step_ref_structure(fe_family):
    inputs = DftScfInputs(structure={"step": 0, "output": "output_structure"})
    covered = {0: Prediction(structure=PredictedStructure(natoms=1, symbols=["Fe"]))}
    missing = {0: Prediction(structure=PredictedStructure(natoms=1, symbols=["Cu"]))}

    assert DftScfTask().validate_inputs(inputs, _step(upstream=covered)) == []
    issues = DftScfTask().validate_inputs(inputs, _step(upstream=missing))
    assert [i.code for i in issues] == ["pseudo_missing"]


def test_preflight_reports_a_missing_family(clean_db):
    assert [i.code for i in DftScfTask().preflight(_target())] == ["pseudo_family_missing"]


def test_preflight_passes_with_the_family_installed(fe_family):
    assert DftScfTask().preflight(_target()) == []


def test_predict_counts_the_atoms():
    prediction = DftScfTask().predict(_inputs(), _step(_resolved()))
    assert prediction.quantities == {"natoms": 1.0, "calcjobs": 1.0}


def test_predict_takes_the_atoms_of_an_upstream_structure():
    inputs = DftScfInputs(structure={"step": 0, "output": "output_structure"})
    upstream = {0: Prediction(structure=PredictedStructure(natoms=4, cell=None))}
    prediction = DftScfTask().predict(inputs, _step(upstream=upstream))
    assert prediction.quantities == {"natoms": 4.0, "calcjobs": 1.0}


def test_build_uses_the_family_pseudos_and_cutoffs(fe_family, pw_code):
    builder = _build(_stored_structure(), pw_code)

    assert builder.pw["pseudos"]["Fe"].uuid == fe_family.get_pseudo("Fe").uuid
    parameters = builder.pw["parameters"].get_dict()
    assert parameters["SYSTEM"]["ecutwfc"] == pytest.approx(CUTOFFS_RY["cutoff_wfc"])
    assert parameters["SYSTEM"]["ecutrho"] == pytest.approx(CUTOFFS_RY["cutoff_rho"])


def test_build_leaves_the_parallel_layout_to_the_target(fe_family, pw_code):
    target = _target({"default": {"num_machines": 1, "num_mpiprocs_per_machine": 4}})
    builder = _build(_stored_structure(), pw_code, target)

    assert builder.pw.metadata.options.resources == {
        "num_machines": 1,
        "num_mpiprocs_per_machine": 4,
    }
    assert "prepend_text" not in builder.pw.metadata.options


def test_build_sets_mpi_ranks_and_threads_per_job(fe_family, pw_code):
    target = _target({"default": {"num_machines": 2, "num_mpiprocs_per_machine": 4}})
    inputs = DftScfInputs(structure={"mp_id": "mp-13"}, mpi_procs=8, omp_threads=2)
    builder = _build(_stored_structure(), pw_code, target, inputs)

    assert builder.pw.metadata.options.resources == {
        "num_machines": 2,
        "num_mpiprocs_per_machine": 8,
    }
    assert builder.pw.metadata.options.prepend_text == "export OMP_NUM_THREADS=2"


def test_build_appends_the_thread_export_to_the_operator_prepend_text(fe_family, pw_code):
    target = TargetConfig(
        name="local",
        computer="localhost",
        codes={"pw": "pw@localhost"},
        resources={"pw": {"num_machines": 1, "prepend_text": "module load qe"}},
    )
    inputs = DftScfInputs(structure={"mp_id": "mp-13"}, omp_threads=4)
    options = _build(_stored_structure(), pw_code, target, inputs).pw.metadata.options

    assert options.prepend_text == "module load qe\nexport OMP_NUM_THREADS=4"


def test_build_takes_scheduler_options_from_the_target(fe_family, pw_code):
    target = _target(
        {
            "default": {
                "num_machines": 2,
                "num_mpiprocs_per_machine": 4,
                "queue_name": "debug",
                "max_wallclock_seconds": 3600,
            }
        }
    )
    options = _build(_stored_structure(), pw_code, target).pw.metadata.options

    assert options.resources == {"num_machines": 2, "num_mpiprocs_per_machine": 4}
    assert options.queue_name == "debug"
    assert options.max_wallclock_seconds == 3600


def test_build_takes_the_resources_of_the_pw_role_over_the_default(fe_family, pw_code):
    target = _target(
        {
            "default": {"num_machines": 1, "queue_name": "short"},
            "pw": {"num_machines": 4, "num_mpiprocs_per_machine": 16},
        }
    )
    options = _build(_stored_structure(), pw_code, target).pw.metadata.options

    assert options.resources == {"num_machines": 4, "num_mpiprocs_per_machine": 16}
    assert "queue_name" not in options


def test_parallel_settings_must_be_positive():
    with pytest.raises(ValueError):
        DftScfInputs(structure={"mp_id": "mp-13"}, mpi_procs=0)


def test_build_keeps_the_plugin_kpoints_distance(fe_family, pw_code):
    builder = _build(_stored_structure(), pw_code)

    assert builder.kpoints_distance.value == pytest.approx(_protocol_inputs()["kpoints_distance"])


def test_pins_are_json_clean_and_name_the_protocol_and_family():
    assert json.loads(json.dumps(DftScfTask.pins)) == DftScfTask.pins
    assert DftScfTask.pins["protocol"] == PROTOCOL
    assert DftScfTask.pins["pseudo_family"] == PSEUDO_FAMILY
    assert DftScfTask.pins["pinned_inputs"] == {
        path: list(keys) for path, keys in DftScfTask.pinned.items()
    }


def test_build_pins_the_inherited_values_in_the_input(fe_family, pw_code):
    builder = _build(_stored_structure(), pw_code)

    parameters = builder.pw["parameters"].get_dict()
    system, electrons, control = (
        parameters["SYSTEM"],
        parameters["ELECTRONS"],
        parameters["CONTROL"],
    )
    assert system["smearing"] == "cold"
    assert system["occupations"] == "smearing"
    assert system["nosym"] is False
    assert electrons["mixing_beta"] == pytest.approx(0.4)
    assert electrons["electron_maxstep"] == 80
    assert electrons["conv_thr"] == pytest.approx(2e-10)  # 1 atom x 0.2e-9 per atom
    assert control["etot_conv_thr"] == pytest.approx(1e-5)  # 1 atom x 1e-5 per atom
    assert control["forc_conv_thr"] == pytest.approx(1e-4)


def test_pinned_values_missing_from_the_input_are_refused():
    builder = {
        "pw": {
            "parameters": {"CONTROL": {"etot_conv_thr": 1e-5, "forc_conv_thr": 1e-4}, "SYSTEM": {}}
        }
    }
    with pytest.raises(TaskError) as excinfo:
        check_pinned("dft.scf.v1", builder, DftScfTask.pinned)
    assert [i.code for i in excinfo.value.issues] == ["pinned_input_missing"]
    assert "SYSTEM.smearing" in excinfo.value.issues[0].message


def test_the_real_plugin_warning_for_an_unknown_override_is_an_error(fe_family, pw_code):
    structure = _stored_structure()
    overrides = _overrides(*qe_common.pseudo_inputs(structure))
    overrides["pw"]["parameterz"] = {}
    ctx = BuildContext(target=_target(), structure=structure, codes={"pw": pw_code})

    with pytest.raises(TaskError) as excinfo:
        DftScfTask().protocol_builder(
            DftScfTask.process_class(),
            ctx,
            code_args={"pw": "code"},
            protocol=PROTOCOL,
            overrides=overrides,
        )
    (issue,) = excinfo.value.issues
    assert issue.code == "unknown_override"
    assert "pw.parameterz" in issue.message


def test_builder_satisfies_the_workchain_spec(fe_family, pw_code):
    builder = _build(_stored_structure(), pw_code)
    spec_inputs = DftScfTask.process_class().spec().inputs
    assert spec_inputs.validate(builder._inputs(prune=True)) is None


def submit_with_extras(builder, extras, runner):
    """Set extras before the broker sees the process, as the kernel's submit does."""
    process = instantiate_process(runner, builder)
    process.node.base.extras.set_many(extras)
    runner.persister.save_checkpoint(process)
    process.close()
    runner.controller.continue_process(process.pid, nowait=False, no_reply=True)
    return process.node


class _Persister:
    def __init__(self):
        self.extras_at_save = None

    def save_checkpoint(self, process):
        self.extras_at_save = dict(process.node.base.extras.all)


class _Controller:
    def __init__(self, persister):
        self._persister = persister
        self.continued = []

    def continue_process(self, pid, nowait=False, no_reply=False):
        self.continued.append(pid)


class _RunnerWithBroker:
    """The profile's runner with a recording persister and controller; no broker is running."""

    def __init__(self, real):
        self._real = real
        self.persister = _Persister()
        self.controller = _Controller(self.persister)

    def __getattr__(self, name):
        return getattr(self._real, name)


def test_submit_creates_a_pw_base_workchain(fe_family, pw_code):
    builder = _build(_stored_structure(), pw_code)
    extras = {
        "plan_id": "plan_000000000001",
        "step": 0,
        "correlation_id": "corr-dft",
        "task_id": "dft.scf.v1",
    }
    runner = _RunnerWithBroker(manager.get_manager().get_runner())

    node = submit_with_extras(builder, extras, runner=runner)

    assert node.process_label == "PwBaseWorkChain"
    assert "pw__parameters" in {link.link_label for link in node.base.links.get_incoming().all()}
    assert node.base.extras.get("plan_id") == "plan_000000000001"
    assert len(runner.controller.continued) == 1


def test_build_needs_the_stored_structure(fe_family, pw_code):
    with pytest.raises(ValueError, match="stored structure"):
        _build(None, pw_code)


def test_build_refuses_a_missing_family(clean_db, pw_code):
    with pytest.raises(TaskError) as excinfo:
        _build(_stored_structure(), pw_code)
    assert [i.code for i in excinfo.value.issues] == ["pseudo_family_missing"]


def test_protocol_version_is_the_pinned_plugin_release():
    assert metadata.version("aiida-quantumespresso") == "5.1.0"


def _pw_node(
    *,
    state: ProcessState = ProcessState.FINISHED,
    exit_status: int | None = 0,
    with_output: bool = True,
):
    """A hand-built PwBaseWorkChain node: stored parameters, an output Dict and the extras that
    submit writes, as the daemon would leave them."""
    parameters = orm.Dict(
        {
            "CONTROL": {"calculation": "scf", "etot_conv_thr": 1e-5, "forc_conv_thr": 1e-4},
            "SYSTEM": {"degauss": 0.02, "nspin": 1, "smearing": "cold", "occupations": "smearing"},
            "ELECTRONS": {"conv_thr": 2e-10, "mixing_beta": 0.4, "electron_maxstep": 80},
        }
    ).store()
    node = orm.WorkChainNode()
    node.base.links.add_incoming(parameters, LinkType.INPUT_WORK, "pw__parameters")
    node.store()
    node.set_process_state(state)
    if exit_status is not None:
        node.set_exit_status(exit_status)
    if with_output:
        output = orm.Dict(
            {
                "energy": -65.1,
                "energy_units": "eV",
                "fermi_energy": 5.2,
                "fermi_energy_units": "eV",
            }
        ).store()
        output.base.links.add_incoming(node, LinkType.RETURN, "output_parameters")
    return node


def test_classify_maps_the_exit_status_to_an_outcome(clean_db):
    assert DftScfTask().classify(_pw_node()) == "finished"
    assert DftScfTask().classify(_pw_node(exit_status=201, with_output=False)) == "failed"


def test_finished_run_envelope_carries_energy(clean_db):
    node = _pw_node()
    envelope = DftScfTask().summarise(node)

    assert envelope.task_id == "dft.scf.v1"
    assert envelope.status == "finished"
    assert envelope.exit == {"code": 0, "message": None}
    assert envelope.headline["total_energy"] == {
        "value": -65.1,
        "unit": "eV",
        "cite": f"dft.scf.v1 pk={node.pk}",
    }
    assert envelope.headline["fermi_energy"]["unit"] == "eV"
    assert envelope.flags == {"completed": True}
    assert "output_parameters" in envelope.outputs
    assert envelope.extra["pseudo_family"] == PSEUDO_FAMILY
    assert envelope.extra["protocol"] == PROTOCOL
    assert envelope.extra["parameters"]["SYSTEM"]["smearing"] == "cold"


def test_failed_run_reports_the_plugin_exit_message(clean_db):
    node = _pw_node(state=ProcessState.FINISHED, exit_status=201, with_output=False)
    envelope = DftScfTask().summarise(node)

    assert envelope.status == "failed"
    assert envelope.exit["code"] == 201
    assert "pseudo" in envelope.exit["message"]
    assert envelope.headline == {}
    assert envelope.flags == {"completed": False}


def test_unfinished_run_has_unknowable_completion(clean_db):
    node = _pw_node(state=ProcessState.RUNNING, exit_status=None, with_output=False)
    envelope = DftScfTask().summarise(node)

    assert envelope.status == "running"
    assert envelope.flags == {"completed": None}


def test_compute_preset_declares_the_quantum_espresso_code():
    codes = yaml.safe_load(PRESET_PATH.read_text())["codes"]
    pw = codes["pw@localhost"]
    assert pw["computer"] == "localhost"
    assert pw["kind"] == "containerized"
    assert pw["image_name"] == "aiida-tasks-qe:7.4.1"
    assert pw["engine_command"] == "/usr/local/bin/qe-docker {image_name}"
    assert pw["filepath_executable"] == "pw.x"
    assert pw["default_calc_job_plugin"] == "quantumespresso.pw"


def test_qe_image_tag_in_the_preset_is_the_one_the_compose_file_builds():
    compose = yaml.safe_load((PRESET_PATH.parents[3] / "deploy" / "docker-compose.yml").read_text())
    qe_image = compose["services"]["qe-image"]
    pw = yaml.safe_load(PRESET_PATH.read_text())["codes"]["pw@localhost"]
    assert qe_image["image"] == pw["image_name"]
    assert qe_image["profiles"] == ["build"]
    assert qe_image["image"].endswith(f":{qe_image['build']['args']['QE_VERSION']}")
