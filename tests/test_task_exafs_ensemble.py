"""Tests for the `exafs.ensemble.v1` task: frame selection, job counts, validation, build and
envelope. The fake-FEFF runs of aiida-feff are not repeated here; `build_inputs` is a dry run."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import ProcessState
from aiida.plugins import WorkflowFactory
from pydantic import ValidationError
from task_fixtures import bcc_trajectory

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import STEP_STATES, NodeRef, StepRef, TaskError
from aiida_tasks.task import BuildContext, Prediction, StepContext
from aiida_tasks.tasks import exafs_ensemble
from aiida_tasks.tasks.exafs_ensemble import (
    ExafsEnsembleInputs,
    ExafsEnsembleTask,
    check_trajectory_cells,
    select_frames,
)

UPSTREAM_OUTPUT = "traj_output"
TARGET = TargetConfig(
    name="local",
    computer="localhost",
    codes={"feff": "feff@localhost", "python": "python@localhost"},
    resources={"default": {"num_machines": 1, "num_mpiprocs_per_machine": 1}},
)


def _inputs(**overrides) -> ExafsEnsembleInputs:
    data = {
        "trajectory": {"step": 0, "output": UPSTREAM_OUTPUT},
        "absorber": "Fe",
        "edge": "K",
    }
    data.update(overrides)
    return ExafsEnsembleInputs(**data)


def _upstream(n_frames: int, symbols: list[str], **extra) -> dict[int, Prediction]:
    shapes = {UPSTREAM_OUTPUT: {"n_frames": n_frames, "symbols": symbols, **extra}}
    return {0: Prediction(shapes=shapes)}


def _ctx(upstream: dict[int, Prediction] | None = None) -> StepContext:
    return StepContext(target=TARGET, upstream=upstream or {})


@pytest.fixture()
def feff_code(aiida_localhost):
    return orm.InstalledCode(
        label="dry-run-feff", computer=aiida_localhost, filepath_executable="/bin/true"
    ).store()


@pytest.fixture()
def python_code(aiida_localhost):
    return orm.InstalledCode(
        label="dry-run-python", computer=aiida_localhost, filepath_executable="/bin/true"
    ).store()


class TestSelectFrames:
    @pytest.mark.parametrize(
        ("args", "expected"),
        [
            ((10, 0, 1, None), list(range(10))),
            ((10, 3, 1, None), list(range(3, 10))),
            ((10, 0, 4, None), [0, 4, 8]),
            ((10, 2, 3, None), [2, 5, 8]),
            ((10, 10, 1, None), []),
            ((10, 0, 1, [7, 2, 2]), [2, 7]),
            ((10, 5, 4, [1]), [1]),
            ((0, 0, 1, None), []),
        ],
    )
    def test_skip_interval_and_step_ids(self, args, expected):
        assert select_frames(*args) == expected

    def test_step_ids_win_over_skip_and_interval(self):
        assert select_frames(100, skip_frames=50, sample_interval=7, step_ids=[3, 4]) == [3, 4]

    @pytest.mark.parametrize(
        "args",
        [(10, 0, 1, [10]), (10, 0, 1, [-1]), (10, -1, 1, None), (10, 0, 0, None)],
    )
    def test_rejects_out_of_range_arguments(self, args):
        with pytest.raises(ValueError):
            select_frames(*args)


class TestPredictJobCounts:
    @pytest.mark.parametrize(
        ("overrides", "n_jobs", "n_sites"),
        [
            ({}, 200 * 40, 40),  # the handoff example: 200 frames x 40 Fe sites
            ({"sample_interval": 5}, 40 * 40, 40),
            ({"absorber": "Fe:0,1"}, 200 * 2, 2),
            ({"absorber": 7}, 200, 1),
            ({"absorber": [0, 1, 2]}, 200 * 3, 3),
            ({"skip_frames": 50}, 150 * 40, 40),
            ({"step_ids": [0, 1, 2, 3, 4]}, 5 * 40, 40),
        ],
    )
    def test_jobs_are_frames_times_absorber_sites(self, overrides, n_jobs, n_sites):
        task = ExafsEnsembleTask()
        prediction = task.predict(_inputs(**overrides), _ctx(_upstream(200, ["Fe"] * 40)))
        assert prediction.quantities["feff_jobs"] == n_jobs
        # Default protocol (moderate) precomputes potentials (1 job per site) + 1 batch job.
        assert prediction.quantities["calcjobs"] == n_sites + 1
        assert prediction.quantities["stored_bytes"] > 0

    @pytest.mark.parametrize(
        ("protocol", "expected_calcjobs"),
        [
            ("fast", 4),  # 3 potentials + 1 batch
            ("moderate", 4),  # 3 potentials + 1 batch
            ("precise", 1),  # 1 batch only, no precompute
        ],
    )
    def test_calcjobs_reflects_batching_and_precompute_per_protocol(
        self, protocol, expected_calcjobs
    ):
        symbols = ["Fe", "O", "Fe", "O", "Fe"]
        prediction = ExafsEnsembleTask().predict(
            _inputs(absorber="Fe", protocol=protocol), _ctx(_upstream(10, symbols))
        )
        assert prediction.quantities["feff_jobs"] == 10 * 3
        assert prediction.quantities["calcjobs"] == expected_calcjobs

    def test_absorber_sites_are_counted_from_upstream_symbols(self):
        symbols = ["Fe", "O", "Fe", "O", "Fe"]
        prediction = ExafsEnsembleTask().predict(
            _inputs(absorber="Fe"), _ctx(_upstream(10, symbols))
        )
        assert prediction.quantities["feff_jobs"] == 10 * 3
        assert prediction.shapes["averaged_xas"]["n_sites"] == 3

    def test_missing_upstream_predicts_nothing(self):
        prediction = ExafsEnsembleTask().predict(_inputs(), _ctx())
        assert "feff_jobs" not in prediction.quantities

    @pytest.mark.usefixtures("aiida_profile_clean")
    def test_stored_trajectory_is_counted_by_node_ref(self):
        traj = bcc_trajectory(reps=2, n_frames=3)
        inputs = _inputs(trajectory={"uuid": traj.uuid}, absorber="Fe")
        prediction = ExafsEnsembleTask().predict(inputs, _ctx())
        assert prediction.quantities["feff_jobs"] == 3 * 16


class TestValidateStepRef:
    def test_clean_inputs_have_no_issues(self):
        issues = ExafsEnsembleTask().validate_inputs(_inputs(), _ctx(_upstream(10, ["Fe"] * 4)))
        assert issues == []

    def test_missing_upstream_is_an_error(self):
        issues = ExafsEnsembleTask().validate_inputs(_inputs(), _ctx())
        assert [i.code for i in issues] == ["upstream_missing"]

    def test_non_periodic_upstream_is_refused_at_propose_time(self):
        issues = ExafsEnsembleTask().validate_inputs(
            _inputs(), _ctx(_upstream(10, ["Fe"] * 4, periodic=False))
        )
        assert [i.code for i in issues] == ["zero_cells"]
        assert issues[0].field == "trajectory"
        assert issues[0].hint == "Give the MD step a periodic structure with a non-zero cell."

    def test_periodic_upstream_is_accepted(self):
        issues = ExafsEnsembleTask().validate_inputs(
            _inputs(), _ctx(_upstream(10, ["Fe"] * 4, periodic=True))
        )
        assert issues == []

    def test_unknown_periodicity_is_not_an_issue(self):
        issues = ExafsEnsembleTask().validate_inputs(_inputs(), _ctx(_upstream(10, ["Fe"] * 4)))
        assert issues == []

    def test_unknown_output_is_an_error(self):
        inputs = _inputs(trajectory={"step": 0, "output": "nope"})
        issues = ExafsEnsembleTask().validate_inputs(inputs, _ctx(_upstream(10, ["Fe"])))
        assert [i.code for i in issues] == ["upstream_output_unknown"]

    @pytest.mark.parametrize(
        ("overrides", "symbols"),
        [
            ({"absorber": "Cu"}, ["Fe", "Fe"]),
            ({"absorber": "Fe:5"}, ["Fe", "Fe"]),
            ({"absorber": "Xx"}, ["Fe", "Fe"]),
            ({"absorber": 4}, ["Fe", "Fe"]),
            ({"absorber": [0, 1]}, ["Fe", "O"]),
            ({"absorber": -1}, ["Fe", "Fe"]),
            ({"absorber": [0, -1]}, ["Fe", "Fe"]),
            ({"absorber": "Fe:-1"}, ["Fe", "Fe"]),
            ({"absorber": "Fe:"}, ["Fe", "Fe"]),
            ({"absorber": []}, ["Fe", "Fe"]),
        ],
    )
    def test_bad_absorber_is_an_error(self, overrides, symbols):
        issues = ExafsEnsembleTask().validate_inputs(
            _inputs(**overrides), _ctx(_upstream(10, symbols))
        )
        assert [i.code for i in issues] == ["absorber_unresolved"]
        assert issues[0].field == "absorber"

    def test_step_ids_out_of_range_is_an_error(self):
        issues = ExafsEnsembleTask().validate_inputs(
            _inputs(step_ids=[0, 10]), _ctx(_upstream(10, ["Fe"]))
        )
        assert [i.code for i in issues] == ["step_ids_out_of_range"]

    def test_skip_past_the_end_is_an_error(self):
        issues = ExafsEnsembleTask().validate_inputs(
            _inputs(skip_frames=10), _ctx(_upstream(10, ["Fe"]))
        )
        assert [i.code for i in issues] == ["skip_frames_out_of_range"]

    def test_empty_step_ids_is_an_error(self):
        issues = ExafsEnsembleTask().validate_inputs(
            _inputs(step_ids=[]), _ctx(_upstream(10, ["Fe"]))
        )
        assert [i.code for i in issues] == ["empty_step_ids"]

    def test_duplicate_step_ids_is_only_a_warning(self):
        issues = ExafsEnsembleTask().validate_inputs(
            _inputs(step_ids=[1, 1, 2]), _ctx(_upstream(10, ["Fe"]))
        )
        assert [(i.code, i.severity) for i in issues] == [("duplicate_step_ids", "warning")]

    def test_ignored_selection_fields_are_warned_about(self):
        issues = ExafsEnsembleTask().validate_inputs(
            _inputs(step_ids=[1], skip_frames=2), _ctx(_upstream(10, ["Fe"]))
        )
        assert [(i.code, i.severity) for i in issues] == [("selection_ignored", "warning")]


class TestInputModel:
    def test_extra_fields_are_rejected(self):
        with pytest.raises(ValidationError):
            _inputs(bogus=1)

    def test_absorber_and_edge_have_no_default(self):
        with pytest.raises(ValidationError):
            ExafsEnsembleInputs(trajectory={"step": 0, "output": "x"}, edge="K")
        with pytest.raises(ValidationError):
            ExafsEnsembleInputs(trajectory={"step": 0, "output": "x"}, absorber="Fe")

    @pytest.mark.parametrize("edge", ["Fe", "k", "N1"])
    def test_edge_is_a_known_label(self, edge):
        with pytest.raises(ValidationError):
            _inputs(edge=edge)

    def test_protocol_defaults_to_moderate(self):
        assert _inputs().protocol == "moderate"

    def test_sample_interval_and_skip_must_be_in_range(self):
        with pytest.raises(ValidationError):
            _inputs(sample_interval=0)
        with pytest.raises(ValidationError):
            _inputs(skip_frames=-1)

    def test_references_are_parsed_by_shape(self):
        assert isinstance(_inputs().trajectory, StepRef)
        assert isinstance(_inputs(trajectory={"uuid": "abc"}).trajectory, NodeRef)


@pytest.mark.usefixtures("aiida_profile_clean")
class TestNodeRefValidation:
    def test_zero_cells_are_rejected(self):
        traj = bcc_trajectory(reps=3, cells=np.zeros((3, 3, 3)))
        issues = ExafsEnsembleTask().validate_inputs(
            _inputs(trajectory={"uuid": traj.uuid}, protocol="fast"), _ctx()
        )
        assert "zero_cells" in [i.code for i in issues]

    def test_a_good_trajectory_runs_the_plugin_check_without_errors(self):
        traj = bcc_trajectory(reps=3, n_frames=3)
        issues = ExafsEnsembleTask().validate_inputs(
            _inputs(trajectory={"uuid": traj.uuid}, protocol="fast"), _ctx()
        )
        assert [i for i in issues if i.severity == "error"] == []

    def test_unknown_uuid_is_an_error(self):
        issues = ExafsEnsembleTask().validate_inputs(
            _inputs(trajectory={"uuid": "00000000-0000-0000-0000-000000000000"}), _ctx()
        )
        assert [i.code for i in issues] == ["unknown_trajectory"]


@pytest.mark.usefixtures("aiida_profile_clean")
class TestCheckTrajectoryCells:
    def test_all_zero_cells_are_rejected(self):
        traj = bcc_trajectory(reps=2, cells=np.zeros((3, 3, 3)))
        issues = check_trajectory_cells(traj)
        assert [i.code for i in issues] == ["zero_cells"]

    def test_real_cells_pass(self):
        assert check_trajectory_cells(bcc_trajectory(reps=2)) == []

    def test_missing_cells_are_left_to_the_plugin(self):
        traj = bcc_trajectory(reps=2, store=False)
        traj.delete_array("cells")
        traj.store()
        assert check_trajectory_cells(traj) == []


@pytest.mark.usefixtures("aiida_profile_clean")
class TestBuildInputs:
    def test_dry_run_builder_selects_frames_by_step_id_and_pins_batch_defaults(
        self, feff_code, python_code
    ):
        traj = bcc_trajectory(reps=3, n_frames=6)
        inputs = _inputs(
            trajectory={"uuid": traj.uuid},
            absorber=2,
            edge="K",
            protocol="fast",
            skip_frames=1,
            sample_interval=2,
        )
        ctx = BuildContext(
            target=TARGET,
            codes={"feff": feff_code, "python": python_code},
            refs={"trajectory": traj},
        )
        builder = ExafsEnsembleTask().build_inputs(inputs, ctx)

        assert builder.step_ids.get_list() == [10, 30, 50]
        assert builder.batch_size.value == 3
        assert builder.clean_scratch.value is True
        assert builder.stream_chunk_size.value == 60
        assert builder.precompute_potentials.value is True
        assert "n_workers" not in builder._inputs(prune=True)
        assert builder.python_code.uuid == python_code.uuid
        assert ctx.provenance == {
            "protocol": "fast",
            "overrides": {
                "step_ids": [10, 30, 50],
                "batch_size": 3,
                "clean_scratch": True,
                "stream_chunk_size": 60,
                "precompute_potentials": True,
            },
            "clean_workdir": "unsupported",
        }
        assert builder.parameters.get_dict()["absorbing_atom"] == 2
        assert builder.parameters.get_dict()["edge"] == "K"
        assert builder.code.uuid == feff_code.uuid
        assert builder.options.get_dict() == {
            "resources": {
                "num_machines": 1,
                "num_mpiprocs_per_machine": 1,
            },
            "prepend_text": "export OMP_NUM_THREADS=1",
        }

    def test_scheduler_options_come_from_the_target_with_omp_threads_one(
        self, feff_code, python_code
    ):
        from aiida_feff.calculations.feff_batch import workers_from_resources

        traj = bcc_trajectory(reps=3, n_frames=3)
        target = TARGET.model_copy(
            update={
                "resources": {
                    "feff": {
                        "num_machines": 1,
                        "num_mpiprocs_per_machine": 60,
                        "queue_name": "short",
                        "prepend_text": "module load feff",
                    }
                }
            }
        )
        ctx = BuildContext(
            target=target,
            codes={"feff": feff_code, "python": python_code},
            refs={"trajectory": traj},
        )
        builder = ExafsEnsembleTask().build_inputs(
            _inputs(trajectory={"uuid": traj.uuid}, protocol="fast"), ctx
        )
        opts = builder.options.get_dict()
        assert opts == {
            "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 60},
            "queue_name": "short",
            "prepend_text": "module load feff\nexport OMP_NUM_THREADS=1",
        }
        assert workers_from_resources(opts["resources"]) == 60
        assert "n_workers" not in builder._inputs(prune=True)

    def test_no_target_resources_leave_the_key_absent_for_aiida_feff(
        self, feff_code, python_code
    ):
        traj = bcc_trajectory(reps=3, n_frames=3)
        target = TARGET.model_copy(update={"resources": {}})
        ctx = BuildContext(
            target=target,
            codes={"feff": feff_code, "python": python_code},
            refs={"trajectory": traj},
        )
        builder = ExafsEnsembleTask().build_inputs(
            _inputs(trajectory={"uuid": traj.uuid}, protocol="fast"), ctx
        )
        assert builder.options.get_dict() == {"prepend_text": "export OMP_NUM_THREADS=1"}

    def test_absorber_species_sets_batch_size_to_frames_times_sites(self, feff_code, python_code):
        traj = bcc_trajectory(reps=3, n_frames=4)
        ctx = BuildContext(
            target=TARGET,
            codes={"feff": feff_code, "python": python_code},
            refs={"trajectory": traj},
        )
        builder = ExafsEnsembleTask().build_inputs(
            _inputs(trajectory={"uuid": traj.uuid}, absorber="Fe:0,1", protocol="fast"), ctx
        )
        assert builder.parameters.get_dict()["absorbing_atoms"] == "Fe:0,1"
        assert builder.batch_size.value == 4 * 2
        assert builder.python_code.uuid == python_code.uuid
        assert "python_code" not in ctx.provenance["overrides"]
        json.dumps(ctx.provenance)

    @pytest.mark.parametrize(
        ("protocol", "expected_precompute"),
        [("fast", True), ("moderate", True), ("precise", False)],
    )
    def test_precompute_potentials_is_pinned_for_fast_and_moderate_only(
        self, feff_code, python_code, protocol, expected_precompute
    ):
        traj = bcc_trajectory(reps=3, n_frames=2)
        ctx = BuildContext(
            target=TARGET,
            codes={"feff": feff_code, "python": python_code},
            refs={"trajectory": traj},
        )
        builder = ExafsEnsembleTask().build_inputs(
            _inputs(trajectory={"uuid": traj.uuid}, absorber="Fe:0", protocol=protocol), ctx
        )
        assert builder.precompute_potentials.value is expected_precompute
        assert ("precompute_potentials" in ctx.provenance["overrides"]) is expected_precompute
        spec_inputs = ExafsEnsembleTask.process_class().spec().inputs
        assert spec_inputs.validate(builder._inputs(prune=True)) is None

    def test_zero_cells_are_refused_at_build(self, feff_code, python_code):
        traj = bcc_trajectory(reps=3, cells=np.zeros((3, 3, 3)))
        ctx = BuildContext(
            target=TARGET,
            codes={"feff": feff_code, "python": python_code},
            refs={"trajectory": traj},
        )
        with pytest.raises(TaskError) as excinfo:
            ExafsEnsembleTask().build_inputs(
                _inputs(trajectory={"uuid": traj.uuid}, protocol="fast"), ctx
            )
        assert [i.code for i in excinfo.value.issues] == ["zero_cells"]

    def test_out_of_range_step_ids_are_refused_at_build(self, feff_code, python_code):
        traj = bcc_trajectory(reps=3, n_frames=3)
        ctx = BuildContext(
            target=TARGET,
            codes={"feff": feff_code, "python": python_code},
            refs={"trajectory": traj},
        )
        with pytest.raises(TaskError) as excinfo:
            ExafsEnsembleTask().build_inputs(
                _inputs(trajectory={"uuid": traj.uuid}, protocol="fast", step_ids=[5]), ctx
            )
        assert [i.code for i in excinfo.value.issues] == ["step_ids_out_of_range"]


class TestRegistration:
    def test_id_and_version_come_from_aiida_feff(self):
        assert ExafsEnsembleTask.id == "exafs.ensemble.v1"
        assert ExafsEnsembleTask.version == 1

    def test_process_class_is_the_feff_workchain(self):
        assert ExafsEnsembleTask.process_class() is WorkflowFactory("feff.ensemble")

    def test_units_and_output_types_are_declared(self):
        assert ExafsEnsembleTask.units["chir_first_peak_r_uncorrected"] == "Å"
        assert ExafsEnsembleTask.output_types == {
            "averaged_xas": "XasData",
            "averaged_xas__all": "XasData",
            "chir": "ArrayData",
            "archive": "ExafsArchiveData",
            "n_failed": "Int",
            "path_contributions": "PathContributionsData",
        }
        assert ExafsEnsembleTask.ref_fields == {"trajectory": "TrajectoryData"}

    def test_pins_are_json_serialisable_and_match_the_protocol_default(self):
        json.dumps(ExafsEnsembleTask.pins)
        default = ExafsEnsembleInputs.model_fields["protocol"].default
        assert ExafsEnsembleTask.pins == {
            "default_protocol": default,
            "batch_mode": "single_batch",
            "clean_scratch": True,
            "stream_chunk_size": 60,
            "omp_threads": 1,
            "precompute_potentials_protocols": ["fast", "moderate"],
        }
        assert ExafsEnsembleTask.code_roles == ("feff", "python")
        assert ExafsEnsembleTask.optional_code_roles == ()

    def test_declared_quantities_are_the_ones_predicted(self):
        prediction = ExafsEnsembleTask().predict(_inputs(), _ctx(_upstream(10, ["Fe"])))
        assert set(prediction.quantities) == set(ExafsEnsembleTask.quantities)


def _workchain(state=None, exit_status=None, paused=False):
    """A stored EnsembleExafsWorkChain node built by hand, with no run behind it."""
    node = orm.WorkChainNode()
    node.base.attributes.set("process_label", "EnsembleExafsWorkChain")
    if state is not None:
        node.set_process_state(state)
    if exit_status is not None:
        node.set_exit_status(exit_status)
    if paused:
        node.pause()
    return node.store()


@pytest.mark.usefixtures("aiida_profile_clean")
class TestClassify:
    @pytest.mark.parametrize(
        ("exit_status", "outcome"),
        [(0, "finished"), (301, "partial"), (300, "failed"), (1, "failed")],
    )
    def test_exit_code_maps_to_outcome(self, exit_status, outcome):
        node = _workchain(ProcessState.FINISHED, exit_status=exit_status)
        assert ExafsEnsembleTask().classify(node) == outcome

    def test_partial_success_is_partial_even_though_the_status_is_failed(self):
        node = _workchain(ProcessState.FINISHED, exit_status=301)
        assert ExafsEnsembleTask().summarise(node).status == "failed"
        assert ExafsEnsembleTask().classify(node) == "partial"


@pytest.mark.usefixtures("aiida_profile_clean")
class TestSummarise:
    def test_finished_node_has_no_headline_and_no_outputs(self):
        node = _workchain(ProcessState.FINISHED, exit_status=0)
        envelope = ExafsEnsembleTask().summarise(node)
        assert envelope.task_id == "exafs.ensemble.v1"
        assert (envelope.pk, envelope.uuid) == (node.pk, node.uuid)
        assert envelope.status == "finished"
        assert envelope.exit["code"] == 0
        assert envelope.headline == {}
        assert envelope.outputs == {}
        assert envelope.extra["partial"] is False
        assert envelope.flags["archive_present"] is False

    def test_archive_output_is_listed_in_outputs(self, tmp_path):
        from aiida_feff.data.archive import ExafsArchiveData
        from md_exafs import EnsembleWriter

        k = np.arange(0.05, 16.0, 0.05)
        path = tmp_path / "ensemble_results.h5"
        with EnsembleWriter(path, k_grid=k) as writer:
            writer.set_overall_average(k, np.sin(k))
        node = _workchain(ProcessState.FINISHED, exit_status=0)
        calc = orm.CalcFunctionNode().store()
        archive = ExafsArchiveData(file=str(path))
        archive.base.links.add_incoming(calc, link_type=LinkType.CREATE, link_label="result")
        archive.store()
        archive.base.links.add_incoming(node, link_type=LinkType.RETURN, link_label="archive")

        envelope = ExafsEnsembleTask().summarise(node)
        assert envelope.outputs["archive"] == archive.uuid

    def test_the_stored_chir_is_listed_with_its_fourier_parameters(self):
        node = _workchain(ProcessState.FINISHED, exit_status=0)
        calc = orm.CalcFunctionNode().store()
        chir = orm.ArrayData()
        chir.set_array("r", np.linspace(0, 8, 5))
        chir.base.attributes.set("fourier_params", {"kmin": 3.0, "kweight": 2})
        chir.base.links.add_incoming(calc, link_type=LinkType.CREATE, link_label="result")
        chir.store()
        chir.base.links.add_incoming(node, link_type=LinkType.RETURN, link_label="chir")

        envelope = ExafsEnsembleTask().summarise(node)

        assert envelope.outputs["chir"] == chir.uuid
        assert envelope.extra["chir_fourier_params"] == {"kmin": 3.0, "kweight": 2}

    def test_a_run_without_chir_lists_none(self):
        envelope = ExafsEnsembleTask().summarise(_workchain(ProcessState.FINISHED, exit_status=0))
        assert "chir" not in envelope.outputs
        assert "chir_fourier_params" not in envelope.extra

    def test_envelope_serialises_to_json(self):
        node = _workchain(ProcessState.FINISHED, exit_status=300)
        payload = json.loads(ExafsEnsembleTask().summarise(node).model_dump_json())
        assert payload["task_id"] == "exafs.ensemble.v1"

    def test_failed_node_is_failed_with_the_exit_hint(self):
        node = _workchain(ProcessState.FINISHED, exit_status=300)
        envelope = ExafsEnsembleTask().summarise(node)
        assert envelope.status == "failed"
        assert envelope.exit["code"] == 300
        assert envelope.exit["message"]
        assert envelope.extra["exit_hint"]["name"] == "ERROR_ALL_FAILED"

    def test_unfinished_node_has_no_exit_code(self):
        node = _workchain(ProcessState.RUNNING)
        envelope = ExafsEnsembleTask().summarise(node)
        assert envelope.status == "running"
        assert envelope.exit["code"] is None

    def test_paused_node_needs_attention(self):
        node = _workchain(ProcessState.WAITING, paused=True)
        assert ExafsEnsembleTask().summarise(node).status == "needs_attention"

    def test_partial_failure_is_failed_with_partial_true(self, monkeypatch):
        """Partial needs an archive, which a hand-built node lacks, so the plugin's summary is
        stubbed to say partial; this checks the mapping, not aiida-feff's own detection."""
        real = exafs_ensemble.feff_summary.summarise
        monkeypatch.setattr(
            exafs_ensemble.feff_summary,
            "summarise",
            lambda node: dataclasses.replace(real(node), partial=True),
        )
        node = _workchain(ProcessState.FINISHED, exit_status=301)
        envelope = ExafsEnsembleTask().summarise(node)
        assert envelope.status == "failed"
        assert envelope.extra["partial"] is True

    def test_headline_is_taken_from_plugin_results_with_units_and_cite(self, monkeypatch):
        real = exafs_ensemble.feff_summary.summarise

        def with_peak(node):
            summary = real(node)
            results = {
                **summary.results,
                "chir_first_peak_r_uncorrected": 2.1,
                "chir_first_peak_amplitude": 0.4,
            }
            units = {
                **summary.units,
                "chir_first_peak_r_uncorrected": "Å",
                "chir_first_peak_amplitude": "Å^-2",
            }
            return dataclasses.replace(summary, results=results, units=units)

        monkeypatch.setattr(exafs_ensemble.feff_summary, "summarise", with_peak)
        node = _workchain(ProcessState.FINISHED, exit_status=0)
        headline = ExafsEnsembleTask().summarise(node).headline
        cite = f"exafs.ensemble.v1 [[aiida:{node.uuid}]] (pk={node.pk})"
        assert headline == {
            "chir_first_peak_r_uncorrected": {"value": 2.1, "unit": "Å", "cite": cite},
            "chir_first_peak_amplitude": {"value": 0.4, "unit": "Å^-2", "cite": cite},
        }

    def test_amplitude_without_a_unit_is_not_quoted(self, monkeypatch):
        real = exafs_ensemble.feff_summary.summarise

        def no_unit(node):
            summary = real(node)
            results = {**summary.results, "chir_first_peak_amplitude": 0.4}
            units = {k: v for k, v in summary.units.items() if k != "chir_first_peak_amplitude"}
            return dataclasses.replace(summary, results=results, units=units)

        monkeypatch.setattr(exafs_ensemble.feff_summary, "summarise", no_unit)
        node = _workchain(ProcessState.FINISHED, exit_status=0)
        assert "chir_first_peak_amplitude" not in ExafsEnsembleTask().summarise(node).headline

    @pytest.mark.parametrize(
        "state",
        [
            ProcessState.CREATED,
            ProcessState.WAITING,
            ProcessState.RUNNING,
            ProcessState.FINISHED,
            ProcessState.EXCEPTED,
            ProcessState.KILLED,
        ],
    )
    def test_every_process_state_maps_to_a_step_state(self, state):
        node = _workchain(state, exit_status=0 if state is ProcessState.FINISHED else None)
        assert ExafsEnsembleTask().summarise(node).status in STEP_STATES

    def test_flags_are_the_plugin_flags(self):
        node = _workchain(ProcessState.FINISHED, exit_status=0)
        flags = ExafsEnsembleTask().flags(node)
        assert set(flags) == {
            "all_snapshots_finished",
            "k_coverage_full",
            "ft_window_covered",
            "archive_present",
        }


@pytest.mark.usefixtures("aiida_profile_clean")
def test_summarising_a_non_ensemble_node_is_refused():
    node = orm.WorkChainNode()
    node.base.attributes.set("process_label", "SomethingElse")
    node.store()
    with pytest.raises(ValueError):
        ExafsEnsembleTask().summarise(node)
