"""Tests for the `exafs.compare.v1` task: input schema, validation, builder, envelope, and a real
run of aiida-feff's `feff.compare` workchain on a synthetic ensemble archive."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import ProcessState, run_get_node
from aiida.plugins import WorkflowFactory
from aiida_feff.data.archive import ExafsArchiveData
from aiida_feff.data.xasdata import XasData
from md_exafs.hdf5 import SHARD_VERSION
from pydantic import ValidationError
from task_fixtures import ensemble_archive, spectrum_file

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import NodeRef, StepRef, TaskError
from aiida_tasks.task import BuildContext, StepContext
from aiida_tasks.tasks.exafs_compare import ExafsCompareInputs, ExafsCompareTask

TARGET = TargetConfig(name="local", computer="localhost", codes={}, resources={})
ARCHIVE_STEP = {"step": 0, "output": "archive"}
EXPERIMENT_STEP = {"step": 1, "output": "experiment"}
MISSING_UUID = "00000000-0000-0000-0000-000000000000"
CITE_TEMPLATE = "exafs.compare.v1 [[aiida:{uuid}]] (pk={pk})"


def _inputs(**overrides) -> ExafsCompareInputs:
    """Inputs with a chained archive and a chained experiment, unless overridden."""
    return ExafsCompareInputs(
        **{"archive": ARCHIVE_STEP, "experiment": EXPERIMENT_STEP, **overrides}
    )


def _unstored_xas(*, with_chi: bool = True) -> XasData:
    node = XasData()
    k = np.arange(0.05, 16.0, 0.05)
    if with_chi:
        node.set_chi(k, 0.6 * np.sin(5.0 * k + 0.25))
    else:
        node.set_spectrum(k, np.sin(k), np.cos(k))
    return node


def _xas(*, with_chi: bool = True) -> XasData:
    return _unstored_xas(with_chi=with_chi).store()


def _batch_shard() -> ExafsArchiveData:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "shard.h5"
        with h5py.File(path, "w") as handle:
            handle.create_group("meta").attrs["format_version"] = SHARD_VERSION
        return ExafsArchiveData(file=str(path)).store()


def _ctx(**refs) -> BuildContext:
    return BuildContext(target=TARGET, refs=refs)


def _issue_codes(issues) -> list[str]:
    return [issue.code for issue in issues]


def test_declarations():
    task = ExafsCompareTask
    assert (task.id, task.version) == ("exafs.compare.v1", 1)
    assert task.process_class() is WorkflowFactory("feff.compare")
    assert task.targets == ("local",)
    assert task.code_roles == ()
    assert task.ref_fields == {
        "archive": "ExafsArchiveData",
        "experiment": "XasData",
        "experiment_file": "SinglefileData",
    }
    assert task.output_types == {
        "experiment": "XasData",
        "fit_ensemble": "Dict",
        "site_groups": "Dict",
        "peak_attribution": "Dict",
        "site_group_weights": "Dict",
    }
    assert set(task.quantities) == {"calcjobs", "stored_bytes"}
    assert set(task.units) == set(task.headlines)
    json.dumps(task.input_model.model_json_schema())


def test_the_archive_and_the_spectrum_may_each_be_a_step_or_a_stored_node():
    inputs = _inputs(archive={"uuid": "a"}, experiment={"uuid": "e"})
    assert isinstance(inputs.archive, NodeRef)
    assert isinstance(inputs.experiment, NodeRef)
    assert isinstance(_inputs().archive, StepRef)


def test_run_flags_default_on_and_parameter_dicts_default_empty():
    inputs = ExafsCompareInputs(archive=ARCHIVE_STEP, experiment=EXPERIMENT_STEP)
    assert (inputs.run_site_groups, inputs.run_attribution, inputs.run_site_weights) == (
        True,
        True,
        True,
    )
    assert inputs.fit_params == inputs.group_params == inputs.attribution_params == {}
    assert inputs.import_params == {}


def test_an_unknown_input_field_is_rejected():
    with pytest.raises(ValidationError):
        ExafsCompareInputs(archive=ARCHIVE_STEP, experiment=EXPERIMENT_STEP, fit={})


class TestValidateInputs:
    def validate(self, **overrides):
        return ExafsCompareTask().validate_inputs(_inputs(**overrides), StepContext(target=TARGET))

    def test_a_chained_archive_and_spectrum_pass(self):
        assert self.validate() == []

    def test_no_experiment_source_is_refused(self):
        issues = self.validate(experiment=None)
        assert _issue_codes(issues) == ["experiment_source_missing"]
        assert issues[0].field == "experiment"

    def test_both_experiment_sources_are_refused(self):
        issues = self.validate(experiment_file={"uuid": MISSING_UUID})
        assert _issue_codes(issues) == ["experiment_source_conflict"]
        assert issues[0].field == "experiment_file"

    def test_import_params_need_an_experiment_file(self):
        issues = self.validate(experiment=None, import_params={"group": "x"})
        assert _issue_codes(issues) == ["experiment_source_missing", "import_params_without_file"]
        assert self.validate(experiment=None, experiment_file={"uuid": MISSING_UUID}) == []
        (issue,) = self.validate(import_params={"group": "x"})
        assert issue.code == "import_params_without_file"

    @pytest.mark.parametrize(
        "field, params",
        [
            ("fit_params", {"bogus": 1}),
            ("group_params", {"ft_params": {}, "n_groups": 2, "nope": 1}),
            ("attribution_params", {"peak": True}),
        ],
    )
    def test_unknown_parameter_keys_are_refused_with_the_plugins_key_sets(self, field, params):
        (issue,) = self.validate(**{field: params})
        assert (issue.code, issue.field) == ("unknown_param", field)
        assert "Valid keys" in issue.message

    def test_unknown_import_key_is_refused(self):
        issues = self.validate(
            experiment=None,
            experiment_file={"uuid": MISSING_UUID},
            import_params={"colour": "red"},
        )
        assert _issue_codes(issues) == ["unknown_param"]

    def test_the_plugins_parameter_keys_are_accepted(self):
        issues = self.validate(
            fit_params={"kweights": [1, 2], "vary": ["s02"], "s02": 0.9},
            group_params={"tol": 0.1, "n_groups": 2},
            attribution_params={"by": "sites", "prominence": 0.05},
        )
        assert issues == []

    @pytest.mark.usefixtures("aiida_profile_clean")
    def test_a_stored_ensemble_archive_passes(self):
        assert self.validate(archive={"uuid": ensemble_archive().uuid}) == []

    @pytest.mark.usefixtures("aiida_profile_clean")
    def test_a_batch_shard_is_refused(self):
        issues = self.validate(archive={"uuid": _batch_shard().uuid})
        assert _issue_codes(issues) == ["archive_not_ensemble"]
        assert issues[0].field == "archive"

    @pytest.mark.usefixtures("aiida_profile_clean")
    def test_a_stored_node_that_is_not_an_archive_is_refused(self):
        issues = self.validate(archive={"uuid": orm.Int(1).store().uuid})
        assert _issue_codes(issues) == ["wrong_node_type"]
        assert issues[0].field == "archive"

    @pytest.mark.usefixtures("aiida_profile_clean")
    def test_a_stored_spectrum_with_chi_k_passes(self):
        assert self.validate(experiment={"uuid": _xas().uuid}) == []

    @pytest.mark.usefixtures("aiida_profile_clean")
    def test_a_stored_spectrum_without_chi_k_is_refused(self):
        issues = self.validate(experiment={"uuid": _xas(with_chi=False).uuid})
        assert _issue_codes(issues) == ["no_chi_k"]
        assert issues[0].field == "experiment"

    @pytest.mark.usefixtures("aiida_profile_clean")
    def test_a_stored_experiment_file_passes(self):
        issues = self.validate(experiment=None, experiment_file={"uuid": spectrum_file().uuid})
        assert issues == []

    @pytest.mark.usefixtures("aiida_profile_clean")
    def test_an_experiment_file_that_is_not_a_file_is_refused(self):
        issues = self.validate(
            experiment=None, experiment_file={"uuid": _xas().uuid}
        )
        assert _issue_codes(issues) == ["wrong_node_type"]
        assert issues[0].field == "experiment_file"

    @pytest.mark.usefixtures("aiida_profile_clean")
    def test_an_unknown_node_is_left_to_the_planner(self):
        unknown = "00000000-0000-0000-0000-000000000000"
        assert self.validate(archive={"uuid": unknown}, experiment={"uuid": unknown}) == []


def test_predict_launches_no_calcjob_and_reports_every_declared_quantity():
    prediction = ExafsCompareTask().predict(_inputs(), StepContext(target=TARGET))
    assert prediction.quantities["calcjobs"] == 0
    assert prediction.quantities["stored_bytes"] > 0
    assert set(prediction.quantities) == set(ExafsCompareTask.quantities)


@pytest.mark.usefixtures("aiida_profile_clean")
class TestBuildInputs:
    def test_a_stored_spectrum_is_passed_as_the_experiment_input(self):
        archive, xas = ensemble_archive(), _xas()
        ctx = _ctx(archive=archive, experiment=xas)

        builder = ExafsCompareTask().build_inputs(
            _inputs(archive=ARCHIVE_STEP, fit_params={"kweights": [2]}), ctx
        )

        assert builder.archive.uuid == archive.uuid
        assert builder.experiment.uuid == xas.uuid
        assert "experiment_file" not in builder
        assert builder.fit_params.get_dict() == {"kweights": [2]}
        spec_inputs = ExafsCompareTask.process_class().spec().inputs
        assert spec_inputs.validate(builder._inputs(prune=True)) is None

    def test_an_experiment_file_is_imported_with_its_import_parameters(self):
        archive, source = ensemble_archive(), spectrum_file()
        ctx = _ctx(archive=archive, experiment_file=source)

        builder = ExafsCompareTask().build_inputs(
            _inputs(
                experiment=None,
                experiment_file={"uuid": source.uuid},
                import_params={"labels": "k,chi"},
            ),
            ctx,
        )

        assert builder.experiment_file.uuid == source.uuid
        assert "experiment" not in builder
        assert builder.import_params.get_dict() == {"labels": "k,chi"}
        spec_inputs = ExafsCompareTask.process_class().spec().inputs
        assert spec_inputs.validate(builder._inputs(prune=True)) is None

    def test_run_flags_reach_the_builder_as_bools(self):
        ctx = _ctx(archive=ensemble_archive(), experiment=_xas())
        builder = ExafsCompareTask().build_inputs(
            _inputs(run_attribution=False, run_site_weights=False), ctx
        )
        assert builder.run_site_groups.value is True
        assert builder.run_attribution.value is False
        assert builder.run_site_weights.value is False

    def test_the_provenance_is_plain_json_and_names_no_node(self):
        ctx = _ctx(archive=ensemble_archive(), experiment=_xas())
        ExafsCompareTask().build_inputs(
            _inputs(fit_params={"vary": ["s02"]}, attribution_params={"by": "sites"}), ctx
        )

        assert ctx.provenance["protocol"] is None
        assert ctx.provenance["clean_workdir"] == "unsupported"
        assert ctx.provenance["overrides"]["fit_params"] == {"vary": ["s02"]}
        assert ctx.provenance["overrides"]["attribution_params"] == {"by": "sites"}
        assert "import_params" not in ctx.provenance["overrides"]
        json.dumps(ctx.provenance, allow_nan=False)

    def test_a_batch_shard_is_refused_at_build(self):
        ctx = _ctx(archive=_batch_shard(), experiment=_xas())
        with pytest.raises(TaskError) as excinfo:
            ExafsCompareTask().build_inputs(_inputs(), ctx)
        assert _issue_codes(excinfo.value.issues) == ["archive_not_ensemble"]

    def test_a_spectrum_without_chi_k_is_refused_at_build(self):
        ctx = _ctx(archive=ensemble_archive(), experiment=_xas(with_chi=False))
        with pytest.raises(TaskError) as excinfo:
            ExafsCompareTask().build_inputs(_inputs(), ctx)
        assert _issue_codes(excinfo.value.issues) == ["no_chi_k"]


def _attach(node, output, label: str) -> None:
    calc = orm.CalcFunctionNode().store()
    output.base.links.add_incoming(calc, link_type=LinkType.CREATE, link_label="result")
    output.store()
    output.base.links.add_incoming(node, link_type=LinkType.RETURN, link_label=label)


def _fit(*, s02=0.92, e0_shift=-1.4, rfactor=0.02) -> dict:
    """A Fit A result as md-exafs writes it; a value that is not finite is None there."""

    def param(value, start):
        return {"value": value, "stderr": 0.01, "start": start, "vary": True}

    return {
        "fit_type": "ensemble",
        "fit_space": "r",
        "ft_params": {"kmin": 3.0, "kmax": 12.0, "kweight": 2},
        "rrange": [1.0, 3.0],
        "params": {"s02": param(s02, 1.0), "e0_shift": param(e0_shift, 0.0)},
        "rfactor": rfactor,
        "rfactor_r": rfactor,
        "rfactor_k": rfactor,
        "units": {"chir": "A^-3"},
        "warnings": [],
    }


def _compare_node(*, exit_status: int = 0, exit_message: str | None = None, outputs=None):
    node = orm.WorkChainNode()
    node.base.attributes.set("process_label", "ExafsComparisonWorkChain")
    node.set_process_state(ProcessState.FINISHED)
    node.set_exit_status(exit_status)
    if exit_message is not None:
        node.set_exit_message(exit_message)
    node.store()
    for label, output in (outputs or {}).items():
        _attach(node, output, label)
    return node


@pytest.mark.usefixtures("aiida_profile_clean")
class TestSummarise:
    def test_a_finished_comparison_gives_three_cited_headlines_in_their_units(self):
        node = _compare_node(
            outputs={
                "fit_ensemble": orm.Dict(dict=_fit()),
                "site_groups": orm.Dict(dict={"n_groups": 2, "n_sites": 2, "groups": []}),
                "peak_attribution": orm.Dict(dict={"peaks": []}),
                "experiment": _unstored_xas(),
            }
        )

        envelope = ExafsCompareTask().summarise(node)

        cite = CITE_TEMPLATE.format(uuid=node.uuid, pk=node.pk)
        assert envelope.status == "finished"
        assert envelope.headline == {
            "fit_s02": {"value": 0.92, "unit": "dimensionless", "cite": cite},
            "fit_e0_shift": {"value": -1.4, "unit": "eV", "cite": cite},
            "fit_rfactor": {"value": 0.02, "unit": "dimensionless", "cite": cite},
        }
        assert set(envelope.outputs) == {
            "fit_ensemble",
            "site_groups",
            "peak_attribution",
            "experiment",
        }
        assert envelope.extra["fit"]["params"]["e0_shift"]["value"] == -1.4
        assert envelope.extra["lineage"] == {"parent_uuids": []}
        assert envelope.extra["exit_hint"] is None
        json.loads(envelope.model_dump_json())

    def test_a_non_finite_fit_value_gives_no_headline_for_it(self):
        node = _compare_node(
            outputs={"fit_ensemble": orm.Dict(dict=_fit(s02=None, rfactor=None))}
        )

        envelope = ExafsCompareTask().summarise(node)

        assert set(envelope.headline) == {"fit_e0_shift"}
        assert envelope.headline["fit_e0_shift"]["value"] == -1.4

    def test_a_run_without_a_fit_has_no_headline(self):
        envelope = ExafsCompareTask().summarise(_compare_node())
        assert envelope.headline == {}
        assert envelope.outputs == {}
        assert envelope.extra["fit"] is None

    def test_a_failed_comparison_reports_its_exit_message_and_status(self):
        node = _compare_node(
            exit_status=301, exit_message="Ensemble fit against experiment failed: boom."
        )

        envelope = ExafsCompareTask().summarise(node)

        assert envelope.status == "failed"
        assert envelope.exit["code"] == 301
        assert envelope.exit["message"] == "Ensemble fit against experiment failed: boom."
        assert envelope.headline == {}
        assert envelope.warnings

    def test_classify_follows_the_exit_status(self):
        assert ExafsCompareTask().classify(_compare_node()) == "finished"
        assert ExafsCompareTask().flags(_compare_node()) == {"completed": True}
        assert ExafsCompareTask().classify(_compare_node(exit_status=300)) == "failed"


def _run(inputs: ExafsCompareInputs, **refs) -> orm.WorkChainNode:
    """Build the step with its stored nodes and run it through the workchain, in process."""
    builder = ExafsCompareTask().build_inputs(inputs, _ctx(**refs))
    _, node = run_get_node(builder)
    return node


def _assert_real_comparison(node, *, experiment_uuid: str | None) -> None:
    assert node.is_finished_ok, node.exit_message
    envelope = ExafsCompareTask().summarise(node)
    cite = CITE_TEMPLATE.format(uuid=node.uuid, pk=node.pk)

    assert envelope.status == "finished"
    assert set(envelope.headline) == {"fit_s02", "fit_e0_shift", "fit_rfactor"}
    for name, value in envelope.headline.items():
        assert math.isfinite(value["value"]), name
        assert value["cite"] == cite
        assert f"[[aiida:{node.uuid}]]" in value["cite"]
    assert envelope.headline["fit_s02"]["unit"] == "dimensionless"
    assert envelope.headline["fit_e0_shift"]["unit"] == "eV"
    assert {"fit_ensemble", "experiment", "site_groups"} <= set(envelope.outputs)
    if experiment_uuid is not None:
        assert envelope.outputs["experiment"] == experiment_uuid
    spectrum = orm.load_node(uuid=envelope.outputs["experiment"])
    assert {"k", "chi_k"} <= set(spectrum.get_arraynames())
    assert envelope.extra["site_groups"]["n_groups"] >= 1
    json.loads(envelope.model_dump_json())


@pytest.mark.usefixtures("aiida_profile_clean")
class TestRunsFeffCompare:
    """The real workchain, run in process on a synthetic ensemble archive of two sites."""

    def test_a_stored_spectrum_is_compared_with_the_archive(self):
        archive, xas = ensemble_archive(n_frames=3, n_sites=2), _xas()
        inputs = ExafsCompareInputs(
            archive={"uuid": archive.uuid}, experiment={"uuid": xas.uuid}
        )

        node = _run(inputs, archive=archive, experiment=xas)

        _assert_real_comparison(node, experiment_uuid=xas.uuid)

    def test_an_ascii_spectrum_file_is_imported_then_compared(self):
        archive, source = ensemble_archive(n_frames=3, n_sites=2), spectrum_file()
        inputs = ExafsCompareInputs(
            archive={"uuid": archive.uuid},
            experiment_file={"uuid": source.uuid},
            import_params={"labels": "k,chi"},
        )

        node = _run(inputs, archive=archive, experiment_file=source)

        _assert_real_comparison(node, experiment_uuid=None)
        imported = orm.load_node(uuid=ExafsCompareTask().summarise(node).outputs["experiment"])
        assert imported.base.attributes.get("source_file") == "spectrum.dat"
        assert imported.uuid != source.uuid
