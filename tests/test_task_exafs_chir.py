"""Tests for the `exafs.chir.v1` task: input schema, validation, builder and envelope. The task
computes no transform, so nothing here runs one."""

from __future__ import annotations

import json

import numpy as np
import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import ProcessState
from aiida.plugins import WorkflowFactory
from aiida_feff.data.xasdata import XasData
from pydantic import ValidationError

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import NodeRef, StepRef, TaskError
from aiida_tasks.task import BuildContext, StepContext
from aiida_tasks.tasks.exafs_chir import ExafsChirInputs, ExafsChirTask

TARGET = TargetConfig(name="local", computer="localhost", codes={}, resources={})
STEP_REF = {"step": 1, "output": "averaged_xas__all"}


def _inputs(**overrides) -> ExafsChirInputs:
    return ExafsChirInputs(**{"xas_data": STEP_REF, **overrides})


def _xas(*, with_chi: bool = True) -> XasData:
    node = XasData()
    k = np.arange(0.05, 16.0, 0.05)
    if with_chi:
        node.set_chi(k, np.sin(2.0 * k))
    else:
        node.set_spectrum(k, np.sin(k), np.cos(k))
    return node.store()


def _ctx(xas) -> BuildContext:
    return BuildContext(target=TARGET, refs={"xas_data": xas})


def test_declarations():
    task = ExafsChirTask
    assert (task.id, task.version) == ("exafs.chir.v1", 1)
    assert task.process_class() is WorkflowFactory("feff.chir")
    assert task.ref_fields == {"xas_data": "XasData"}
    assert task.code_roles == ()
    assert task.output_types == {"chir": "ArrayData"}
    assert "calcjobs" in task.quantities
    json.dumps(task.input_model.model_json_schema())


def test_the_input_names_a_step_output_or_a_stored_node():
    assert isinstance(_inputs().xas_data, StepRef)
    assert isinstance(_inputs(xas_data={"uuid": "u"}).xas_data, NodeRef)


@pytest.mark.parametrize(
    "bad",
    [
        {"kmin": -1.0},
        {"kmax": 0.0},
        {"kweight": 5},
        {"kweight": 1.5},
        {"dk": -0.1},
        {"rmax": 0.0},
        {"rmax": 31.0},
        {"window": "boxcar"},
        {"nfft": 2048},
    ],
)
def test_parameters_outside_the_plugin_limits_are_rejected(bad):
    with pytest.raises(ValidationError):
        _inputs(**bad)


def test_every_parameter_is_optional():
    params = _inputs()
    assert [params.kmin, params.kmax, params.kweight, params.dk, params.rmax, params.window] == [
        None
    ] * 6


def test_predict_launches_no_calcjob_and_reports_every_declared_quantity():
    prediction = ExafsChirTask().predict(_inputs(), StepContext(target=TARGET))
    assert prediction.quantities["calcjobs"] == 0
    assert set(prediction.quantities) == set(ExafsChirTask.quantities)


class TestValidateInputs:
    def validate(self, **overrides):
        return ExafsChirTask().validate_inputs(_inputs(**overrides), StepContext(target=TARGET))

    def test_defaults_are_valid(self):
        assert self.validate() == []

    @pytest.mark.parametrize(
        "params, field",
        [
            ({"kmin": 5.0, "kmax": 4.0}, "kmax"),
            ({"kmax": 2.0}, "kmax"),
            ({"kmin": 20.0}, "kmin"),
        ],
    )
    def test_kmin_must_be_below_kmax_counting_the_plugin_defaults(self, params, field):
        (issue,) = self.validate(**params)
        assert (issue.code, issue.field) == ("invalid_ft_params", field)

    @pytest.mark.usefixtures("aiida_profile_clean")
    def test_a_stored_spectrum_without_chi_k_is_refused(self):
        issues = self.validate(xas_data={"uuid": _xas(with_chi=False).uuid})
        assert [i.code for i in issues] == ["no_chi_k"]

    @pytest.mark.usefixtures("aiida_profile_clean")
    def test_a_stored_spectrum_with_chi_k_passes(self):
        assert self.validate(xas_data={"uuid": _xas().uuid}) == []

    @pytest.mark.usefixtures("aiida_profile_clean")
    def test_an_unknown_node_is_left_to_the_planner(self):
        assert self.validate(xas_data={"uuid": "00000000-0000-0000-0000-000000000000"}) == []


@pytest.mark.usefixtures("aiida_profile_clean")
class TestBuildInputs:
    def test_the_builder_holds_the_node_and_only_the_given_parameters(self):
        xas = _xas()
        ctx = _ctx(xas)

        builder = ExafsChirTask().build_inputs(_inputs(kmin=2.0, kweight=3), ctx)

        assert builder.xas_data.uuid == xas.uuid
        assert builder.ft_params.get_dict() == {"kmin": 2.0, "kweight": 3}
        spec_inputs = ExafsChirTask.process_class().spec().inputs
        assert spec_inputs.validate(builder._inputs(prune=True)) is None

    def test_no_parameters_leave_every_default_to_the_plugin(self):
        builder = ExafsChirTask().build_inputs(_inputs(), _ctx(_xas()))
        assert builder.ft_params.get_dict() == {}

    def test_the_parameters_are_recorded_as_overrides_of_no_protocol(self):
        ctx = _ctx(_xas())
        ExafsChirTask().build_inputs(_inputs(rmax=6.0, window="hanning"), ctx)
        assert ctx.provenance == {
            "protocol": None,
            "overrides": {"rmax": 6.0, "window": "hanning"},
            "clean_workdir": "unsupported",
        }

    def test_a_spectrum_without_chi_k_is_refused(self):
        with pytest.raises(TaskError) as excinfo:
            ExafsChirTask().build_inputs(_inputs(), _ctx(_xas(with_chi=False)))
        assert [i.code for i in excinfo.value.issues] == ["no_chi_k"]

    def test_another_node_type_is_refused(self):
        with pytest.raises(TaskError) as excinfo:
            ExafsChirTask().build_inputs(_inputs(), _ctx(orm.Int(1).store()))
        assert [i.code for i in excinfo.value.issues] == ["wrong_node_type"]


def _finished(*, chir: orm.ArrayData | None = None):
    node = orm.WorkChainNode()
    node.set_process_state(ProcessState.FINISHED)
    node.set_exit_status(0)
    node.store()
    if chir is not None:
        calc = orm.CalcFunctionNode().store()
        chir.base.links.add_incoming(calc, link_type=LinkType.CREATE, link_label="result")
        chir.store()
        chir.base.links.add_incoming(node, link_type=LinkType.RETURN, link_label="chir")
    return node


@pytest.mark.usefixtures("aiida_profile_clean")
class TestSummarise:
    def test_the_envelope_lists_the_chir_output_and_its_parameters(self):
        chir = orm.ArrayData()
        chir.set_array("r", np.linspace(0, 8, 5))
        chir.base.attributes.set("fourier_params", {"kmin": 3.0, "kweight": 2})
        node = _finished(chir=chir)

        envelope = ExafsChirTask().summarise(node)

        assert envelope.task_id == "exafs.chir.v1"
        assert envelope.status == "finished"
        assert envelope.outputs == {"chir": chir.uuid}
        assert envelope.extra == {"fourier_params": {"kmin": 3.0, "kweight": 2}}
        assert envelope.headline == {}
        json.loads(envelope.model_dump_json())

    def test_a_run_without_output_has_no_parameters_to_report(self):
        envelope = ExafsChirTask().summarise(_finished())
        assert envelope.outputs == {}
        assert envelope.extra == {}

    def test_classify_follows_the_exit_status(self):
        node = _finished()
        assert ExafsChirTask().classify(node) == "finished"
        assert ExafsChirTask().flags(node) == {"completed": True}
