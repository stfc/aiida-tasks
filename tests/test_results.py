"""Results of stored nodes: envelopes, generic descriptors and read-only views, in-process."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, ClassVar

import numpy as np
import pytest
from aiida import orm
from aiida.common.links import LinkType
from ase import Atoms
from pydantic import BaseModel, create_model

from aiida_tasks.models import Envelope, Model, NodeDescriptor, TaskError
from aiida_tasks.registry import Registry, ViewRegistry
from aiida_tasks.results import RECENT_LOG_LIMIT, RECENT_LOG_MAX_CHARS, Results
from aiida_tasks.task import Task, View

STUB = "stub.task.v1"
PINNED = "pinned.task.v1"
PLAN_ID = "plan_0123456789ab"
_INPUTS = create_model("Inputs", n=(int, 1))


class _Params(Model):
    scale: float = 1.0
    count: int = 1


class _StubTask(Task):
    input_model: ClassVar[type[BaseModel]] = _INPUTS
    output_types: ClassVar[dict[str, str]] = {}

    @classmethod
    def process_class(cls):
        return object

    def validate_inputs(self, inputs, ctx):
        return []

    def predict(self, inputs, ctx):
        raise NotImplementedError

    def build_inputs(self, inputs, ctx):
        raise NotImplementedError

    def classify(self, node):
        return "finished"

    def summarise(self, node):
        return Envelope(
            task_id=self.id,
            task_version=self.version,
            uuid=node.uuid,
            pk=node.pk,
            status="finished",
        )

    def flags(self, node):
        return {}


def _task_class(task_id: str, version: int) -> type[Task]:
    body = {"id": task_id, "version": version, "description": "stub"}
    return type(f"Task_{task_id.replace('.', '_')}_{version}", (_StubTask,), body)


class _WorkchainView(View):
    name = "workchain-view"
    description = "stub"

    def applies(self, node):
        return isinstance(node, orm.WorkChainNode)

    def render(self, node, params):
        return {"uuid": node.uuid}


class _ParamsView(View):
    name = "params-view"
    description = "stub"
    params_model = _Params

    def applies(self, node):
        return isinstance(node, orm.WorkChainNode)

    def render(self, node, params):
        params = params or _Params()
        return {"scale": params.scale, "count": params.count}


class _StructureView(View):
    name = "structure-view"
    description = "stub"

    def applies(self, node):
        return isinstance(node, orm.StructureData)

    def describe(self, node):
        return {"viewed": True}

    def render(self, node, params):
        return {"formula": node.get_formula()}


class _DictView(View):
    name = "dict-view"
    description = "stub"

    def applies(self, node):
        return isinstance(node, orm.Dict)

    def describe(self, node):
        return {"n_entries": len(node.get_dict())}

    def render(self, node, params):
        return node.get_dict()


class _EntryPoint:
    def __init__(self, name: str, target: Any):
        self.name = name
        self.dist = None
        self._target = target

    def load(self):
        return self._target


@pytest.fixture
def results(aiida_profile):
    registry = Registry(
        entries=[
            _EntryPoint("stub", _task_class(STUB, 1)),
            _EntryPoint("pinned-1", _task_class(PINNED, 1)),
            _EntryPoint("pinned-2", _task_class(PINNED, 2)),
        ]
    )
    views = ViewRegistry(
        entries=[
            _EntryPoint("workchain", _WorkchainView),
            _EntryPoint("params", _ParamsView),
            _EntryPoint("structure", _StructureView),
            _EntryPoint("dict", _DictView),
        ]
    )
    return Results(registry, views)


def _workchain(task_id: str = STUB, **extras: Any) -> orm.WorkChainNode:
    node = orm.WorkChainNode()
    node.base.extras.set_many({"task_id": task_id, "plan_id": PLAN_ID, "step": 0, **extras})
    node.store()
    return node


def _returned_array(producer: orm.WorkChainNode) -> orm.ArrayData:
    """An array made by a calcfunction called from `producer` and returned by it."""
    calc = orm.CalcFunctionNode()
    calc.base.links.add_incoming(producer, link_type=LinkType.CALL_CALC, link_label="site")
    calc.store()
    array = orm.ArrayData()
    array.set_array("chi_k", np.arange(5.0))
    array.base.links.add_incoming(calc, link_type=LinkType.CREATE, link_label="result")
    array.store()
    array.base.links.add_incoming(producer, link_type=LinkType.RETURN, link_label="out")
    return array


def _silicon() -> orm.StructureData:
    atoms = Atoms(
        "Si2",
        scaled_positions=[[0, 0, 0], [0.25, 0.25, 0.25]],
        cell=[[0, 2.7, 2.7], [2.7, 0, 2.7], [2.7, 2.7, 0]],
        pbc=True,
    )
    return orm.StructureData(ase=atoms).store()


def _node_count() -> int:
    return orm.QueryBuilder().append(orm.Node).count()


def test_task_result_is_an_envelope_with_its_applicable_views(results):
    wc = _workchain()

    envelope = results.get_result(wc.uuid)

    assert isinstance(envelope, Envelope)
    assert (envelope.task_id, envelope.task_version, envelope.uuid) == (STUB, 1, wc.uuid)
    assert [view.name for view in envelope.views] == ["params-view", "workchain-view"]
    workchain_view = envelope.views[1]
    assert workchain_view.url == f"/results/{wc.uuid}/views/workchain-view"
    assert workchain_view.params_schema == {}
    assert set(envelope.views[0].params_schema["properties"]) == {"scale", "count"}


def test_version_comes_from_extras_when_several_versions_are_loaded(results):
    assert results.get_result(_workchain(PINNED, task_version=2).uuid).task_version == 2
    assert results.get_result(_workchain(PINNED, task_version=1).uuid).task_version == 1
    assert isinstance(results.get_result(_workchain(PINNED).uuid), NodeDescriptor)


def test_result_of_an_unloaded_task_is_a_descriptor(results):
    wc = _workchain("gone.v1")

    descriptor = results.get_result(wc.uuid)

    assert isinstance(descriptor, NodeDescriptor)
    assert descriptor.producer["task_id"] == "gone.v1"


def test_array_descriptor_has_shapes_and_scalar_attributes(results):
    array = orm.ArrayData()
    array.set_array("chi_k", np.arange(5.0))
    array.base.attributes.set("site_index", 1)
    array.store()

    descriptor = results.get_result(array.uuid)

    assert descriptor.type.endswith("ArrayData")
    assert descriptor.producer is None
    assert descriptor.views == []
    assert descriptor.summary["arrays"] == {"chi_k": [5]}
    assert descriptor.summary["attributes"]["site_index"] == 1


def test_trajectory_descriptor_adds_frame_and_periodicity(results):
    traj = orm.TrajectoryData()
    traj.set_trajectory(
        symbols=["Si", "Si"],
        positions=np.zeros((3, 2, 3)),
        cells=np.stack([np.eye(3) * 5.0] * 3),
        pbc=(True, True, True),
    )
    traj.store()

    descriptor = results.get_result(traj.uuid)

    assert descriptor.summary["arrays"]["positions"] == [3, 2, 3]
    assert descriptor.summary["trajectory"] == {
        "n_frames": 3,
        "symbols": ["Si", "Si"],
        "natoms": 2,
        "periodic": True,
    }


def test_structure_descriptor_has_formula_and_cell_with_its_view_facts(results):
    structure = _silicon()

    descriptor = results.get_result(structure.uuid)

    assert descriptor.summary["formula"] == "Si2"
    assert descriptor.summary["natoms"] == 2
    assert descriptor.summary["pbc"] == [True, True, True]
    assert len(descriptor.summary["cell"]) == 3
    assert descriptor.summary["viewed"] is True
    assert [view.name for view in descriptor.views] == ["structure-view"]


def test_dict_descriptor_merges_view_facts_into_the_summary(results):
    node = orm.Dict(dict={"b": 1, "a": 2}).store()

    descriptor = results.get_result(node.uuid)

    assert descriptor.summary == {"keys": ["a", "b"], "n_entries": 2}
    assert [view.name for view in descriptor.views] == ["dict-view"]


def test_scalar_descriptors_carry_their_value(results):
    descriptor = results.get_result(orm.Int(7).store().uuid)

    assert descriptor.type == "data.core.int.Int"
    assert descriptor.label == ""
    assert descriptor.producer is None
    assert descriptor.summary == {"value": 7}
    assert descriptor.views == []


def test_long_text_node_has_no_value_in_its_summary(results):
    descriptor = results.get_result(orm.Str("x" * 300).store().uuid)

    assert descriptor.summary == {}


def test_descriptor_names_the_producer_and_the_views_reach_it(results):
    wc = _workchain()
    array = _returned_array(wc)

    descriptor = results.get_result(array.uuid)

    assert descriptor.producer == {
        "uuid": wc.uuid,
        "pk": wc.pk,
        "task_id": STUB,
        "task_version": None,
        "plan_id": PLAN_ID,
        "step": 0,
    }
    assert [view.name for view in descriptor.views] == ["params-view", "workchain-view"]
    assert descriptor.views[1].url == f"/results/{array.uuid}/views/workchain-view"
    assert results.get_view(array.uuid, "workchain-view") == {"uuid": wc.uuid}


def test_get_view_renders_with_validated_params(results):
    wc = _workchain()

    assert results.get_view(wc.uuid, "params-view", {"scale": 2.5}) == {
        "scale": 2.5,
        "count": 1,
    }
    assert results.get_view(wc.uuid, "params-view") == {"scale": 1.0, "count": 1}


def test_get_view_renders_a_structure(results):
    structure = _silicon()

    assert results.get_view(structure.uuid, "structure-view") == {"formula": "Si2"}


def test_invalid_params_are_one_issue_per_field(results):
    wc = _workchain()

    with pytest.raises(TaskError) as excinfo:
        results.get_view(wc.uuid, "params-view", {"scale": "fast", "count": "many"})

    assert excinfo.value.status == 422
    assert [issue.field for issue in excinfo.value.issues] == ["scale", "count"]
    assert {issue.code for issue in excinfo.value.issues} == {"invalid_param"}


def test_unknown_param_is_rejected_by_name(results):
    wc = _workchain()

    with pytest.raises(TaskError) as excinfo:
        results.get_view(wc.uuid, "params-view", {"scale": 2.0, "gamma": 1})

    assert excinfo.value.status == 422
    assert excinfo.value.issues[0].code == "unknown_param"
    assert excinfo.value.issues[0].field == "gamma"


def test_view_without_params_model_rejects_any_param(results):
    structure = _silicon()

    with pytest.raises(TaskError) as excinfo:
        results.get_view(structure.uuid, "structure-view", {"x": 1})

    assert excinfo.value.status == 422
    assert excinfo.value.issues[0].code == "unknown_param"
    assert "no parameters" in excinfo.value.issues[0].hint


def test_view_that_does_not_apply_is_a_conflict(results):
    integer = orm.Int(1).store()

    with pytest.raises(TaskError) as excinfo:
        results.get_view(integer.uuid, "structure-view")

    assert excinfo.value.status == 409
    assert excinfo.value.issues[0].code == "view_not_applicable"


def test_unknown_view_is_404(results):
    wc = _workchain()

    with pytest.raises(TaskError) as excinfo:
        results.get_view(wc.uuid, "nope")

    assert excinfo.value.status == 404
    assert excinfo.value.issues[0].code == "unknown_view"


def test_non_uuid_is_422(results):
    with pytest.raises(TaskError) as excinfo:
        results.get_result("not-a-uuid")

    assert excinfo.value.status == 422
    assert excinfo.value.issues[0].code == "invalid_uuid"


def test_unknown_uuid_is_404(results):
    missing = "00000000-0000-0000-0000-000000000000"

    with pytest.raises(TaskError) as excinfo:
        results.get_result(missing)
    assert excinfo.value.status == 404
    assert excinfo.value.issues[0].code == "unknown_node"

    with pytest.raises(TaskError) as excinfo:
        results.get_view(missing, "structure-view")
    assert excinfo.value.status == 404


def _envelope_with_status(status: str) -> Task:
    class _StatusTask(_StubTask):
        id = STUB
        version = 1

        def summarise(self, node):
            return Envelope(
                task_id=self.id,
                task_version=self.version,
                uuid=node.uuid,
                pk=node.pk,
                status=status,
                extra={"kept": 1},
            )

    return _StatusTask()


def _log_entry(node, message: str, minute: int, level: str = "INFO") -> None:
    orm.Log(
        time=datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minute),
        loggername="aiida_tasks.test",
        levelname=level,
        dbnode_id=node.pk,
        message=message,
    )


def test_failed_envelope_carries_bounded_recent_logs(results):
    wc = _workchain()
    for minute in range(25):
        _log_entry(wc, f"m{minute}", minute)
    _log_entry(wc, "y" * 600, 25, level="ERROR")

    envelope = results.envelope(_envelope_with_status("failed"), wc)

    recent = envelope.extra["recent_logs"]
    assert len(recent) == RECENT_LOG_LIMIT
    assert [row["message"] for row in recent[:-1]] == [f"m{m}" for m in range(6, 25)]
    assert recent[-1]["message"] == "y" * RECENT_LOG_MAX_CHARS + "..."
    assert set(recent[0]) == {"time", "level", "logger", "message"}
    assert recent[-1]["level"] == "ERROR"
    assert envelope.extra["kept"] == 1


@pytest.mark.parametrize("status", ["failed", "needs_attention"])
def test_diagnostic_statuses_get_recent_logs(results, status):
    wc = _workchain()
    _log_entry(wc, "boom", 0, level="ERROR")

    envelope = results.envelope(_envelope_with_status(status), wc)

    assert [row["message"] for row in envelope.extra["recent_logs"]] == ["boom"]


def test_finished_envelope_has_no_recent_logs(results):
    wc = _workchain()
    _log_entry(wc, "fine", 0)

    envelope = results.envelope(_envelope_with_status("finished"), wc)

    assert "recent_logs" not in envelope.extra
    assert envelope.extra == {"kept": 1}


def test_failed_envelope_without_logs_has_no_recent_logs(results):
    wc = _workchain()

    envelope = results.envelope(_envelope_with_status("failed"), wc)

    assert "recent_logs" not in envelope.extra
    assert envelope.extra == {"kept": 1}


def test_reads_store_nothing(results):
    wc = _workchain()
    array = _returned_array(wc)
    structure = _silicon()
    before = _node_count()

    results.get_result(wc.uuid)
    results.get_result(array.uuid)
    results.get_result(structure.uuid)
    results.get_view(wc.uuid, "params-view", {"scale": 3.0})
    results.get_view(array.uuid, "workchain-view")
    results.get_view(structure.uuid, "structure-view")

    assert _node_count() == before
