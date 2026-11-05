from typing import ClassVar

import pytest
from pydantic import BaseModel

from aiida_tasks import registry as registry_module
from aiida_tasks.models import TaskError
from aiida_tasks.registry import Registry
from aiida_tasks.tasks.base import Task


class _StubTask(Task):
    """Implements the abstract contract with no-ops so tests can declare ids and versions."""

    input_model: ClassVar[type[BaseModel]] = BaseModel
    output_types: ClassVar[dict[str, str]] = {}

    @classmethod
    def process_class(cls):
        raise NotImplementedError

    def validate_inputs(self, inputs, upstream, structure=None):
        return []

    def predict(self, inputs, upstream, structure=None):
        raise NotImplementedError

    def build_inputs(self, inputs, ctx):
        raise NotImplementedError

    def summarise(self, node):
        raise NotImplementedError

    def flags(self, node):
        return {}


def _task(task_id: str, version: int) -> type[Task]:
    return type(
        f"Task_{task_id.replace('.', '_')}_{version}",
        (_StubTask,),
        {"id": task_id, "version": version, "description": "stub"},
    )


class _EntryPoint:
    def __init__(self, name, target=None, error=None):
        self.name = name
        self._target = target
        self._error = error
        self.loads = 0

    def load(self):
        self.loads += 1
        if self._error is not None:
            raise self._error
        return self._target


@pytest.fixture
def install(monkeypatch):
    def _install(entry_points):
        monkeypatch.setattr(
            registry_module, "entry_points", lambda group: list(entry_points)
        )
        return entry_points

    return _install


def test_loads_tasks_and_returns_latest_by_default(install):
    install(
        [
            _EntryPoint("md.mlip.v1", _task("md.mlip.v1", 1)),
            _EntryPoint("md.mlip.v2", _task("md.mlip.v1", 2)),
            _EntryPoint("exafs.ensemble.v1", _task("exafs.ensemble.v1", 1)),
        ]
    )
    reg = Registry()
    assert reg.get("md.mlip.v1").version == 2
    assert reg.get("md.mlip.v1", version=1).version == 1
    assert [(t.id, t.version) for t in reg.list()] == [
        ("exafs.ensemble.v1", 1),
        ("md.mlip.v1", 1),
        ("md.mlip.v1", 2),
    ]
    assert reg.delisted == {}


def test_each_class_is_instantiated_once(install):
    ep = _EntryPoint("md.mlip.v1", _task("md.mlip.v1", 1))
    install([ep])
    reg = Registry()
    assert reg.get("md.mlip.v1") is reg.get("md.mlip.v1")
    assert reg.list()[0] is reg.get("md.mlip.v1")
    assert ep.loads == 1


def test_broken_entry_point_is_delisted_and_does_not_stop_registry(install):
    install(
        [
            _EntryPoint("broken.v1", error=ImportError("no module named torchless")),
            _EntryPoint("good.v1", _task("good.v1", 1)),
        ]
    )
    reg = Registry()
    assert "ImportError" in reg.delisted["broken.v1"]
    assert "no module named torchless" in reg.delisted["broken.v1"]
    assert reg.get("good.v1").version == 1
    with pytest.raises(TaskError) as excinfo:
        reg.get("broken.v1")
    assert excinfo.value.status == 404


def test_non_task_and_incomplete_classes_are_delisted(install):
    class NotATask:
        id = "x.v1"
        version = 1

    class MissingVersion(_StubTask):
        id = "y.v1"

    install(
        [
            _EntryPoint("not-a-task", NotATask),
            _EntryPoint("missing-version", MissingVersion),
        ]
    )
    reg = Registry()
    assert set(reg.delisted) == {"not-a-task", "missing-version"}
    assert reg.list() == []


def test_duplicate_id_and_version_keeps_first_and_delists_second(install):
    install(
        [
            _EntryPoint("first", _task("md.mlip.v1", 1)),
            _EntryPoint("second", _task("md.mlip.v1", 1)),
        ]
    )
    reg = Registry()
    assert len(reg.list()) == 1
    assert "duplicate" in reg.delisted["second"]


def test_unknown_task_and_version_raise_task_error(install):
    install([_EntryPoint("md.mlip.v1", _task("md.mlip.v1", 1))])
    reg = Registry()
    with pytest.raises(TaskError) as unknown:
        reg.get("nope.v1")
    assert unknown.value.issues[0].code == "unknown_task"
    with pytest.raises(TaskError) as bad_version:
        reg.get("md.mlip.v1", version=9)
    assert bad_version.value.issues[0].code == "unknown_task_version"
    assert bad_version.value.issues[0].hint


def test_taskset_hash_is_stable_and_order_independent(install):
    entries = [
        _EntryPoint("md.mlip.v1", _task("md.mlip.v1", 1)),
        _EntryPoint("exafs.ensemble.v1", _task("exafs.ensemble.v1", 1)),
    ]
    install(entries)
    forward = Registry().taskset_hash
    install(list(reversed(entries)))
    backward = Registry().taskset_hash
    assert forward == backward
    assert len(forward) == 64


def test_taskset_hash_changes_with_version_set(install):
    install([_EntryPoint("md.mlip.v1", _task("md.mlip.v1", 1))])
    before = Registry().taskset_hash
    install(
        [
            _EntryPoint("md.mlip.v1", _task("md.mlip.v1", 1)),
            _EntryPoint("md.mlip.v2", _task("md.mlip.v1", 2)),
        ]
    )
    assert Registry().taskset_hash != before


def test_taskset_hash_is_sha256_of_sorted_id_version_lines(install):
    import hashlib

    install(
        [
            _EntryPoint("md.mlip.v1", _task("md.mlip.v1", 1)),
            _EntryPoint("exafs.ensemble.v1", _task("exafs.ensemble.v1", 1)),
        ]
    )
    expected = hashlib.sha256(b"exafs.ensemble.v1:1\nmd.mlip.v1:1").hexdigest()
    assert Registry().taskset_hash == expected
