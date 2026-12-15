import hashlib
import logging
import sys
from functools import lru_cache
from types import SimpleNamespace
from typing import ClassVar

import pytest
import yaml
from pydantic import BaseModel, create_model

from aiida_tasks.models import TaskError
from aiida_tasks.registry import (
    PACKAGED_MANIFESTS_DIR,
    Registry,
    ViewRegistry,
    clear_entry_point_cache,
    entry_point_available,
)
from aiida_tasks.task import Task, View

_INPUTS = create_model("Inputs", n=(int, 1))


class _StubTask(Task):
    """Implements the abstract contract with no-ops so tests can declare ids and versions."""

    input_model: ClassVar[type[BaseModel]] = _INPUTS
    output_types: ClassVar[dict[str, str]] = {"structure": "StructureData"}
    targets: ClassVar[tuple[str, ...]] = ("local",)

    @classmethod
    def process_class(cls):
        raise NotImplementedError

    def validate_inputs(self, inputs, ctx):
        return []

    def predict(self, inputs, ctx):
        raise NotImplementedError

    def build_inputs(self, inputs, ctx):
        raise NotImplementedError

    def classify(self, node):
        return "finished"

    def summarise(self, node):
        raise NotImplementedError

    def flags(self, node):
        return {}


def _task(task_id: str, version: int, **attrs) -> type[Task]:
    body = {"id": task_id, "version": version, "description": "stub", **attrs}
    return type(f"Task_{task_id.replace('.', '_')}_{version}", (_StubTask,), body)


class _Dist:
    def __init__(self, name, version):
        self.name = name
        self.version = version


class _EntryPoint:
    def __init__(self, name, target=None, error=None, dist=None):
        self.name = name
        self.dist = dist
        self._target = target
        self._error = error

    def load(self):
        if self._error is not None:
            raise self._error
        return self._target


def _fingerprint_of(task_cls, dist=None):
    reg = Registry(entries=[_EntryPoint("only", task_cls, dist=dist or _Dist("aiida-tasks", "1"))])
    return reg.fingerprint(reg.get(task_cls.id, task_cls.version))


def test_loads_tasks_and_requires_explicit_version():
    reg = Registry(
        entries=[
            _EntryPoint("mlip.md.v1", _task("mlip.md.v1", 1)),
            _EntryPoint("mlip.md.v2", _task("mlip.md.v1", 2)),
            _EntryPoint("exafs.ensemble.v1", _task("exafs.ensemble.v1", 1)),
        ]
    )
    assert reg.get("mlip.md.v1", 2).version == 2
    assert reg.get("mlip.md.v1", 1).version == 1
    assert [(t.id, t.version) for t in reg.list()] == [
        ("exafs.ensemble.v1", 1),
        ("mlip.md.v1", 1),
        ("mlip.md.v1", 2),
    ]
    assert reg.delisted == {}
    with pytest.raises(TypeError):
        reg.get("mlip.md.v1")


def test_unknown_task_and_version_raise_task_error_with_hints():
    reg = Registry(entries=[_EntryPoint("mlip.md.v1", _task("mlip.md.v1", 1))])
    with pytest.raises(TaskError) as unknown:
        reg.get("nope.v1", 1)
    assert unknown.value.status == 404
    assert unknown.value.issues[0].code == "unknown_task"
    with pytest.raises(TaskError) as bad_version:
        reg.get("mlip.md.v1", 9)
    assert bad_version.value.status == 404
    assert bad_version.value.issues[0].code == "unknown_task_version"
    assert bad_version.value.issues[0].hint


def test_broken_entry_point_is_delisted_and_does_not_stop_registry():
    reg = Registry(
        entries=[
            _EntryPoint("broken.v1", error=ImportError("no module named torchless")),
            _EntryPoint("good.v1", _task("good.v1", 1)),
        ]
    )
    assert "ImportError" in reg.delisted["broken.v1"]
    assert "no module named torchless" in reg.delisted["broken.v1"]
    assert reg.get("good.v1", 1).version == 1
    with pytest.raises(TaskError) as excinfo:
        reg.get("broken.v1", 1)
    assert excinfo.value.status == 404


def test_invalid_task_classes_are_delisted():
    class NotATask:
        id = "x.v1"
        version = 1

    missing_version = type("MissingVersion", (_StubTask,), {"id": "y.v1"})
    abstract = type(
        "Abstract",
        (Task,),
        {"id": "z.v1", "version": 1, "input_model": _INPUTS, "output_types": {}},
    )
    entries = [
        _EntryPoint("not-a-task", NotATask),
        _EntryPoint("missing-version", missing_version),
        _EntryPoint("bad-input-model", _task("a.v1", 1, input_model=dict)),
        _EntryPoint("no-process-class", _task("b.v1", 1, process_class=None)),
        _EntryPoint("non-json-pins", _task("c.v1", 1, pins={"fn": object()})),
        _EntryPoint("incomplete", abstract),
    ]
    reg = Registry(entries=entries)
    assert set(reg.delisted) == {entry.name for entry in entries}
    assert "JSON" in reg.delisted["non-json-pins"]
    assert reg.list() == []


def test_shadowing_delists_both_entry_points_and_loads_neither():
    reg = Registry(
        entries=[
            _EntryPoint("first", _task("mlip.md.v1", 1)),
            _EntryPoint("second", _task("mlip.md.v1", 1)),
            _EntryPoint("other", _task("x.v1", 1)),
        ]
    )
    assert set(reg.delisted) == {"first", "second"}
    assert "duplicate" in reg.delisted["first"]
    assert [t.id for t in reg.list()] == ["x.v1"]
    with pytest.raises(TaskError) as excinfo:
        reg.get("mlip.md.v1", 1)
    assert excinfo.value.issues[0].code == "unknown_task"


def test_fingerprint_is_stable_across_registries():
    entries = [_EntryPoint("mlip.md.v1", _task("mlip.md.v1", 1), dist=_Dist("aiida-tasks", "1"))]
    first = Registry(entries=entries)
    second = Registry(entries=entries)
    task = first.get("mlip.md.v1", 1)
    assert first.fingerprint(task) == second.fingerprint(second.get("mlip.md.v1", 1))
    assert len(first.fingerprint(task)) == 64


def test_fingerprint_ignores_method_bodies():
    before = _fingerprint_of(_task("mlip.md.v1", 1, build_inputs=lambda self, i, c: 1))
    after = _fingerprint_of(_task("mlip.md.v1", 1, build_inputs=lambda self, i, c: 2))
    assert before == after


@pytest.mark.parametrize(
    ("attr", "value"),
    [
        ("quantities", ("natoms", "steps")),
        ("pins", {"protocol": "fast"}),
        ("targets", ("local", "scarf")),
        ("code_roles", ("janus",)),
        ("optional_code_roles", ("python",)),
        ("structure_field", "structure"),
        ("supercell_field", "supercell"),
        ("ref_fields", {"upstream": "StructureData"}),
        ("allowlisted_fields", {"model": "model"}),
        ("output_types", {"trajectory": "TrajectoryData"}),
        ("input_model", create_model("Inputs", n=(int, 1), extra=(str, "x"))),
    ],
)
def test_fingerprint_changes_with_each_declared_field(attr, value):
    base = _fingerprint_of(_task("mlip.md.v1", 1, quantities=("natoms",), pins={}))
    changed = _fingerprint_of(
        _task("mlip.md.v1", 1, **{"quantities": ("natoms",), "pins": {}, attr: value})
    )
    assert changed != base


@pytest.mark.parametrize(
    "dist",
    [_Dist("aiida-tasks", "2"), _Dist("other-plugin", "1")],
)
def test_fingerprint_changes_with_distribution(dist):
    base = _fingerprint_of(_task("mlip.md.v1", 1), dist=_Dist("aiida-tasks", "1"))
    assert _fingerprint_of(_task("mlip.md.v1", 1), dist=dist) != base


def test_entry_point_without_dist_falls_back_to_unknown_distribution():
    reg = Registry(entries=[_EntryPoint("mlip.md.v1", _task("mlip.md.v1", 1))])
    assert reg.distribution(reg.get("mlip.md.v1", 1)) == ("unknown", "0")


def test_taskset_hash_is_sha256_of_sorted_id_version_fingerprint_lines():
    reg = Registry(
        entries=[
            _EntryPoint("mlip.md.v1", _task("mlip.md.v1", 1)),
            _EntryPoint("exafs.ensemble.v1", _task("exafs.ensemble.v1", 1)),
        ]
    )
    lines = sorted(f"{t.id}:{t.version}:{reg.fingerprint(t)}" for t in reg.list())
    assert reg.taskset_hash == hashlib.sha256("\n".join(lines).encode()).hexdigest()


def test_taskset_hash_is_order_independent():
    entries = [
        _EntryPoint("mlip.md.v1", _task("mlip.md.v1", 1)),
        _EntryPoint("exafs.ensemble.v1", _task("exafs.ensemble.v1", 1)),
    ]
    assert (
        Registry(entries=entries).taskset_hash
        == Registry(entries=list(reversed(entries))).taskset_hash
    )


def test_taskset_hash_changes_when_only_a_fingerprint_changes():
    before = Registry(entries=[_EntryPoint("mlip.md.v1", _task("mlip.md.v1", 1, quantities=()))])
    after = Registry(
        entries=[_EntryPoint("mlip.md.v1", _task("mlip.md.v1", 1, quantities=("natoms",)))]
    )
    assert before.taskset_hash != after.taskset_hash


def _view(name, applies=lambda node: True):
    return type(
        f"View_{name}",
        (View,),
        {
            "name": name,
            "description": "stub",
            "applies": lambda self, node: applies(node),
            "render": lambda self, node, params: {},
        },
    )


def test_view_registry_loads_sorted_and_gets_by_name():
    reg = ViewRegistry(entries=[_EntryPoint("b", _view("b")), _EntryPoint("a", _view("a"))])
    assert [v.name for v in reg.list()] == ["a", "b"]
    assert isinstance(reg.get("a"), View)
    assert reg.delisted == {}


def test_unknown_view_raises_task_error():
    reg = ViewRegistry(entries=[_EntryPoint("a", _view("a"))])
    with pytest.raises(TaskError) as excinfo:
        reg.get("nope")
    assert excinfo.value.status == 404
    assert excinfo.value.issues[0].code == "unknown_view"


def test_for_node_returns_only_views_that_apply():
    reg = ViewRegistry(
        entries=[
            _EntryPoint("only-x", _view("only-x", applies=lambda node: node == "x")),
            _EntryPoint("everything", _view("everything")),
        ]
    )
    assert [v.name for v in reg.for_node("x")] == ["everything", "only-x"]
    assert [v.name for v in reg.for_node("y")] == ["everything"]


def test_view_whose_applies_raises_is_skipped_and_logged(caplog):
    def explode(node):
        raise RuntimeError("bad node")

    reg = ViewRegistry(
        entries=[_EntryPoint("bad", _view("bad", applies=explode)), _EntryPoint("ok", _view("ok"))]
    )
    with caplog.at_level(logging.WARNING):
        names = [v.name for v in reg.for_node("x")]
    assert names == ["ok"]
    assert "bad" in caplog.text


def test_view_shadowing_and_invalid_views_are_delisted():
    reg = ViewRegistry(
        entries=[
            _EntryPoint("first", _view("same")),
            _EntryPoint("second", _view("same")),
            _EntryPoint("not-a-view", int),
            _EntryPoint("broken", error=ImportError("gone")),
            _EntryPoint("fine", _view("fine")),
        ]
    )
    assert set(reg.delisted) == {"first", "second", "not-a-view", "broken"}
    assert [v.name for v in reg.list()] == ["fine"]


def test_unavailable_task_is_skipped_not_delisted_and_does_not_shadow_a_loaded_one():
    unavailable = _task("mlip.md.v1", 1, is_available=classmethod(lambda cls: False))
    reg = Registry(
        entries=[
            _EntryPoint("gated", unavailable),
            _EntryPoint("loaded", _task("mlip.md.v1", 1)),
        ]
    )
    assert "unavailable" in reg.skipped["gated"]
    assert reg.delisted == {}
    assert [(t.id, t.version) for t in reg.list()] == [("mlip.md.v1", 1)]
    assert reg.get("mlip.md.v1", 1).is_available() is True


def test_task_whose_is_available_raises_is_delisted():
    def probe(cls):
        raise RuntimeError("probe failed")

    broken = _task("bad.v1", 1, is_available=classmethod(probe))
    reg = Registry(entries=[_EntryPoint("probe", broken)])
    assert "RuntimeError" in reg.delisted["probe"]
    assert reg.skipped == {}
    assert reg.list() == []


def test_unavailable_view_is_skipped_not_delisted():
    gated = type(
        "GatedView",
        (View,),
        {
            "name": "gated",
            "description": "stub",
            "applies": lambda self, node: True,
            "render": lambda self, node, params: {},
            "is_available": classmethod(lambda cls: False),
        },
    )
    reg = ViewRegistry(entries=[_EntryPoint("gated", gated), _EntryPoint("ok", _view("ok"))])
    assert "unavailable" in reg.skipped["gated"]
    assert reg.delisted == {}
    assert [v.name for v in reg.list()] == ["ok"]


def test_entry_point_available_reports_installed_entry_points_only():
    assert entry_point_available("aiida_tasks.tasks", "mlip.md.v1") is True
    assert entry_point_available("aiida_tasks.tasks", "nonexistent.v1") is False


def test_custom_entry_point_group_skips_packaged_manifests():
    reg = Registry(group="aiida_tasks.nonexistent_test_group")
    assert reg.list() == []
    assert reg.delisted == {}
    assert reg.skipped == {}


def test_installed_group_loads_the_in_repo_tasks():
    reg = Registry()
    ids = {task.id for task in reg.list()}
    assert {
        "mlip.singlepoint.v1",
        "mlip.md.v1",
        "mlip.relax.v1",
        "exafs.ensemble.v1",
        "exafs.chir.v1",
        "exafs.compare.v1",
        "dft.scf.v1",
        "dft.relax.v1",
        "dft.bands.v1",
    } <= ids, reg.delisted
    declarative = {"dft.scf.v1": "aiida-quantumespresso", "exafs.chir.v1": "aiida-feff"}
    for task in reg.list():
        # An entry-point task is fingerprinted with aiida-tasks, a manifest with the plugin it runs.
        assert reg.distribution(task)[0] == declarative.get(task.id, "aiida-tasks")


def test_role_plugins_are_not_part_of_the_fingerprint():
    plain = _task("t.v1", 1, code_roles=("alpha",))
    mapped = _task("t.v1", 1, code_roles=("alpha",), role_plugins={"alpha": "eng.*"})
    assert _fingerprint_of(plain) == _fingerprint_of(mapped)


def test_clear_entry_point_cache_clears_the_loaded_entry_point_listings(monkeypatch):
    calls = []

    @lru_cache
    def listing():
        calls.append(1)
        return ()

    monkeypatch.setitem(
        sys.modules,
        "aiida.plugins.entry_point",
        SimpleNamespace(eps=listing, eps_select=lru_cache(lambda: calls.append(2))),
    )
    listing()
    listing()
    assert calls == [1]
    clear_entry_point_cache()
    listing()
    assert calls == [1, 1]


def test_clear_entry_point_cache_ignores_a_missing_or_odd_module(monkeypatch):
    monkeypatch.delitem(sys.modules, "aiida.plugins.entry_point", raising=False)
    clear_entry_point_cache()
    monkeypatch.setitem(sys.modules, "aiida.plugins.entry_point", SimpleNamespace(eps=object()))
    clear_entry_point_cache()


def _manifest(directory, name: str, **changes) -> None:
    data = yaml.safe_load((PACKAGED_MANIFESTS_DIR / "dft_scf.yaml").read_text(encoding="utf-8"))
    data.update(changes)
    (directory / name).write_text(yaml.safe_dump(data), encoding="utf-8")


def test_reload_picks_up_added_edited_and_removed_manifests(tmp_path):
    registry = Registry(entries=[], tasks_dir=tmp_path)
    assert registry.list() == []
    empty_hash = registry.taskset_hash

    _manifest(tmp_path, "mine.yaml", id="mine.scf.v1", pins={"protocol": "balanced"})
    assert registry.list() == []
    registry.reload()
    (task,) = registry.list()
    assert task.id == "mine.scf.v1"
    first = registry.fingerprint(task)
    assert registry.taskset_hash != empty_hash

    _manifest(tmp_path, "mine.yaml", id="mine.scf.v1", pins={"protocol": "fast"})
    registry.reload()
    (task,) = registry.list()
    assert registry.fingerprint(task) != first

    (tmp_path / "mine.yaml").unlink()
    registry.reload()
    assert registry.list() == []
    assert registry.taskset_hash == empty_hash


def test_reload_recomputes_delisted_and_skipped():
    flaky = _EntryPoint("flaky", error=ImportError("gone"))
    gated = _task("gated.v1", 1, is_available=classmethod(lambda cls: False))
    registry = Registry(entries=[flaky, _EntryPoint("gated", gated)])
    assert set(registry.delisted) == {"flaky"}
    assert set(registry.skipped) == {"gated"}

    flaky._error = None
    flaky._target = _task("flaky.v1", 1)
    registry.reload()
    assert registry.delisted == {}
    assert [task.id for task in registry.list()] == ["flaky.v1"]
    assert set(registry.skipped) == {"gated"}


def test_view_registry_reload_discovers_again():
    flaky = _EntryPoint("flaky", error=ImportError("gone"))
    registry = ViewRegistry(entries=[flaky, _EntryPoint("ok", _view("ok"))])
    assert set(registry.delisted) == {"flaky"}
    flaky._error = None
    flaky._target = _view("flaky")
    registry.reload()
    assert registry.delisted == {}
    assert [view.name for view in registry.list()] == ["flaky", "ok"]
