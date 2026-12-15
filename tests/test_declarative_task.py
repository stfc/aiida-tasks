"""Declarative tasks: manifest schema, what is derived from the process spec, loading through the
registry (distribution, skipped, delisted, operator tasks_dir) and the pilot manifests."""

from __future__ import annotations

import copy
import json
import logging
from types import SimpleNamespace
from typing import Any, Literal, get_args

import pytest
import yaml
from ase.build import bulk
from md_exafs.archive_series import KWEIGHT_RANGE, RMAX_MAX
from md_exafs.spectra import FT_WINDOWS
from pydantic import ValidationError

from aiida_tasks.config import TargetConfig, load_settings
from aiida_tasks.models import NodeRef, StepRef
from aiida_tasks.registry import PACKAGED_MANIFESTS_DIR, Registry
from aiida_tasks.resolved import ResolvedStructure
from aiida_tasks.task import BuildContext, StepContext
from aiida_tasks.tasks import qe_common
from aiida_tasks.tasks.declarative import (
    DeclarativeWorkChainTask,
    TaskManifest,
    compile_manifest,
    derive_options_paths,
    load_declarative_task,
)
from aiida_tasks.tasks.workchain import WorkChainTask

DFT = PACKAGED_MANIFESTS_DIR / "dft_scf.yaml"
CHIR = PACKAGED_MANIFESTS_DIR / "exafs_chir.yaml"


def _data(path=DFT, **changes: Any) -> dict[str, Any]:
    data = copy.deepcopy(yaml.safe_load(path.read_text(encoding="utf-8")))
    data.update(changes)
    return data


def _compile(path=DFT, **changes: Any) -> type[DeclarativeWorkChainTask]:
    return compile_manifest(TaskManifest.model_validate(_data(path, **changes)))


def _write(directory, name: str, data: dict[str, Any]):
    path = directory / name
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def _load(directory, data: dict[str, Any], name: str = "task.yaml") -> Registry:
    return Registry(entries=[], manifests=[_write(directory, name, data)])


class _Entry:
    def __init__(self, name, target):
        self.name = name
        self.dist = None
        self._target = target

    def load(self):
        return self._target


# ---- the manifest schema ----------------------------------------------------------------------


def test_the_pilot_manifests_are_valid():
    for path in (DFT, CHIR):
        TaskManifest.model_validate(_data(path))


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"surprise": 1}, "surprise"),
        ({"protocol": None}, "needs `protocol`"),
        ({"builder": "direct"}, "takes no `protocol`"),
        ({"optional_code_roles": ["nope"]}, "not in code_roles"),
        ({"quantities": ["natoms"]}, "calcjobs"),
        ({"targets": []}, "targets"),
        ({"version": 0}, "version"),
        ({"ref_descriptions": {"x": "y"}}, "not in ref_fields"),
        ({"allowlisted_fields": {"nope": "list"}}, "not input fields"),
    ],
)
def test_manifest_schema_refuses(changes, message):
    with pytest.raises(ValidationError, match=message):
        TaskManifest.model_validate(_data(**changes))


def _input(**spec: Any) -> dict[str, Any]:
    return {"inputs": {"x": {"type": "int", **spec}}}


@pytest.mark.parametrize(
    "changes, message",
    [
        (_input(scheduler_override={"role": "ghost", "option": "num_machines"}), "ghost"),
        (_input(omp_threads_role="ghost"), "ghost"),
        (_input(scheduler_override={"role": "pw", "option": "queue_name"}), "queue_name"),
        (_input(type="str", ge=1), "bounds"),
        (_input(choices=[1, 2], ge=1), "bounds"),
        (_input(choices=[]), "choices"),
        (_input(port="a", dict_port="b"), "at most one"),
        (_input(port="a"), "protocol builder has no"),
        (_input(shape="x"), "shape"),
    ],
)
def test_input_field_schema_refuses(changes, message):
    with pytest.raises(ValidationError, match=message):
        TaskManifest.model_validate(_data(**changes))


def test_a_name_may_not_be_declared_twice():
    with pytest.raises(ValidationError, match="share a name"):
        TaskManifest.model_validate(_data(inputs={"structure": {"type": "int"}}))


# ---- output types -----------------------------------------------------------------------------


def test_output_types_are_derived_from_the_process_spec():
    task = _compile()
    outputs = task.process_class().spec().outputs
    assert task.output_types == {name: port.valid_type.__name__ for name, port in outputs.items()}
    assert task.output_types["output_parameters"] == "Dict"
    assert "output_types" not in _data()


def test_output_types_given_extend_and_override_the_derived_ones():
    task = _compile(output_types={"averaged__all": "XasData", "output_parameters": "Data"})
    assert task.output_types["averaged__all"] == "XasData"
    assert task.output_types["output_parameters"] == "Data"
    assert task.output_types["output_structure"] == "StructureData"


# ---- options paths ----------------------------------------------------------------------------


def test_a_workchain_role_finds_the_namespace_that_owns_its_options():
    assert _compile().options_paths == {"pw": ("pw",)}


def test_a_calcjob_role_finds_the_root():
    task = _compile(process="quantumespresso.pw", process_group="calculation", pinned={})
    assert task.options_paths == {"pw": ("",)}


def test_an_explicit_options_path_wins():
    manifest = _data()
    manifest["code_roles"]["pw"]["options_path"] = ["pw", "elsewhere"]
    task = compile_manifest(TaskManifest.model_validate(manifest))
    assert task.options_paths == {"pw": ("pw", "elsewhere")}


def test_no_matching_namespace_is_an_error():
    manifest = _data(process="feff.chir", builder="direct", protocol=None)
    with pytest.raises(ValueError, match="no namespace"):
        compile_manifest(TaskManifest.model_validate(manifest))


def test_ambiguous_options_paths_are_refused_not_dropped(tmp_path):
    changes = {"process": "quantumespresso.pw.relax", "pinned": {}}
    with pytest.raises(ValueError, match="ambiguous options path"):
        _compile(**changes)

    registry = _load(tmp_path, _data(**changes))
    assert registry.list() == []
    assert "ambiguous options path" in registry.delisted[str(tmp_path / "task.yaml")]


def test_derive_options_paths_takes_the_process_class_and_roles():
    manifest = TaskManifest.model_validate(_data())
    process = _compile().process_class()
    assert derive_options_paths(process, manifest.code_roles) == {"pw": ("pw",)}


# ---- the input model --------------------------------------------------------------------------


def test_the_input_model_is_strict_and_built_from_the_manifest():
    model = _compile().input_model
    assert set(model.model_json_schema()["properties"]) == {"structure", "mpi_procs", "omp_threads"}
    assert model(structure={"mp_id": "mp-1"}).mpi_procs is None
    with pytest.raises(ValidationError):
        model(structure={"mp_id": "mp-1"}, extra=1)
    with pytest.raises(ValidationError):
        model(mpi_procs=2)  # the structure is required
    with pytest.raises(ValidationError):
        model(structure={"mp_id": "mp-1"}, mpi_procs=0)


def test_the_input_model_types_bounds_choices_and_defaults():
    model = _compile(
        inputs={
            "count": {"type": "int", "ge": 1, "le": 3, "default": 2},
            "ratio": {"type": "float", "gt": 0, "lt": 1, "optional": True},
            "mode": {"type": "str", "choices": ["a", "b"], "default": "a"},
            "flag": {"type": "bool", "optional": True},
            "name": {"type": "str"},
        }
    ).input_model
    ok = {"structure": {"mp_id": "mp-1"}, "name": "n"}

    assert model(**ok).count == 2
    assert model(**ok).mode == "a"
    assert model(**ok).ratio is None
    for bad in ({"count": 0}, {"count": 4}, {"ratio": 1.0}, {"ratio": 0}, {"mode": "c"}):
        with pytest.raises(ValidationError):
            model(**ok, **bad)
    with pytest.raises(ValidationError):
        model(structure={"mp_id": "mp-1"})  # name is required
    mode = model.model_fields["mode"].annotation
    assert Literal["a", "b"] == mode


def test_structure_and_reference_fields_take_the_kernel_types():
    model = _compile().input_model
    assert isinstance(model(structure={"step": 0, "output": "out"}).structure, StepRef)

    chir = _compile(CHIR).input_model
    assert isinstance(chir(xas_data={"uuid": "u"}).xas_data, NodeRef)
    assert isinstance(chir(xas_data={"step": 1, "output": "o"}).xas_data, StepRef)
    with pytest.raises(ValidationError):
        chir()


def test_a_supercell_field_is_a_triple_of_repeats():
    task = _compile(supercell_field="supercell")
    inputs = task.input_model(structure={"mp_id": "mp-1"})
    assert task.supercell_field == "supercell"
    assert inputs.supercell == (1, 1, 1)


# ---- the compiled class -----------------------------------------------------------------------


def test_compile_populates_the_task_declarations():
    task = _compile()
    assert issubclass(task, WorkChainTask)
    assert (task.id, task.version, task.targets) == ("dft.scf.v1", 1, ("local",))
    assert task.code_roles == ("pw",)
    assert task.optional_code_roles == ()
    assert task.quantities == ("natoms", "calcjobs")
    assert task.units == {"total_energy": "eV", "fermi_energy": "eV"}
    assert task.headlines["total_energy"] == "output_parameters.energy"
    assert task.pinned["pw.parameters"][0] == "CONTROL.etot_conv_thr"
    assert task.pins["pinned_inputs"]["pw.parameters"][0] == "CONTROL.etot_conv_thr"
    assert task.is_available() is True
    assert task.process_class().__name__ == "PwBaseWorkChain"
    assert task._manifest.code_roles["pw"].arg == "code"


def _step(structure: ResolvedStructure | None = None) -> StepContext:
    return StepContext(target=TargetConfig(name="local", computer="c"), structure=structure)


def test_the_default_prediction_counts_calcjobs_and_atoms():
    task = _compile()()
    inputs = task.input_model(structure={"mp_id": "mp-1"})
    resolved = ResolvedStructure(atoms=bulk("Fe", "bcc", a=2.87), source={"mp_id": "mp-1"})

    assert task.predict(inputs, _step(resolved)).quantities == {"calcjobs": 1.0, "natoms": 1.0}
    assert task.predict(inputs, _step()).quantities == {"calcjobs": 1.0}


def test_partial_exit_codes_classify_as_partial():
    task = _compile(partial_exit_codes=[410, 411])()

    def node(status, ok=False):
        return SimpleNamespace(is_finished_ok=ok, exit_status=status)

    assert task.classify(node(0, ok=True)) == "finished"
    assert task.classify(node(411)) == "partial"
    assert task.classify(node(300)) == "failed"
    assert _compile()().classify(node(410)) == "failed"


def test_scheduler_options_come_from_the_declared_inputs():
    task = _compile()()
    inputs = task.input_model(structure={"mp_id": "mp-1"}, mpi_procs=4, omp_threads=2)
    assert task.scheduler_overrides(inputs, "pw") == {"num_mpiprocs_per_machine": 4}
    assert task.omp_threads(inputs, "pw") == 2
    assert task.omp_threads(inputs, "other") is None


def test_hook_functions_are_used_where_the_module_has_them():
    task = _compile(hook="declarative_hook")()
    inputs = task.input_model(structure={"mp_id": "mp-1"})
    node = SimpleNamespace(is_finished_ok=True, exit_status=0)

    assert task.predict(inputs, _step()).quantities == {"calcjobs": 7.0}
    assert task.classify(node) == "partial"
    assert task.envelope_warnings(node) == ["dft.scf.v1 hooked"]
    assert task.envelope_extra(node) == {}  # not in the module: the default


def test_a_hook_module_that_cannot_be_imported_delists_the_task(tmp_path):
    registry = _load(tmp_path, _data(hook="no_such_hook_module"))
    assert "ModuleNotFoundError" in registry.delisted[str(tmp_path / "task.yaml")]


def test_the_direct_builder_sets_scalar_ports_and_records_them(aiida_profile):
    task = _compile(
        CHIR,
        inputs={
            "keep": {"type": "bool", "port": "clean_workdir"},
        },
        ref_fields={},
        ref_descriptions={},
        quantities=["calcjobs"],
        process="quantumespresso.pw.base",
        hook=None,
    )()
    ctx = BuildContext(target=_step().target)
    builder = task.make_builder(task.input_model(keep=True), ctx)

    assert builder.clean_workdir.value is True
    assert ctx.provenance == {"protocol": None, "overrides": {"clean_workdir": True}}


# ---- loading through the registry -------------------------------------------------------------


def test_the_pilot_tasks_load_from_the_packaged_manifests():
    registry = Registry()
    assert registry.delisted == {}
    for task_id in ("dft.scf.v1", "exafs.chir.v1"):
        assert isinstance(registry.get(task_id, 1), DeclarativeWorkChainTask)
    assert registry.distribution(registry.get("dft.scf.v1", 1))[0] == "aiida-quantumespresso"
    assert registry.distribution(registry.get("exafs.chir.v1", 1))[0] == "aiida-feff"


def test_the_distribution_is_the_plugin_that_provides_the_process(tmp_path):
    registry = _load(tmp_path, _data(CHIR))
    (task,) = registry.list()
    assert registry.distribution(task)[0] == "aiida-feff"


def test_a_missing_process_plugin_is_skipped_not_delisted(tmp_path):
    registry = _load(tmp_path, _data(process="no.such.workchain"))
    assert registry.list() == []
    assert registry.delisted == {}
    assert "no.such.workchain" in registry.skipped[str(tmp_path / "task.yaml")]
    assert "aiida.workflows" in registry.skipped[str(tmp_path / "task.yaml")]


def test_an_invalid_manifest_is_delisted(tmp_path):
    (tmp_path / "bad.yaml").write_text("id: [unclosed\n")
    (tmp_path / "list.yaml").write_text("- 1\n")
    _write(tmp_path, "schema.yaml", _data(surprise=True))
    registry = Registry(entries=[], tasks_dir=tmp_path)
    assert registry.list() == []
    assert registry.skipped == {}
    assert len(registry.delisted) == 3


def test_a_manifest_and_an_entry_point_claiming_one_key_are_both_delisted(tmp_path):
    from aiida_tasks.tasks.exafs_chir import ExafsChirTask

    path = _write(tmp_path, "chir.yaml", _data(CHIR))
    registry = Registry(entries=[_Entry("ep", ExafsChirTask)], manifests=[path])

    assert registry.list() == []
    assert set(registry.delisted) == {"ep", str(path)}


def test_two_manifests_claiming_one_key_are_both_delisted(tmp_path):
    first = _write(tmp_path, "a.yaml", _data())
    second = _write(tmp_path, "b.yaml", _data())
    registry = Registry(entries=[], manifests=[first, second])
    assert registry.list() == []
    assert set(registry.delisted) == {str(first), str(second)}


def test_entries_given_leave_the_packaged_manifests_out():
    assert Registry(entries=[]).list() == []
    assert {t.id for t in Registry().list()} >= {"dft.scf.v1", "exafs.chir.v1"}


def test_tasks_dir_manifests_load_beside_the_given_entries(tmp_path):
    _write(tmp_path, "mine.yaml", _data(id="mine.scf.v1"))
    (tmp_path / "notes.txt").write_text("ignored")
    registry = Registry(entries=[], tasks_dir=tmp_path)
    assert [task.id for task in registry.list()] == ["mine.scf.v1"]


def test_a_tasks_dir_that_is_not_a_directory_loads_nothing(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        registry = Registry(entries=[], tasks_dir=tmp_path / "missing")
    assert registry.list() == []
    assert "not a directory" in caplog.text


def test_settings_read_the_tasks_dir(tmp_path):
    base = (
        "profile: p\nworkspace: w\nplan_db: a.sqlite\npolicy_path: p.yaml\n"
        f"agent_token_file: t\napprover_token_sha256: {'a' * 64}\n"
    )
    config = tmp_path / "config.yaml"
    config.write_text(base)
    assert load_settings(config).tasks_dir is None

    config.write_text(base + "tasks_dir: ~/manifests\n")
    settings = load_settings(config)
    assert settings.tasks_dir is not None
    assert "~" not in str(settings.tasks_dir)
    assert settings.tasks_dir.name == "manifests"


# ---- the fingerprint --------------------------------------------------------------------------


def _fingerprint(tmp_path, data):
    registry = _load(tmp_path, data)
    (task,) = registry.list()
    return registry.fingerprint(task)


def test_documentation_and_role_plugin_edits_keep_the_fingerprint(tmp_path):
    base = _fingerprint(tmp_path, _data())
    edited = _data(usage="Other words.", examples=[{"task_id": "x", "version": 1, "inputs": {}}])
    assert _fingerprint(tmp_path, edited) == base
    assert _fingerprint(tmp_path, _data(description="Another description.")) == base
    role_plugin_edited = _data()
    role_plugin_edited["code_roles"]["pw"]["plugin"] = "quantumespresso.*"
    assert _fingerprint(tmp_path, role_plugin_edited) == base


@pytest.mark.parametrize(
    "changes",
    [
        {"pins": {"protocol": "balanced", "pseudo_family": "other"}},
        {"pinned": {"pw.parameters": ["CONTROL.etot_conv_thr"]}},
        {"targets": ["local", "scarf"]},
        {"inputs": {"mpi_procs": {"type": "int", "optional": True, "ge": 2}}},
        {"inputs": {}},
        {"output_types": {"extra": "Dict"}},
        {"protocol": "fast"},
        {"builder": "direct", "protocol": None},
        {"partial_exit_codes": [410]},
        {"hook": None},
        {"hook": "declarative_hook"},
        {"calcjobs_default": 2},
        {
            "headlines": {
                "total_energy": {"path": "output_parameters.energy_total", "unit": "eV"},
                "fermi_energy": {"path": "output_parameters.fermi_energy", "unit": "eV"},
            }
        },
        {
            "inputs": {
                "mpi_procs": {
                    "type": "int",
                    "optional": True,
                    "ge": 1,
                    "scheduler_override": {"role": "pw", "option": "num_machines"},
                },
                "omp_threads": {
                    "type": "int",
                    "optional": True,
                    "ge": 1,
                    "omp_threads_role": "pw",
                },
            }
        },
    ],
)
def test_declaration_edits_change_the_fingerprint(tmp_path, changes):
    assert _fingerprint(tmp_path, _data(**changes)) != _fingerprint(tmp_path, _data())


def test_direct_builder_port_routing_edits_change_the_fingerprint(tmp_path):
    base = _data(
        CHIR,
        inputs={"x": {"type": "int", "optional": True, "port": "a"}},
        hook=None,
    )
    other_port = _data(
        CHIR,
        inputs={"x": {"type": "int", "optional": True, "port": "b"}},
        hook=None,
    )
    as_dict_port = _data(
        CHIR,
        inputs={"x": {"type": "int", "optional": True, "dict_port": "ft_params"}},
        hook=None,
    )
    fp_base = _fingerprint(tmp_path, base)
    assert _fingerprint(tmp_path, other_port) != fp_base
    assert _fingerprint(tmp_path, as_dict_port) != fp_base


def test_hook_distribution_version_feeds_the_fingerprint(tmp_path, monkeypatch):
    import importlib.metadata

    base = _fingerprint(tmp_path, _data())
    real_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "9.9.9" if name == "aiida-tasks" else real_version(name),
    )
    assert _fingerprint(tmp_path, _data()) != base


def test_compiling_a_hooked_manifest_imports_the_hook_without_double_compiling(monkeypatch):
    import sys

    from aiida_tasks.tasks import declarative

    calls = 0
    real_compile = declarative.compile_manifest

    def counting_compile(manifest):
        nonlocal calls
        calls += 1
        return real_compile(manifest)

    monkeypatch.delitem(sys.modules, "aiida_tasks.tasks.dft_scf", raising=False)
    monkeypatch.setattr(declarative, "compile_manifest", counting_compile)
    cls = load_declarative_task(DFT)
    assert calls == 1
    assert hasattr(cls._hook, "envelope_extra")


def test_the_loaded_fingerprint_is_stable():
    first, second = Registry(), Registry()
    assert first.taskset_hash == second.taskset_hash


# ---- the pilot manifests agree with the code they replaced ------------------------------------


def test_dft_scf_pins_match_the_shared_qe_constants():
    task = load_declarative_task(DFT)
    assert task.pins["pseudo_family"] == qe_common.PSEUDO_FAMILY
    assert task.pinned == {"pw.parameters": qe_common.PW_BASE_PINS}
    assert task.code_roles == (qe_common.PW_ROLE,)


def test_exafs_chir_bounds_match_the_plugin_constants():
    model = load_declarative_task(CHIR).input_model
    fields = model.model_fields
    kweight = {type(m).__name__: m for m in fields["kweight"].metadata}
    assert (kweight["Ge"].ge, kweight["Le"].le) == KWEIGHT_RANGE
    assert {type(m).__name__: m for m in fields["rmax"].metadata}["Le"].le == RMAX_MAX
    window = next(a for a in get_args(fields["window"].annotation) if a is not type(None))
    assert get_args(window) == FT_WINDOWS


def test_chir_manifest_schema_is_json_clean():
    task = load_declarative_task(CHIR)
    json.dumps(task.input_model.model_json_schema(), allow_nan=False)
    assert task.output_types == {"chir": "ArrayData"}
    assert task.code_roles == ()
    assert task.options_paths == {}
