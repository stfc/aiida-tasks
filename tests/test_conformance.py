"""Conformance suite: every task loaded from the `aiida_tasks.tasks` entry points and the packaged
YAML manifests meets the `Task` contract. A new task is covered by adding its entry point or
manifest; the only per-task data is `CASES`, which says what structure, upstream shapes and stored
nodes to run its examples against."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any

import numpy as np
import pytest
import yaml
from aiida import orm
from ase import Atoms
from ase.build import bulk
from task_fixtures import bcc_trajectory, ensemble_archive, spectrum_file, sssp_family

from aiida_tasks.compute import PRESET_PATH
from aiida_tasks.config import TargetConfig, load_settings
from aiida_tasks.models import Issue, StepRef
from aiida_tasks.planning import _data_class
from aiida_tasks.policy import Policy
from aiida_tasks.registry import ENTRY_POINT_GROUP, PACKAGED_MANIFESTS_DIR, Registry
from aiida_tasks.resolved import ResolvedStructure
from aiida_tasks.structure import to_structure_data
from aiida_tasks.targets import role_issues
from aiida_tasks.task import (
    BuildContext,
    PredictedStructure,
    Prediction,
    StepContext,
    Task,
)
from aiida_tasks.tasks.declarative import read_manifest
from aiida_tasks.tasks.workchain import WorkChainTask

PRESETS = PRESET_PATH.parent
RESOURCES = {"num_machines": 1, "num_mpiprocs_per_machine": 1}
TRAJ_FRAMES = 101  # the examples ask for frames up to index 100
TRAJ_REPS = 2


def _silicon() -> Atoms:
    return bulk("Si", "diamond", a=5.43)


def _xas() -> orm.Node:
    from aiida_feff.data.xasdata import XasData

    k = np.arange(0.05, 16.0, 0.05)
    node = XasData()
    node.set_chi(k, np.sin(2.0 * k))
    return node.store()


@dataclass
class Case:
    """What a task's examples run against.

    atoms: the structure of its structure field. refs: stored nodes for its `ref_fields`.
    upstream_shapes: shapes an earlier step predicts, by output port, for a StepRef input.
    fixtures: names of pytest fixtures that set up the database it needs (see below).
    """

    atoms: Callable[[], Atoms] | None = None
    refs: dict[str, Callable[[], orm.Node]] = field(default_factory=dict)
    upstream_shapes: dict[str, dict[str, Any]] = field(default_factory=dict)
    fixtures: tuple[str, ...] = ()


CASES: dict[str, Case] = {
    "mlip.md.v1": Case(atoms=_silicon, fixtures=("dummy_model",)),
    "mlip.singlepoint.v1": Case(atoms=_silicon, fixtures=("dummy_model",)),
    "mlip.relax.v1": Case(atoms=_silicon, fixtures=("dummy_model",)),
    "dft.scf.v1": Case(atoms=_silicon, fixtures=("sssp",)),
    "dft.relax.v1": Case(atoms=_silicon, fixtures=("sssp",)),
    "dft.bands.v1": Case(atoms=_silicon, fixtures=("sssp",)),
    "exafs.chir.v1": Case(refs={"xas_data": _xas}),
    "exafs.compare.v1": Case(
        refs={
            "archive": ensemble_archive,
            "experiment": _xas,
            "experiment_file": spectrum_file,
        },
    ),
    "exafs.ensemble.v1": Case(
        refs={"trajectory": lambda: bcc_trajectory(reps=TRAJ_REPS, n_frames=TRAJ_FRAMES)},
        upstream_shapes={
            "traj_output": {
                "n_frames": TRAJ_FRAMES,
                "symbols": ["Fe"] * (2 * TRAJ_REPS**3),
                "periodic": True,
            }
        },
    ),
}


def _case(task: Task) -> Case:
    if task.id in CASES:
        return CASES[task.id]
    if task.ref_fields:
        pytest.fail(f"{task.id} has ref_fields: add a CASES entry that stores a node for each")
    return Case(atoms=_silicon if task.structure_field else None)


def _key(task: Task) -> str:
    return f"{task.id}@{task.version}"


REGISTRY = Registry()
LOADED = REGISTRY.list()
EXAMPLES = [
    pytest.param(task, index, id=f"{_key(task)}[{index}]")
    for task in LOADED
    for index in range(len(task.examples))
]


def tasks(function):
    return pytest.mark.parametrize("task", LOADED, ids=_key)(function)


def examples(function):
    return pytest.mark.parametrize("task,index", EXAMPLES)(function)


@pytest.fixture
def sssp(aiida_profile_clean):
    return sssp_family({"Si": 4.0})


# ---- registration and declarations --------------------------------------------------------


def test_every_entry_point_loads_and_is_named_by_its_task_id():
    assert REGISTRY.delisted == {}
    skipped = set(REGISTRY.skipped)
    registered = {ep.name for ep in entry_points(group=ENTRY_POINT_GROUP)} - skipped
    packaged = {
        read_manifest(path).id
        for path in PACKAGED_MANIFESTS_DIR.glob("*.yaml")
        if str(path) not in skipped
    }
    assert registered | packaged == {task.id for task in LOADED}
    assert {"dft.scf.v1", "exafs.chir.v1"} <= packaged


@tasks
def test_identity_is_declared(task):
    assert task.id.strip() and task.description.strip()
    assert isinstance(task.version, int) and task.version >= 1
    assert task.targets, "a task runs on at least one target"


@tasks
def test_calcjobs_is_a_declared_quantity(task):
    assert "calcjobs" in task.quantities


def _port(outputs: Any, name: str) -> Any:
    """The output port a declared name refers to: a flat link label (`averaged_xas__all`) names a
    port inside a namespace, which must then accept any key (be dynamic)."""
    if name in outputs:
        return outputs[name]
    namespace, _, key = name.partition("__")
    if key and namespace in outputs and getattr(outputs[namespace], "dynamic", False):
        return outputs[namespace]
    return None


def _port_types(port: Any) -> tuple[type, ...]:
    valid = getattr(port, "valid_type", None)
    if valid is None:
        return ()
    return tuple(valid) if isinstance(valid, tuple | list) else (valid,)


@tasks
def test_output_types_name_ports_the_process_has(task, aiida_profile):
    outputs = task.process_class().spec().outputs
    for port_name, type_name in task.output_types.items():
        declared = _data_class(type_name)
        assert declared is not None, f"{port_name}: {type_name} is not an installed data class"
        port = _port(outputs, port_name)
        if port is None:
            assert outputs.dynamic, f"{task.id} declares output {port_name!r} the process lacks"
            continue
        accepted = _port_types(port)
        assert accepted, f"{port_name} has no valid_type to compare with {type_name}"
        # A port may hold a subclass of the declared type, or the declaration a subclass of it.
        assert any(issubclass(have, declared) or issubclass(declared, have) for have in accepted), (
            f"{port_name}: {type_name} does not fit the port's {[t.__name__ for t in accepted]}"
        )


@tasks
def test_optional_roles_are_code_roles(task):
    assert set(task.optional_code_roles) <= set(task.code_roles)


@tasks
def test_declared_fields_are_input_fields(task):
    fields = set(task.input_model.model_fields)
    named = {
        "structure_field": [task.structure_field],
        "supercell_field": [task.supercell_field],
        "ref_fields": list(task.ref_fields),
        "allowlisted_fields": list(task.allowlisted_fields),
    }
    for declaration, names in named.items():
        missing = {name for name in names if name is not None} - fields
        assert not missing, f"{declaration} names {sorted(missing)}, not fields of the input model"


@tasks
def test_units_match_the_headlines_a_task_declares(task):
    assert all(isinstance(key, str) and isinstance(unit, str) for key, unit in task.units.items())
    if isinstance(task, WorkChainTask):
        assert set(task.units) == set(task.headlines)


@tasks
def test_fingerprint_inputs_are_plain_json_and_the_fingerprint_is_stable(task):
    for declaration in (task.pins, task.output_types, task.input_model.model_json_schema()):
        json.dumps(declaration, allow_nan=False)
    again = Registry()
    assert again.fingerprint(again.get(task.id, task.version)) == REGISTRY.fingerprint(task)
    assert again.taskset_hash == REGISTRY.taskset_hash


# ---- running the examples -----------------------------------------------------------------


def _target(labels: dict[str, str] | None = None) -> TargetConfig:
    return TargetConfig(
        name="local",
        computer="localhost",
        codes=labels or {},
        resources={"default": dict(RESOURCES)},
    )


def _activate(request, case: Case) -> None:
    for name in case.fixtures:
        request.getfixturevalue(name)


def _inputs(task: Task, index: int, stored: dict[str, orm.Node], structure_uuid: str | None):
    """The example's inputs as a model. Placeholder uuids are replaced by the stored fixtures."""
    data = json.loads(json.dumps(task.examples[index]["inputs"]))
    for name, node in stored.items():
        if isinstance(data.get(name), dict) and "uuid" in data[name]:
            data[name] = {"uuid": node.uuid}
    name = task.structure_field
    if name and isinstance(data.get(name), dict) and "uuid" in data[name] and structure_uuid:
        data[name] = {"uuid": structure_uuid}
    return task.input_model.model_validate(data)


def _upstream(model: Any, case: Case, atoms: Atoms | None) -> dict[int, Prediction]:
    structure = None
    if atoms is not None:
        structure = PredictedStructure(
            natoms=len(atoms),
            cell=[[float(x) for x in row] for row in atoms.cell[:]],
            symbols=atoms.get_chemical_symbols(),
        )
    return {
        value.step: Prediction(shapes=dict(case.upstream_shapes), structure=structure)
        for value in vars(model).values()
        if isinstance(value, StepRef)
    }


def _step_context(task: Task, model: Any, case: Case, target: TargetConfig) -> StepContext:
    atoms = case.atoms() if case.atoms else None
    chained = isinstance(getattr(model, task.structure_field or "", None), StepRef)
    resolved = None
    if atoms is not None and not chained:
        resolved = ResolvedStructure(atoms=atoms, source={"mp_id": "mp-1"})
    return StepContext(target=target, structure=resolved, upstream=_upstream(model, case, atoms))


def _stored_refs(case: Case) -> dict[str, orm.Node]:
    return {name: make() for name, make in case.refs.items()}


@examples
def test_examples_pass_validation(task, index, request, aiida_profile_clean):
    case = _case(task)
    _activate(request, case)
    model = _inputs(task, index, _stored_refs(case), None)

    issues = task.validate_inputs(model, _step_context(task, model, case, _target()))

    assert [i for i in issues if i.severity == "error"] == []


@examples
def test_predict_reports_calcjobs_within_the_declared_quantities(
    task, index, request, aiida_profile_clean
):
    case = _case(task)
    _activate(request, case)
    model = _inputs(task, index, _stored_refs(case), None)

    prediction = task.predict(model, _step_context(task, model, case, _target()))

    assert isinstance(prediction, Prediction)
    assert set(prediction.quantities) <= set(task.quantities)
    # A task with no code role runs in the daemon and launches no CalcJob.
    assert prediction.quantities["calcjobs"] >= (1 if task.code_roles else 0)


def _stub_codes(task: Task, computer: orm.Computer) -> dict[str, orm.InstalledCode]:
    """One stored code per role, with the default plugin the packaged preset gives that role."""
    presets = yaml.safe_load((PRESETS / "compute.yaml").read_text())["codes"]
    codes = {}
    for role in task.code_roles:
        preset = presets.get(f"{role}@localhost")
        assert preset is not None, f"compute.yaml has no `{role}@localhost` code for {task.id}"
        codes[role] = orm.InstalledCode(
            label=f"{role}-stub",
            computer=computer,
            filepath_executable="/bin/true",
            default_calc_job_plugin=preset.get("default_calc_job_plugin"),
        ).store()
    return codes


def _namespace(builder: Any, path: str) -> Any:
    node = builder
    for part in filter(None, path.split(".")):
        node = node[part]
    return node


@examples
def test_build_gives_a_builder_that_validates(
    task, index, request, aiida_profile_clean, bare_localhost
):
    case = _case(task)
    _activate(request, case)
    stored = _stored_refs(case)
    structure = (
        to_structure_data(ResolvedStructure(atoms=case.atoms(), source={"mp_id": "mp-1"})).store()
        if case.atoms
        else None
    )
    model = _inputs(task, index, stored, structure.uuid if structure else None)
    codes = _stub_codes(task, bare_localhost)
    target = _target({role: f"{role}-stub@localhost" for role in codes})

    variants = [codes]
    if task.optional_code_roles:
        variants.append({r: c for r, c in codes.items() if r not in task.optional_code_roles})
    for variant in variants:
        ctx = BuildContext(target=target, structure=structure, codes=variant, refs=stored)
        builder = task.build_inputs(model, ctx)

        assert task.process_class().spec().inputs.validate(builder._inputs(prune=True)) is None
        if isinstance(task, WorkChainTask):
            for role, paths in task.options_paths.items():
                if role not in variant:
                    continue
                for path in paths:
                    where = f"{path}.metadata.options" if path else "metadata.options"
                    resources = dict(_namespace(builder, where)["resources"])
                    # A step may override the machine and MPI counts, never drop the target's.
                    assert resources.get("num_machines") == 1, f"{role} at {path!r}: {resources}"


@tasks
def test_preflight_returns_issues_without_raising(
    task, request, aiida_profile_clean, bare_localhost
):
    case = _case(task)
    _activate(request, case)
    codes = _stub_codes(task, bare_localhost)
    mapped = _target({role: f"{role}-stub@localhost" for role in codes})

    for target in (mapped, _target()):
        issues = task.preflight(target)
        assert isinstance(issues, list)
        assert all(isinstance(issue, Issue) for issue in issues)


# ---- the packaged example configuration ---------------------------------------------------


def test_the_example_policy_matches_the_loaded_tasks():
    policy = Policy.load(PRESETS / "policy.example.yaml")
    assert policy.problems(REGISTRY) == []


@tasks
def test_the_example_config_maps_every_role_on_the_targets_the_policy_allows(task):
    policy = Policy.load(PRESETS / "policy.example.yaml")
    settings = load_settings(PRESETS / "config.example.yaml")
    compute_codes = yaml.safe_load((PRESETS / "compute.yaml").read_text())["codes"]
    for name in policy.entry(task.id, task.version).targets:
        target = settings.targets[name]
        assert role_issues(task, target) == []
        for label in target.codes.values():
            assert label in compute_codes, f"{label} is not defined in compute.yaml"
