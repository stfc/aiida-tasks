"""Stub tasks, a fake execution and helpers for the kernel tests (sqlite profile, no broker).

The stubs implement the `Task` contract of `aiida_tasks.task` with trivial physics. They exist to
exercise planning, lifecycle and approval. Build a service with `build_harness`.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from aiida import orm
from aiida.common.exceptions import NotExistent
from aiida.common.links import LinkType
from aiida.engine import ProcessState, WorkChain
from aiida.orm import CalcJobNode
from ase.build import bulk

from aiida_tasks.api import AiidaTasks
from aiida_tasks.auth import hash_token
from aiida_tasks.config import Settings
from aiida_tasks.execution import Execution
from aiida_tasks.investigations import create as create_investigation
from aiida_tasks.investigations import get_group
from aiida_tasks.models import (
    CheckResponse,
    Envelope,
    InvestigationSpec,
    Issue,
    Model,
    NodeRef,
    StepRef,
    StructureInput,
    TaskError,
)
from aiida_tasks.plans import PlanRecord, PlanStore
from aiida_tasks.policy import Policy
from aiida_tasks.registry import Registry, ViewRegistry
from aiida_tasks.resolved import Derivation
from aiida_tasks.results import Results
from aiida_tasks.status import derive_status
from aiida_tasks.targets import metadata_options
from aiida_tasks.task import (
    BuildContext,
    PredictedStructure,
    Prediction,
    StepContext,
    Task,
)
from aiida_tasks.worker import AiiDAWorker

INVESTIGATION = "test-investigation"

PARTIAL_EXIT = 301


class NoopWorkChain(WorkChain):
    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("value", valid_type=orm.Int)
        spec.output("result", valid_type=orm.Int)
        spec.outline(cls.finish)

    def finish(self):
        self.out("result", orm.Int(self.inputs.value.value + 1).store())


def stub_flags(node) -> dict[str, bool | None]:
    if not node.is_terminated:
        return {"completed": None, "value_ok": None}
    return {
        "completed": bool(node.is_finished),
        "value_ok": bool(node.base.extras.get("flag_ok", True)),
    }


def stub_envelope(task: Task, node) -> Envelope:
    return Envelope(
        task_id=task.id,
        task_version=task.version,
        uuid=node.uuid,
        pk=node.pk,
        status=derive_status(node),
        exit={"code": node.exit_status, "message": node.exit_message},
        flags=task.flags(node),
        outputs={link.link_label: link.node.uuid for link in node.base.links.get_outgoing().all()},
        headline={
            "n": {
                "value": 1,
                "unit": "1",
                "cite": f"{task.id} [[aiida:{node.uuid}]] (pk={node.pk})",
            }
        },
    )


class StubTask(Task):
    """Shared behaviour: a WorkChain process, exit-code classification, and the flags above.

    Subclasses declare the contract and implement `predict`.
    """

    @classmethod
    def process_class(cls) -> type:
        return NoopWorkChain

    def validate_inputs(self, inputs, ctx: StepContext) -> list[Issue]:
        return []

    def build_inputs(self, inputs, ctx: BuildContext) -> Any:
        builder = NoopWorkChain.get_builder()
        builder.value = orm.Int(1)
        return builder

    def classify(self, node) -> str:
        return "finished" if node.exit_status == 0 else "failed"

    def summarise(self, node) -> Envelope:
        return stub_envelope(self, node)

    def flags(self, node) -> dict[str, bool | None]:
        return stub_flags(node)


class StructureInputs(Model):
    structure: StructureInput
    supercell: tuple[int, int, int] = (1, 1, 1)


def structure_prediction(structure) -> Prediction:
    atoms = structure.atoms
    return Prediction(
        quantities={"natoms": float(len(atoms)), "calcjobs": 1.0},
        structure=PredictedStructure(
            natoms=len(atoms),
            cell=[[float(x) for x in row] for row in atoms.cell[:]],
            symbols=atoms.get_chemical_symbols(),
        ),
    )


class StructureProducer(StubTask):
    """Stands in for a relaxation: takes a structure and outputs it as StructureData."""

    id: ClassVar[str] = "stub.structure.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = "Relax a structure (stub); outputs a StructureData."
    targets: ClassVar[tuple[str, ...]] = ("local",)
    input_model: ClassVar[type[Model]] = StructureInputs
    structure_field: ClassVar[str | None] = "structure"
    supercell_field: ClassVar[str | None] = "supercell"
    output_types: ClassVar[dict[str, str]] = {"structure": "StructureData", "result": "Int"}
    quantities: ClassVar[tuple[str, ...]] = ("natoms", "calcjobs")

    def predict(self, inputs, ctx: StepContext) -> Prediction:
        if ctx.structure is None:
            return Prediction(quantities={"calcjobs": 1.0})
        return structure_prediction(ctx.structure)

    def build_inputs(self, inputs, ctx: BuildContext) -> Any:
        return {"structure": ctx.structure}


class StructureConsumer(StubTask):
    """Stands in for a property calculation on a structure, possibly from an earlier step."""

    id: ClassVar[str] = "stub.consume.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = "Use a structure (stub); outputs an Int."
    targets: ClassVar[tuple[str, ...]] = ("local",)
    input_model: ClassVar[type[Model]] = StructureInputs
    structure_field: ClassVar[str | None] = "structure"
    supercell_field: ClassVar[str | None] = "supercell"
    output_types: ClassVar[dict[str, str]] = {"result": "Int"}
    quantities: ClassVar[tuple[str, ...]] = ("natoms", "calcjobs")

    def predict(self, inputs, ctx: StepContext) -> Prediction:
        if ctx.structure is not None:
            return Prediction(
                quantities={"natoms": float(len(ctx.structure.atoms)), "calcjobs": 1.0}
            )
        upstream = ctx.upstream.get(inputs.structure.step)
        if upstream is None or upstream.structure is None:
            return Prediction(quantities={"calcjobs": 1.0})
        derived = self.derive_prediction(upstream.structure, inputs)
        if derived is None:
            return Prediction(quantities={"calcjobs": 1.0})
        return Prediction(quantities={"natoms": float(derived.natoms), "calcjobs": 1.0})

    def build_inputs(self, inputs, ctx: BuildContext) -> Any:
        return {"structure": ctx.structure}


class ScaleInputs(Model):
    structure: StructureInput
    volume_factor: float = 1.0


class VolumeScaler(StructureProducer):
    """Derives a structure by scaling its cell volume, with ASE alone and no supercell. It
    overrides `derive_structure` and `derive_prediction` to show a non-supercell derivation."""

    id: ClassVar[str] = "stub.scale.v1"
    description: ClassVar[str] = "Scale the cell volume of a structure (stub)."
    input_model: ClassVar[type[Model]] = ScaleInputs
    supercell_field: ClassVar[str | None] = None

    def derive_structure(self, atoms, inputs):
        factor = inputs.volume_factor ** (1 / 3)
        scaled = atoms.copy()
        scaled.set_cell(atoms.cell[:] * factor, scale_atoms=True)
        return Derivation(scaled, "scale_volume", {"volume_factor": inputs.volume_factor})

    def derive_prediction(self, predicted, inputs):
        factor = inputs.volume_factor ** (1 / 3)
        cell = None if predicted.cell is None else [[x * factor for x in r] for r in predicted.cell]
        return replace(predicted, cell=cell)


class NoopInputs(Model):
    value: int = 1
    reference: StepRef | NodeRef | None = None


class NoopTask(StubTask):
    """Adds one, as a real WorkChain for the submit path. Outputs an Int."""

    id: ClassVar[str] = "stub.noop.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = "Adds one; a real WorkChain for the submit path."
    targets: ClassVar[tuple[str, ...]] = ("local",)
    input_model: ClassVar[type[Model]] = NoopInputs
    ref_fields: ClassVar[dict[str, str]] = {"reference": "Int"}
    output_types: ClassVar[dict[str, str]] = {"result": "Int"}
    quantities: ClassVar[tuple[str, ...]] = ("calcjobs",)

    def predict(self, inputs, ctx: StepContext) -> Prediction:
        return Prediction(quantities={"calcjobs": 1.0})

    def build_inputs(self, inputs, ctx: BuildContext) -> Any:
        builder = NoopWorkChain.get_builder()
        builder.value = orm.Int(inputs.value)
        return builder


class OptionsTask(NoopTask):
    """A noop with scheduler options for the `janus` role, from the target config: the wallclock
    is `value` minutes, so the step's inputs reach its options."""

    id: ClassVar[str] = "stub.options.v1"
    description: ClassVar[str] = "Adds one, with scheduler options (stub)."

    def scheduler_options(self, inputs, target) -> dict[str, dict[str, Any]]:
        return {"janus": metadata_options(target, "janus", max_wallclock_seconds=inputs.value * 60)}


class FlagsInputs(Model):
    value: int = 1
    model: str = "model-a"


class FlagsTask(StubTask):
    """An allowlisted model, a warning for large values, and a partial-success exit (301)."""

    id: ClassVar[str] = "stub.flags.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = "Counts steps with an allowlisted model (stub)."
    targets: ClassVar[tuple[str, ...]] = ("local",)
    input_model: ClassVar[type[Model]] = FlagsInputs
    allowlisted_fields: ClassVar[dict[str, str]] = {"model": "model"}
    output_types: ClassVar[dict[str, str]] = {"result": "Int"}
    quantities: ClassVar[tuple[str, ...]] = ("steps", "calcjobs")

    def validate_inputs(self, inputs, ctx: StepContext) -> list[Issue]:
        if inputs.value > 10:
            return [
                Issue(
                    code="value_large",
                    message="value is above 10",
                    field="value",
                    severity="warning",
                )
            ]
        return []

    def predict(self, inputs, ctx: StepContext) -> Prediction:
        return Prediction(quantities={"steps": float(inputs.value), "calcjobs": 1.0})

    def classify(self, node) -> str:
        return "partial" if node.exit_status == PARTIAL_EXIT else super().classify(node)


class GatedInputs(Model):
    value: int = 1


class GatedTask(StubTask):
    """Needs a janus code on each target, and fails its preflight everywhere."""

    id: ClassVar[str] = "stub.gated.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = "Needs a janus code and fails its preflight (stub)."
    targets: ClassVar[tuple[str, ...]] = ("local", "scarf")
    code_roles: ClassVar[tuple[str, ...]] = ("janus",)
    input_model: ClassVar[type[Model]] = GatedInputs
    output_types: ClassVar[dict[str, str]] = {"result": "Int"}
    preflight_calls: ClassVar[list[str]] = []
    quantities: ClassVar[tuple[str, ...]] = ("calcjobs",)

    def preflight(self, target) -> list[Issue]:
        GatedTask.preflight_calls.append(target.name)
        return [
            Issue(
                code="janus_unavailable",
                message="janus 9.9 is not supported by the installed aiida-mlip",
                field="target",
                hint="rebuild the janus image",
            )
        ]

    def predict(self, inputs, ctx: StepContext) -> Prediction:
        return Prediction(quantities={"calcjobs": 1.0})


class FramesInputs(Model):
    frames: int = 2


class TrajectoryProducer(StubTask):
    """Stands in for an MD run: outputs a trajectory and predicts its frame count."""

    id: ClassVar[str] = "stub.trajectory.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = "Makes a trajectory of a given length (stub)."
    targets: ClassVar[tuple[str, ...]] = ("local",)
    input_model: ClassVar[type[Model]] = FramesInputs
    output_types: ClassVar[dict[str, str]] = {"traj_output": "TrajectoryData"}
    quantities: ClassVar[tuple[str, ...]] = ("steps", "calcjobs")

    def predict(self, inputs, ctx: StepContext) -> Prediction:
        return Prediction(
            quantities={"steps": float(inputs.frames), "calcjobs": 1.0},
            shapes={"traj_output": {"n_frames": inputs.frames}},
        )

    def observed_shapes(self, node) -> dict[str, Any]:
        if "traj_output" not in node.outputs:
            return {}
        return {
            "traj_output": {"n_frames": int(node.outputs.traj_output.get_shape("positions")[0])}
        }

    def build_inputs(self, inputs, ctx: BuildContext) -> Any:
        return {}


class TrajectoryInputs(Model):
    trajectory: StepRef | NodeRef


class TrajectoryConsumer(StubTask):
    """Stands in for one job per frame of an upstream trajectory."""

    id: ClassVar[str] = "stub.jobs.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = "One job per frame of a trajectory (stub)."
    targets: ClassVar[tuple[str, ...]] = ("local",)
    input_model: ClassVar[type[Model]] = TrajectoryInputs
    ref_fields: ClassVar[dict[str, str]] = {"trajectory": "TrajectoryData"}
    output_types: ClassVar[dict[str, str]] = {"result": "Int"}
    quantities: ClassVar[tuple[str, ...]] = ("jobs", "calcjobs")

    def predict(self, inputs, ctx: StepContext) -> Prediction:
        ref = inputs.trajectory
        upstream = ctx.upstream.get(ref.step) if isinstance(ref, StepRef) else None
        shape = upstream.shapes.get(ref.output) if upstream is not None else None
        if shape is None:
            return Prediction()
        n_frames = float(shape["n_frames"])
        return Prediction(quantities={"jobs": n_frames, "calcjobs": n_frames})

    def build_inputs(self, inputs, ctx: BuildContext) -> Any:
        return {}


TASKS = (StructureProducer, StructureConsumer, NoopTask, FlagsTask, GatedTask)

POLICY = {
    "tasks": {
        "stub.structure.v1@1": {
            "targets": ["local"],
            "default_target": "local",
            "limits": {"natoms": 200},
        },
        "stub.consume.v1@1": {
            "targets": ["local"],
            "default_target": "local",
            "limits": {"natoms": 200},
        },
        "stub.noop.v1@1": {"targets": ["local"], "default_target": "local"},
        "stub.options.v1@1": {"targets": ["local"], "default_target": "local"},
        "stub.flags.v1@1": {
            "targets": ["local"],
            "default_target": "local",
            "allow": {"model": ["model-a"]},
        },
        "stub.gated.v1@1": {"targets": ["local", "scarf"], "default_target": "local"},
    }
}


def make_policy(tasks: dict[str, Any] | None = None) -> Policy:
    return Policy.model_validate({"tasks": POLICY["tasks"] if tasks is None else tasks})


class _EntryPoint:
    """Stands in for an installed entry point: `name`, `load()` and the providing `dist`."""

    def __init__(self, cls: type, dist_version: str):
        self.name = cls.__name__
        self.dist = _Dist("stub-distribution", dist_version)
        self._cls = cls

    def load(self) -> type:
        return self._cls


class _Dist:
    def __init__(self, name: str, version: str):
        self.name = name
        self.version = version


def make_registry(*classes: type[Task], dist_version: str = "1.0") -> Registry:
    """A registry of exactly these task classes, through the entry-point seam."""
    return Registry(entries=[_EntryPoint(cls, dist_version) for cls in classes])


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "profile": "test",
        "workspace": "test-workspace",
        "plan_db": tmp_path / "plans.sqlite",
        "policy_path": tmp_path / "policy.yaml",
        "agent_token_file": tmp_path / "agent.token",
        "approver_token_sha256": hash_token("approver-secret"),
        "base_url": "http://test.invalid",
        "targets": {
            "local": {
                "computer": "localhost",
                "codes": {"janus": "janus@localhost"},
                "resources": {"default": {"num_machines": 1, "num_mpiprocs_per_machine": 1}},
                "max_concurrent": 2,
            },
            "scarf": {"computer": "scarf", "codes": {}},
        },
        "daemon_check": False,
    }
    base.update(overrides)
    return Settings(**base)


@dataclass
class Submitted:
    builder: Any
    extras: dict[str, Any]
    thread: str
    uuid: str


class FakeSubmitter:
    """Creates a waiting CalcJobNode with the extras, as the real submit does before the broker."""

    def __init__(self):
        self.calls: list[Submitted] = []

    def __call__(self, builder, extras):
        thread = threading.current_thread().name
        node = CalcJobNode()
        node.base.extras.set_many(extras)
        node.store()
        node.set_process_state(ProcessState.WAITING)
        self.calls.append(Submitted(builder, dict(extras), thread, node.uuid))
        return node


class FakeExecution:
    """Implements the `Execution` protocol without submitting anything. Records each call.

    `live` names the plans that count as having processes in flight.
    """

    def __init__(self, live: tuple[str, ...] = ()):
        self.live: set[str] = set(live)
        self.advanced: list[str] = []
        self.continued: list[tuple[str, list[str] | None]] = []
        self.continue_calls: list[tuple[str, str, str]] = []
        self.stopped: list[str] = []

    def advance(self, plan_id: str) -> None:
        self.advanced.append(plan_id)

    def observe(self, plan_id: str) -> None:
        return None

    def check(self, plan_id: str) -> CheckResponse:
        return CheckResponse(
            plan_id=plan_id, state="running", steps=[], taskset_hash="", correlation_id=""
        )

    def continue_(
        self,
        plan_id: str,
        override_flags: list[str] | None,
        approver_name: str,
        approved_via: str,
    ) -> CheckResponse:
        self.continued.append((plan_id, override_flags))
        self.continue_calls.append((plan_id, approver_name, approved_via))
        return self.check(plan_id)

    def stop(self, plan_id: str) -> CheckResponse:
        self.stopped.append(plan_id)
        return self.check(plan_id)

    def is_live(self, plan: PlanRecord) -> bool:
        return plan.plan_id in self.live

    def reconcile(self) -> dict[str, Any]:
        return {}


class FakeResults:
    """Stands in for `Results`: returns the arguments, so delegation can be checked."""

    def get_result(self, uuid: str) -> dict[str, Any]:
        return {"uuid": uuid}

    def get_view(self, uuid: str, name: str, params: dict[str, Any] | None) -> dict[str, Any]:
        return {"uuid": uuid, "view": name, "params": params}


def finish(node, *, exit_status: int = 0, flag_ok: bool = True, outputs=None) -> None:
    """Mark a stored process node finished (or failed, with a non-zero exit) and attach outputs."""
    if not flag_ok:
        node.base.extras.set("flag_ok", False)
    node.set_exit_status(exit_status)
    node.set_process_state(ProcessState.FINISHED)
    for label, data in (outputs or {}).items():
        data.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label=label)
        data.store()


def make_trajectory(n_frames: int, symbols=("Si",), periodic: bool = True) -> orm.TrajectoryData:
    n = len(symbols)
    positions = np.zeros((n_frames, n, 3))
    positions[:, 0, 0] = np.arange(n_frames) * 0.1
    cells = np.tile(np.eye(3) * 10.0, (n_frames, 1, 1)) if periodic else np.zeros((n_frames, 3, 3))
    traj = orm.TrajectoryData()
    traj.set_trajectory(
        symbols=list(symbols),
        positions=positions,
        stepids=np.arange(n_frames),
        cells=cells,
    )
    return traj


def si_cubic():
    return bulk("Si", "diamond", a=5.43, cubic=True)


@dataclass
class Harness:
    """A service with stub tasks, a fake execution and a recorded worker. Build with
    `build_harness` or `build_execution_harness`, close with `close_harness`."""

    api: AiidaTasks
    execution: Any
    submitter: FakeSubmitter
    registry: Registry
    policy: Policy
    settings: Settings
    plans: PlanStore
    worker: AiiDAWorker
    mp: dict[str, Any]
    mp_threads: list[str]
    killed: list[list[str]] = field(default_factory=list)

    def run(self, fn, *args, **kwargs):
        """Run AiiDA setup on the worker, as the service does."""
        return self.worker.run(fn, *args, **kwargs)


def build_harness(
    tmp_path: Path,
    classes: tuple[type[Task], ...] | list[type[Task]],
    *,
    policy: Policy | None = None,
    mp: dict[str, Any] | None = None,
    execution: FakeExecution | None = None,
    settings_overrides: dict[str, Any] | None = None,
    dist_version: str = "1.0",
    availability: Any = None,
) -> Harness:
    registry = make_registry(*classes, dist_version=dist_version)
    settings = make_settings(tmp_path, **(settings_overrides or {}))
    worker = AiiDAWorker()
    worker.run(_reset_default_user)
    worker.run(ensure_computers)
    worker.run(ensure_investigation, INVESTIGATION)
    mp = {} if mp is None else mp
    mp_threads: list[str] = []

    def fetch(mp_id: str):
        mp_threads.append(threading.current_thread().name)
        return mp[mp_id]

    plans = PlanStore(settings.plan_db)
    policy = policy or make_policy()
    execution = execution or FakeExecution()
    api = AiidaTasks(
        settings,
        registry,
        policy,
        plans,
        worker,
        execution,
        FakeResults(),
        availability=availability,
        mp_fetcher=fetch,
    )
    return Harness(
        api=api,
        execution=execution,
        submitter=FakeSubmitter(),
        registry=registry,
        policy=policy,
        settings=settings,
        plans=plans,
        worker=worker,
        mp=mp,
        mp_threads=mp_threads,
    )


def build_execution_harness(
    tmp_path: Path,
    classes: tuple[type[Task], ...] | list[type[Task]],
    *,
    policy: Policy | None = None,
    mp: dict[str, Any] | None = None,
    dist_version: str = "1.0",
    settings_overrides: dict[str, Any] | None = None,
    daemon_probe: Callable[[], bool] | None = None,
    reviver: Callable[[list[Any]], None] | None = None,
    revive_after_s: float = 3600.0,
    killer: Callable[[list[Any]], None] | None = None,
    environment: dict[str, Any] | None = None,
) -> Harness:
    """A service with the real `Execution`. Steps submit through a `FakeSubmitter`, and stops
    record the killed process uuids in `harness.killed` unless `killer` is given."""
    registry = make_registry(*classes, dist_version=dist_version)
    settings = make_settings(tmp_path, **(settings_overrides or {}))
    worker = AiiDAWorker()
    worker.run(_reset_default_user)
    worker.run(ensure_computers)
    worker.run(ensure_investigation, INVESTIGATION)
    mp = {} if mp is None else mp
    mp_threads: list[str] = []

    def fetch(mp_id: str):
        mp_threads.append(threading.current_thread().name)
        return mp[mp_id]

    plans = PlanStore(settings.plan_db)
    policy = policy or make_policy()
    submitter = FakeSubmitter()
    killed: list[list[str]] = []
    results = Results(registry, ViewRegistry(entries=[]))
    execution = Execution(
        settings,
        registry,
        policy,
        plans,
        results,
        submitter=submitter,
        killer=killer or (lambda nodes: killed.append([node.uuid for node in nodes])),
        daemon_probe=daemon_probe,
        reviver=reviver,
        revive_after_s=revive_after_s,
        environment=environment,
    )
    api = AiidaTasks(
        settings,
        registry,
        policy,
        plans,
        worker,
        execution,
        results,
        mp_fetcher=fetch,
    )
    worker.run(ensure_investigation_group)
    return Harness(
        api=api,
        execution=execution,
        submitter=submitter,
        registry=registry,
        policy=policy,
        settings=settings,
        plans=plans,
        worker=worker,
        mp=mp,
        mp_threads=mp_threads,
        killed=killed,
    )


def ensure_computers() -> None:
    """The computers the stub targets name: `localhost` (local transport) and `scarf` (ssh), and
    the `janus` code on `localhost` the stub target maps its code role to."""
    for label, transport in (("localhost", "core.local"), ("scarf", "core.ssh")):
        if not orm.Computer.collection.find(filters={"label": label}):
            orm.Computer(
                label=label,
                hostname=label,
                transport_type=transport,
                scheduler_type="core.direct",
                workdir="/tmp/aiida-tasks-test",
            ).store()
    ensure_code("janus", "localhost")


def ensure_code(label: str, computer: str) -> orm.InstalledCode:
    """The code `label@computer`, created when absent."""
    try:
        return orm.load_code(f"{label}@{computer}")
    except NotExistent:
        return orm.InstalledCode(
            label=label,
            computer=orm.load_computer(computer),
            filepath_executable="/bin/true",
        ).store()


def ensure_investigation(slug: str = INVESTIGATION, workspace: str = "test-workspace") -> None:
    """Create the investigation Group unless an earlier test in this profile already did."""
    try:
        get_group(slug)
    except TaskError:
        create_investigation(InvestigationSpec(slug=slug), workspace=workspace)


def ensure_investigation_group(slug: str = INVESTIGATION) -> orm.Group:
    """The investigation Group of `slug`, created when absent. Call on the worker thread."""
    ensure_investigation(slug)
    return get_group(slug)


def _reset_default_user() -> None:
    """The storage backend caches the default user from whichever thread first loaded it.

    The aiida_profile fixture loads it on the main thread, which the worker's session cannot
    attach. The real service loads the profile on the worker, so only tests need this.
    """
    from aiida.manage import manager

    manager.get_manager().get_profile_storage().reset_default_user()


def _release_thread_session() -> None:
    """Return the worker thread's SQLAlchemy connection to the pool before the thread exits."""
    from aiida.manage import manager

    storage = manager.get_manager().get_profile_storage()
    if hasattr(storage, "get_session"):
        storage.get_session().close()


def close_worker(worker: AiiDAWorker) -> None:
    worker.run(_release_thread_session)
    worker.close()


def close_harness(harness: Harness) -> None:
    close_worker(harness.worker)
