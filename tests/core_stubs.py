"""Stub tasks, a fake submitter and helpers for the core tests (sqlite profile, no broker)."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import ProcessState, WorkChain
from aiida.orm import CalcJobNode
from ase.build import bulk

from aiida_tasks.config import Settings
from aiida_tasks.core import AiidaTasks
from aiida_tasks.models import Envelope, Issue, Model, NodeRef, StepRef, StructureSource
from aiida_tasks.plans import PlanStore
from aiida_tasks.policy import Policy
from aiida_tasks.registry import Registry
from aiida_tasks.status import derive_status
from aiida_tasks.tasks.base import BuildContext, Prediction, Task
from aiida_tasks.worker import AiiDAWorker

PARTIAL_EXIT = 301
WORKER_THREAD = "aiida-worker"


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
        return {"completed": None, "value_ok": None, "no_partial_failure": None}
    return {
        "completed": bool(node.is_finished),
        "value_ok": bool(node.base.extras.get("flag_ok", True)),
        "no_partial_failure": node.exit_status != PARTIAL_EXIT,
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
        headline={"n": {"value": 1, "unit": "1", "cite": f"{task.id} pk={node.pk}"}},
    )


class MakeInputs(Model):
    structure: StructureSource
    supercell: tuple[int, int, int] = (1, 1, 1)
    frames: int = 2
    tag: str = "a"


class MakeTask(Task):
    id = "stub.make.v1"
    version = 1
    description = "Make a stub trajectory from a structure."
    targets = ("local",)
    code_roles = ("janus", "python")
    input_model = MakeInputs
    output_types = {"traj_output": "TrajectoryData", "result": "Int"}

    @classmethod
    def process_class(cls):
        return NoopWorkChain

    def validate_inputs(self, inputs, upstream, structure=None):
        if inputs.tag == "unusual":
            return [
                Issue(code="unusual_tag", message="tag is unusual", field="tag", severity="warning")
            ]
        return []

    def predict(self, inputs, upstream, structure=None):
        symbols = structure.atoms.get_chemical_symbols() if structure else []
        periodic = bool(structure and structure.atoms.pbc.any())
        shape = {
            "n_frames": inputs.frames,
            "symbols": symbols,
            "natoms": len(symbols),
            "periodic": periodic,
        }
        return Prediction(shapes={"traj_output": shape}, natoms=len(symbols) or None)

    def build_inputs(self, inputs, ctx: BuildContext):
        return {
            "task": self.id,
            "structure": ctx.structure,
            "codes": ctx.codes,
            "target": ctx.target,
        }

    def summarise(self, node) -> Envelope:
        return stub_envelope(self, node)

    def flags(self, node):
        return stub_flags(node)


class MakeTaskV2(MakeTask):
    version = 2


class UseInputs(Model):
    trajectory: StepRef | NodeRef


class UseTask(Task):
    id = "stub.use.v1"
    version = 1
    description = "Use a trajectory; one job per frame."
    targets = ("local",)
    code_roles = ()
    ref_fields = {"trajectory": "TrajectoryData"}
    input_model = UseInputs
    output_types = {"result": "Int"}

    @classmethod
    def process_class(cls):
        return NoopWorkChain

    def validate_inputs(self, inputs, upstream, structure=None):
        return []

    def predict(self, inputs, upstream, structure=None):
        ref = inputs.trajectory
        if isinstance(ref, StepRef):
            n_frames = int(upstream[ref.from_step].shapes[ref.output]["n_frames"])
        else:
            n_frames = int(orm.load_node(uuid=ref.uuid).get_shape("positions")[0])
        return Prediction(shapes={"result": {}}, n_feff_jobs=n_frames)

    def build_inputs(self, inputs, ctx: BuildContext):
        return {"task": self.id, "trajectory": ctx.refs["trajectory"]}

    def summarise(self, node) -> Envelope:
        return stub_envelope(self, node)

    def flags(self, node):
        return stub_flags(node)


class NoopInputs(Model):
    value: int = 1


class NoopTask(Task):
    id = "stub.noop.v1"
    version = 1
    description = "Adds one; a real WorkChain for the submit path."
    targets = ("local",)
    input_model = NoopInputs
    output_types = {"result": "Int"}

    @classmethod
    def process_class(cls):
        return NoopWorkChain

    def validate_inputs(self, inputs, upstream, structure=None):
        return []

    def predict(self, inputs, upstream, structure=None):
        return Prediction()

    def build_inputs(self, inputs, ctx: BuildContext):
        builder = NoopWorkChain.get_builder()
        builder.value = orm.Int(inputs.value)
        return builder

    def summarise(self, node) -> Envelope:
        return stub_envelope(self, node)

    def flags(self, node):
        return stub_flags(node)


POLICY = {
    "concurrency": {"local": 100},
    "tasks": {
        "stub.make.v1": {"targets": ["local"], "default": "local", "max_natoms": 10},
        "stub.use.v1": {"targets": ["local"], "default": "local", "max_feff_jobs": 50},
        "stub.noop.v1": {"targets": ["local"], "default": "local"},
    },
    "models": {},
}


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


def finish(node, *, exit_status: int = 0, flag_ok: bool = True, outputs=None) -> None:
    """Mark a stored process node finished (or failed, with a non-zero exit) and attach outputs."""
    if not flag_ok:
        node.base.extras.set("flag_ok", False)
    node.set_exit_status(exit_status)
    node.set_process_state(ProcessState.FINISHED)
    for label, data in (outputs or {}).items():
        data.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label=label)
        data.store()


def attach_archive(workchain, archive_file):
    """Store `archive_file` as an ExafsArchiveData made by a calcfunction, returned by `workchain`."""
    from aiida_feff.data.archive import ExafsArchiveData

    calc = orm.CalcFunctionNode().store()
    archive = ExafsArchiveData(file=str(archive_file))
    archive.base.links.add_incoming(calc, link_type=LinkType.CREATE, link_label="result")
    archive.store()
    archive.base.links.add_incoming(workchain, link_type=LinkType.RETURN, link_label="archive")
    return archive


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


class Harness:
    """A core with stub tasks, a fake submitter and recorded threads. Build with `make_core`."""

    def __init__(self, core: AiidaTasks, submitter: FakeSubmitter, mp: dict[str, Any]):
        self.core = core
        self.submitter = submitter
        self.mp = mp
        self.mp_threads: list[str] = []
        self.killed: list[list[Any]] = []

    def run(self, fn, *args, **kwargs):
        """Run AiiDA setup on the worker, as the core does."""
        return self.core.worker.run(fn, *args, **kwargs)


def install_registry(monkeypatch, *classes) -> None:
    """Make `Registry()` load exactly these task classes through the entry-point path."""
    entries = [_EntryPoint(cls) for cls in classes]
    monkeypatch.setattr("aiida_tasks.registry.entry_points", lambda group: entries)


class _EntryPoint:
    def __init__(self, cls):
        self.name = cls.__name__
        self._cls = cls

    def load(self):
        return self._cls


def make_settings(tmp_path, **overrides) -> Settings:
    base = {
        "profile": "test",
        "plan_db": tmp_path / "plans.sqlite",
        "policy_path": tmp_path / "policy.yaml",
        "agent_token_file": tmp_path / "agent.token",
        "approver_token_file": tmp_path / "approver.token",
        "base_url": "http://test.invalid",
        "codes": {"janus": "janus@local", "feff": "feff@local"},
        "daemon_check": False,
    }
    base.update(overrides)
    return Settings(**base)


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
    close_worker(harness.core.worker)


def build_core(
    tmp_path,
    monkeypatch,
    classes,
    *,
    policy: dict | None = None,
    mp: dict[str, Any] | None = None,
    submitter: FakeSubmitter | None = None,
    killer=None,
    daemon_probe=None,
    settings_overrides: dict | None = None,
    worker: AiiDAWorker | None = None,
) -> Harness:
    install_registry(monkeypatch, *classes)
    submitter = submitter or FakeSubmitter()
    mp = mp if mp is not None else {}
    harness_holder: dict[str, Harness] = {}
    worker = worker or AiiDAWorker()
    worker.run(_reset_default_user)

    def fetch(mp_id: str):
        harness_holder["h"].mp_threads.append(threading.current_thread().name)
        return mp[mp_id]

    def kill(processes):
        harness_holder["h"].killed.append([p.uuid for p in processes])
        if killer is not None:
            killer(processes)

    core = AiidaTasks(
        make_settings(tmp_path, **(settings_overrides or {})),
        registry=Registry(),
        policy=Policy.model_validate(policy or POLICY),
        store=PlanStore(tmp_path / "plans.sqlite"),
        worker=worker or AiiDAWorker(),
        submitter=submitter,
        killer=kill,
        daemon_probe=daemon_probe,
        code_loader=lambda label: f"CODE:{label}",
        mp_fetcher=fetch,
    )
    harness = Harness(core, submitter, mp)
    harness_holder["h"] = harness
    return harness
