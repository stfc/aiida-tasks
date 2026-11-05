"""The own submit function: extras are set on the node before the broker is told to continue."""

from __future__ import annotations

import pytest
from aiida import orm
from aiida.manage import manager
from core_stubs import NoopInputs, NoopTask, close_worker

from aiida_tasks.core import submit_with_extras
from aiida_tasks.tasks.base import BuildContext
from aiida_tasks.worker import AiiDAWorker

EXTRAS = {
    "plan_id": "plan_000000000001",
    "step": 0,
    "correlation_id": "corr-submit",
    "task_id": "stub.noop.v1",
}


class _Persister:
    def __init__(self):
        self.process = None
        self.extras_at_save = None

    def save_checkpoint(self, process):
        self.process = process
        self.extras_at_save = dict(process.node.base.extras.all)


class _Controller:
    def __init__(self, persister):
        self._persister = persister
        self.continued = []
        self.extras_at_continue = None

    def continue_process(self, pid, nowait=False, no_reply=False):
        self.continued.append(pid)
        self.extras_at_continue = dict(self._persister.process.node.base.extras.all)


class _RunnerWithBroker:
    """The real runner for the profile, with a recording persister and controller."""

    def __init__(self, real):
        self._real = real
        self.persister = _Persister()
        self.controller = _Controller(self.persister)

    def __getattr__(self, name):
        return getattr(self._real, name)


@pytest.fixture
def worker(aiida_profile):
    w = AiiDAWorker()
    yield w
    close_worker(w)


def _ours(extras: dict) -> dict:
    """AiiDA adds its own `_aiida_*` extras when a node is stored; keep ours only."""
    return {k: v for k, v in extras.items() if not k.startswith("_aiida")}


def _noop_builder():
    return NoopTask().build_inputs(NoopInputs(value=3), BuildContext())


def test_extras_are_on_the_node_before_the_process_is_continued(worker):
    def submit():
        runner = _RunnerWithBroker(manager.get_manager().get_runner())
        node = submit_with_extras(_noop_builder(), dict(EXTRAS), runner=runner)
        return runner, node.uuid, node.pk

    runner, uuid, pk = worker.run(submit)

    assert _ours(runner.controller.extras_at_continue) == EXTRAS
    assert _ours(runner.persister.extras_at_save) == EXTRAS
    assert len(runner.controller.continued) == 1
    stored_pk, stored_extras = worker.run(
        lambda: (orm.load_node(uuid=uuid).pk, dict(orm.load_node(uuid=uuid).base.extras.all))
    )
    assert stored_pk == pk
    assert _ours(stored_extras) == EXTRAS


def test_submit_refuses_without_a_broker(worker):
    def submit():
        runner = _RunnerWithBroker(manager.get_manager().get_runner())
        runner.controller = None
        return submit_with_extras(_noop_builder(), dict(EXTRAS), runner=runner)

    with pytest.raises(RuntimeError, match="no process broker"):
        worker.run(submit)
