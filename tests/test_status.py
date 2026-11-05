import pytest
from aiida import orm
from plumpy.process_states import ProcessState

from aiida_tasks.status import derive_plan_state, derive_status


def _node(state=None, exit_status=None, paused=False):
    node = orm.CalcJobNode().store()
    if state is not None:
        node.set_process_state(state)
    if exit_status is not None:
        node.set_exit_status(exit_status)
    if paused:
        node.pause()
    return node


def test_no_process_state_is_created(aiida_profile):
    assert derive_status(_node()) == "created"


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (ProcessState.CREATED, "created"),
        (ProcessState.WAITING, "waiting"),
        (ProcessState.RUNNING, "running"),
        (ProcessState.EXCEPTED, "excepted"),
        (ProcessState.KILLED, "killed"),
    ],
)
def test_process_state_maps_directly(aiida_profile, state, expected):
    assert derive_status(_node(state)) == expected


def test_finished_with_exit_zero(aiida_profile):
    assert derive_status(_node(ProcessState.FINISHED, exit_status=0)) == "finished"


@pytest.mark.parametrize("exit_status", [1, 301])
def test_finished_with_nonzero_exit_is_failed(aiida_profile, exit_status):
    assert derive_status(_node(ProcessState.FINISHED, exit_status=exit_status)) == "failed"


def test_finished_without_exit_status_is_failed(aiida_profile):
    assert derive_status(_node(ProcessState.FINISHED)) == "failed"


@pytest.mark.parametrize("state", [ProcessState.WAITING, ProcessState.RUNNING])
def test_paused_non_terminal_node_needs_attention(aiida_profile, state):
    assert derive_status(_node(state, paused=True)) == "needs_attention"


def test_unpaused_node_reports_running_again(aiida_profile):
    node = _node(ProcessState.RUNNING, paused=True)
    assert derive_status(node) == "needs_attention"
    node.unpause()
    assert derive_status(node) == "running"


def test_terminal_node_ignores_paused_flag(aiida_profile):
    assert derive_status(_node(ProcessState.FINISHED, exit_status=0, paused=True)) == "finished"


@pytest.mark.parametrize(
    ("steps", "stop", "paused", "approved", "expected"),
    [
        (["created", "created"], False, False, False, "awaiting_approval"),
        (["finished", "running"], True, False, True, "stopped"),
        (["created"], True, True, False, "stopped"),
        (["created", "created"], False, False, True, "running"),
        (["finished", "created"], False, False, True, "running"),
        (["finished", "finished"], False, False, True, "finished"),
        (["finished", "needs_attention"], False, False, True, "paused"),
        (["finished", "created"], False, True, True, "paused"),
        (["failed", "created"], False, False, True, "failed"),
        (["finished", "excepted"], False, False, True, "failed"),
        (["killed", "created"], False, False, True, "failed"),
        (["failed", "needs_attention"], False, False, True, "paused"),
        ([], False, False, True, "running"),
    ],
)
def test_plan_state_rules(steps, stop, paused, approved, expected):
    assert derive_plan_state(steps, stop, paused, approved) == expected
