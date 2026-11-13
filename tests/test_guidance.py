"""The guidance a client is given: next actions per plan state and pause code, and the prompt."""

from __future__ import annotations

import pytest

from aiida_tasks.guidance import LIFECYCLE, next_actions, render_guide
from aiida_tasks.models import PAUSE_CODES, NextAction, TaskInfo
from aiida_tasks.ops import OPERATIONS


def names(actions: list[NextAction]) -> list[str]:
    return [action.action for action in actions]


@pytest.mark.parametrize(
    "code,expected",
    [
        ("flags", ["check", "continue_", "propose_run", "stop"]),
        ("needs_attention", ["check", "stop"]),
        ("fingerprint_changed", ["propose_run"]),
        ("step_blocked", ["check", "propose_run"]),
        ("submit_failed", ["check", "continue_", "stop"]),
    ],
)
def test_a_paused_plan_is_told_what_to_do_for_its_pause_code(code, expected):
    assert names(next_actions("paused", pause_code=code)) == expected


def test_every_pause_code_has_guidance():
    for code in PAUSE_CODES:
        assert next_actions("paused", pause_code=code)


def test_a_paused_plan_without_a_code_is_still_checked():
    assert names(next_actions("paused")) == ["check"]


def test_a_plan_awaiting_approval_asks_for_the_approve_url():
    assert names(next_actions("awaiting_approval")) == ["share_approve_url"]


def test_a_running_plan_waits_and_the_daemon_or_queue_each_say_so():
    running = next_actions("running")
    daemon_down = next_actions("running", delayed=True)
    queued = next_actions("running", queued=True)
    assert names(running) == names(daemon_down) == names(queued) == ["wait"]
    assert len({running[0].description, daemon_down[0].description, queued[0].description}) == 3


@pytest.mark.parametrize("state", ["finished", "failed", "stopped"])
def test_a_finished_plan_points_at_its_results(state):
    assert names(next_actions(state)) == ["get_result"]


def test_a_superseded_plan_has_nothing_to_do():
    assert next_actions("superseded") == []


def test_every_action_is_an_operation_or_a_named_non_operation():
    allowed = {op.name for op in OPERATIONS} | {"wait", "share_approve_url"}
    for code in PAUSE_CODES:
        for action in next_actions("paused", pause_code=code):
            assert action.action in allowed


def test_the_prompt_has_the_lifecycle_the_states_and_each_task_with_its_usage():
    task = TaskInfo(
        id="demo.task.v2",
        version=2,
        description="A demo task.",
        usage="Does the demo, with n as its only input.",
        examples=[{"task_id": "demo.task.v2", "version": 2, "inputs": {"n": 3}}],
        fingerprint="f" * 16,
        targets=["local"],
        input_schema={},
        outputs={},
    )
    text = render_guide([task])
    for line in LIFECYCLE:
        assert line in text
    assert "demo.task.v2 (version 2)" in text
    assert "Does the demo, with n as its only input." in text
    assert '"n": 3' in text
    for code in PAUSE_CODES:
        assert f"pause_code {code}" in text
