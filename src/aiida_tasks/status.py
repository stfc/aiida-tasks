"""Step and plan state derivation (handoff sections 5 and 6). Pure over node attributes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from aiida_tasks.models import StepState

TERMINAL_FAILURES: tuple[StepState, ...] = ("failed", "excepted", "killed")
TERMINAL_STATES: tuple[StepState, ...] = ("finished", "failed", "excepted", "killed")
LIVE_STATES: tuple[StepState, ...] = ("waiting", "running", "needs_attention")


def derive_status(node: Any) -> str:
    """Step state of a process node, one of `models.STEP_STATES`.

    No process state yet -> `created`. `finished` iff exit_status == 0, otherwise `failed`.
    `excepted` and `killed` map to themselves. A non-terminal node that is paused is
    `needs_attention`. Otherwise `waiting` or `running` follows the ProcessState.
    """
    state = node.process_state
    if state is None:
        return "created"
    value = getattr(state, "value", state)
    if value == "finished":
        return "finished" if node.exit_status == 0 else "failed"
    if value in ("excepted", "killed"):
        return value
    if node.paused:
        return "needs_attention"
    if value in ("created", "waiting", "running"):
        return value
    raise ValueError(f"unknown process state {value!r}")


def derive_plan_state(
    step_states: Sequence[str],
    stop_requested: bool,
    paused: bool,
    approved: bool,
) -> str:
    """Plan state, one of `models.PLAN_STATES` (`superseded` is set by the store, not here).

    Checked in order:
      1. `stop_requested` -> `stopped`.
      2. not `approved` -> `awaiting_approval`.
      3. `paused`, or any step `needs_attention` -> `paused`.
      4. any step `failed`, `excepted` or `killed` -> `failed`.
      5. at least one step and all steps `finished` -> `finished`.
      6. otherwise -> `running`.

    `step_states` has one entry per plan step, including steps not yet submitted (`created`),
    so that rule 5 means the whole plan. A caller that continues past a failed step whose
    flags were overridden passes that step as `finished`.
    """
    if stop_requested:
        return "stopped"
    if not approved:
        return "awaiting_approval"
    if paused or "needs_attention" in step_states:
        return "paused"
    if any(s in TERMINAL_FAILURES for s in step_states):
        return "failed"
    if step_states and all(s == "finished" for s in step_states):
        return "finished"
    return "running"
