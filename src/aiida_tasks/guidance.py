"""What a client should do next, in engine-neutral words.

One source for the guidance the service gives its clients: `next_actions` (on `CheckResponse`
and in the `state_changed` event detail) and the MCP prompt built by `render_guide`. Nothing here
names a task, an engine or a code role. The task catalogue in the prompt comes from `search_tasks`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from aiida_tasks.models import PAUSE_CODES, NextAction, PauseCode, PlanState, TaskInfo

LIFECYCLE: tuple[str, ...] = (
    "aiida-tasks runs chains of computational tasks and records them in AiiDA. Nothing runs until "
    "a person approves the plan.",
    "0. capabilities says what this deployment allows. Work belongs to an investigation: "
    "create_investigation (or choose one with list_investigations), then session_start to get "
    "a session_id. Pass the session_id to propose_run, and end with session_end, uploading "
    "your transcript.",
    "1. search_tasks lists the tasks (summary by default: id, version, description, targets, "
    "unavailable targets and outputs). Call search_tasks with query and detail='full' to read "
    "each task's input_schema, usage and examples. Build each step from them, and never use a "
    "target that is listed as unavailable.",
    "2. propose_run validates the plan and stores it. It submits nothing. Name the investigation "
    "and your session_id, and give every step a note saying why it is run and why its inputs are "
    "set as they are. The reply has the plan_id, the resolved steps with their predicted "
    "quantities, and approve_url.",
    "3. Give the person the approve_url. A person approves the plan there. You cannot approve, "
    "continue or stop a plan.",
    "4. After approval the service moves the plan on by itself, about every 30 seconds. Follow "
    "it with what_changed (pass next_after as after_seq), events or check. They report what "
    "changed; check reports next_actions.",
    "5. Read results with get_result (the envelope of a task) and get_view (a named view listed "
    "in the envelope). Quote every value from an envelope, and cite it with its cite string, "
    "exactly as given: it carries the node's [[aiida:<uuid>]] link. A view is for display and "
    "cannot be cited; cite a stored output instead.",
    "6. A paused plan waits for a person: do not retry, change inputs or move on by yourself. "
    "If propose_run returns errors, change the inputs they name and propose again. To replace a "
    "plan, propose with supersedes set to its plan_id.",
)

_SHARE_APPROVE_URL = NextAction(
    action="share_approve_url",
    description=(
        "Give the person the approve_url from propose_run. They open it and approve the plan. "
        "You cannot approve it yourself."
    ),
)
_DAEMON_DOWN = NextAction(
    action="wait",
    description=(
        "The AiiDA daemon is not running, so no process moves. Tell the person and ask them to "
        "start it, then wait."
    ),
)
_QUEUED = NextAction(
    action="wait",
    description=(
        "The next step waits for a free compute slot on its target. Nothing to do: it starts "
        "when a slot frees."
    ),
)
_RUNNING = NextAction(
    action="wait",
    description=(
        "A step is running. Follow progress with events (pass next_after as after), or check "
        "later."
    ),
)
_TERMINAL: dict[str, tuple[NextAction, ...]] = {
    "finished": (
        NextAction(
            action="get_result",
            description=(
                "Summarise the results for the person, quoting every value with its cite "
                "string ([[aiida:<uuid>]])."
            ),
        ),
    ),
    "failed": (
        NextAction(
            action="get_result",
            description="Read the envelope of the failed step (its exit and flags) and report it.",
        ),
    ),
    "stopped": (
        NextAction(
            action="get_result",
            description=(
                "The plan was stopped. Read what finished with get_result; the running step was "
                "killed."
            ),
        ),
    ),
}
_PAUSED: dict[str, tuple[NextAction, ...]] = {
    "flags": (
        NextAction(
            action="check",
            description=(
                "Explain the failed flags to the person (failed_flags of each step, with the "
                "process_uuid of its step) and what they mean. Do not carry on yourself."
            ),
        ),
        NextAction(
            action="continue_",
            description=(
                "If the person accepts the failed flags, continue the plan with override_flags set "
                "to them. Continuing needs the approver token, so the person confirms it."
            ),
        ),
        NextAction(
            action="propose_run",
            description="If the person wants different inputs, propose a new run instead.",
        ),
        NextAction(
            action="stop",
            description="If the person wants to end the plan, stop it. Its running step is killed.",
        ),
    ),
    "needs_attention": (
        NextAction(
            action="check",
            description=(
                "Inspect the step: its state and the events show which process needs attention "
                "and why."
            ),
        ),
        NextAction(
            action="stop",
            description=(
                "If the step cannot be recovered, stop the plan. Its running step is killed."
            ),
        ),
    ),
    "fingerprint_changed": (
        NextAction(
            action="propose_run",
            description=(
                "The task changed after this plan was proposed, so the approved plan cannot run. "
                "Tell the person. If they want to go ahead, propose again with supersedes set to "
                "this plan_id. This plan is closed when the new one is approved."
            ),
        ),
    ),
    "differs": (
        NextAction(
            action="check",
            description=(
                "The next step would run differently from what the person approved: its target "
                "transport, computer, code or scheduler options changed, a predicted quantity "
                "grew, or a policy limit is now exceeded. The paused event lists each difference, "
                "approved against now. Tell the person; do not carry on yourself."
            ),
        ),
        NextAction(
            action="continue_",
            description=(
                "If the person accepts the differences, continue the plan: that approves the next "
                "step as it now stands; later steps keep their approved values and pause again "
                "if they differ when they are due. Continuing needs the approver token, so the "
                "person confirms it. If the differences changed since the pause, continue is "
                "refused with differences_changed: check the plan and show the person the new "
                "ones. A limit that is exceeded cannot be accepted."
            ),
        ),
        NextAction(
            action="propose_run",
            description=(
                "If not, or if a limit is exceeded, propose again with supersedes set to this "
                "plan_id."
            ),
        ),
        NextAction(
            action="stop",
            description="If the person wants to end the plan, stop it. Its running step is killed.",
        ),
    ),
    "step_blocked": (
        NextAction(
            action="check",
            description=(
                "Read the pause reason and the issues it lists: a step could not be built on its "
                "target, for example because a code is missing."
            ),
        ),
        NextAction(
            action="propose_run",
            description=(
                "Once the target or the inputs are fixed, propose again with supersedes set to "
                "this plan_id. The operator may need to fix the target configuration first."
            ),
        ),
    ),
    "submit_failed": (
        NextAction(
            action="check",
            description=(
                "Read the pause reason. The service logs hold the cause of the failed submission."
            ),
        ),
        NextAction(
            action="continue_",
            description=(
                "Continuing resubmits the paused step when an earlier step has finished. If the "
                "first step could not be submitted, nothing can be continued: propose again."
            ),
        ),
        NextAction(
            action="stop",
            description="If the submission cannot be fixed, stop the plan.",
        ),
    ),
}
_UNCODED_PAUSE: tuple[NextAction, ...] = (
    NextAction(
        action="check",
        description="Read the pause reason and tell the person what paused the plan.",
    ),
)


def next_actions(
    state: PlanState,
    *,
    pause_code: PauseCode | None = None,
    delayed: bool = False,
    queued: bool = False,
) -> list[NextAction]:
    """What to do next for a plan in `state`, most useful first. Empty when nothing is due."""
    if state == "awaiting_approval":
        return [_SHARE_APPROVE_URL]
    if state == "paused":
        return list(_PAUSED.get(pause_code or "", _UNCODED_PAUSE))
    if state == "running":
        if delayed:
            return [_DAEMON_DOWN]
        if queued:
            return [_QUEUED]
        return [_RUNNING]
    return list(_TERMINAL.get(state, ()))


def render_guide(tasks: Sequence[TaskInfo]) -> str:
    """The MCP prompt: the lifecycle, the next actions of every state and pause code, and the
    task catalogue with each task's usage and examples."""
    parts = ["# aiida-tasks", *LIFECYCLE, "## What to do next"]
    for label, actions in _state_cases():
        parts.append(f"### {label}")
        parts.extend(f"- {action.action}: {action.description}" for action in actions)
        if not actions:
            parts.append("- Nothing to do.")
    parts.append("## Tasks")
    if not tasks:
        parts.append("No task is loaded.")
    for task in tasks:
        parts.append(f"### {task.id} (version {task.version})")
        parts.append(task.description)
        targets = ", ".join(task.targets) or "none"
        parts.append(f"Targets: {targets}.")
        for target, reason in sorted(task.unavailable.items()):
            parts.append(f"Unavailable on {target}: {reason}.")
        if task.usage:
            parts.append(f"Usage: {task.usage}")
        for example in task.examples or ():
            parts.append("Example:\n```json\n" + json.dumps(example) + "\n```")
    return "\n\n".join(parts) + "\n"


def _state_cases() -> list[tuple[str, list[NextAction]]]:
    cases: list[tuple[str, list[NextAction]]] = [
        ("awaiting_approval", next_actions("awaiting_approval")),
        ("running", next_actions("running")),
        ("running, daemon down", next_actions("running", delayed=True)),
        ("running, next step queued", next_actions("running", queued=True)),
    ]
    for code in PAUSE_CODES:
        cases.append((f"paused, pause_code {code}", next_actions("paused", pause_code=code)))
    cases += [
        ("finished", next_actions("finished")),
        ("failed", next_actions("failed")),
        ("stopped", next_actions("stopped")),
        ("superseded", next_actions("superseded")),
    ]
    return cases
