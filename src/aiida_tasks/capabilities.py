"""What an agent may do on this deployment, as the read-only `capabilities` operation reports it.

Runs on the worker thread (it looks up the computers of the configured targets). `approval` maps a
transport type to the approval rule that is enforced: `plan` means a person approves the plan
before anything runs there. Phase 1 has only the `locked` policy mode, so every transport is
`plan`; `open` mode, with `auto` for some transports, arrives in a later phase.
"""

from __future__ import annotations

from aiida_tasks.config import Settings
from aiida_tasks.models import Capabilities, TaskError
from aiida_tasks.policy import Policy
from aiida_tasks.targets import transport_type

ACTIONS = ["propose_registered_tasks"]


def describe(settings: Settings, policy: Policy) -> Capabilities:
    approval = {"*": "plan"}
    for target in settings.targets.values():
        try:
            approval[transport_type(target)] = "plan"
        except TaskError:
            continue
    return Capabilities(
        workspace=settings.workspace,
        policy_mode=settings.policy_mode,
        actions=list(ACTIONS),
        approval=approval,
        limits=policy.describe(),
    )
