"""What an agent may do on this deployment, as the read-only `capabilities` operation reports it.

Runs on the worker thread (it looks up the computers of the configured targets). `approval` maps a
transport type to the approval rule: `plan` means a person approves the plan before anything
runs there, `auto` means no approval. In `locked` mode every transport is `plan`.
"""

from __future__ import annotations

from aiida import orm
from aiida.common.exceptions import NotExistent

from aiida_tasks.config import Settings
from aiida_tasks.models import Capabilities
from aiida_tasks.policy import Policy

ACTIONS = ["propose_registered_tasks"]
LOCAL_TRANSPORT = "core.local"


def describe(settings: Settings, policy: Policy) -> Capabilities:
    approval = {"*": "plan"}
    for target in settings.targets.values():
        try:
            transport = orm.load_computer(target.computer).transport_type
        except NotExistent:
            continue
        approval[transport] = "plan"
    if settings.policy_mode == "open":
        approval[LOCAL_TRANSPORT] = "auto"
    return Capabilities(
        workspace=settings.workspace,
        policy_mode=settings.policy_mode,
        actions=list(ACTIONS),
        approval=approval,
        limits=policy.describe(),
    )
