"""Assembles the running service from Settings: worker, plans, execution, facade and transports."""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import AsyncIterator, Mapping
from typing import Any

from aiida_tasks.api import AiidaTasks
from aiida_tasks.auth import Tokens, load_tokens
from aiida_tasks.config import Settings
from aiida_tasks.execution import Execution
from aiida_tasks.plans import PlanStore
from aiida_tasks.policy import Policy
from aiida_tasks.provenance import environment_record
from aiida_tasks.reconciler import Reconciler
from aiida_tasks.registry import Registry, ViewRegistry
from aiida_tasks.results import Results
from aiida_tasks.transports.http import create_app
from aiida_tasks.transports.mcp import mounted_app
from aiida_tasks.worker import AiiDAWorker

ALLOWED_HOSTS_ENV = "AIIDA_TASKS_ALLOWED_HOSTS"
RECONCILE_INTERVAL_S = 30

log = logging.getLogger(__name__)


def build_service(settings: Settings) -> tuple[AiidaTasks, Any, Reconciler]:
    """Return (api, app, reconciler). The caller starts and stops the reconciler.

    Holds the AiiDA profile on the worker thread. A policy entry that names a target absent from
    the operator config stops the service from starting. Policy problems that are not fatal are
    logged as warnings.
    """
    worker = AiiDAWorker()
    worker.load_profile(settings.profile)
    tokens = load_tokens(settings)
    registry = Registry()
    policy = Policy.load(settings.policy_path)
    _check_policy_targets(policy, settings)
    for problem in policy.problems(registry):
        log.warning("policy: %s", problem)
    settings.plan_db.parent.mkdir(parents=True, exist_ok=True)
    plans = PlanStore(settings.plan_db)
    results = Results(registry, ViewRegistry())
    environment = environment_record(settings, registry)
    execution = Execution(settings, registry, policy, plans, results, environment=environment)
    api = AiidaTasks(settings, registry, policy, plans, worker, execution, results)
    app = assemble_app(api, tokens, allowed_hosts_from_env())
    reconciler = Reconciler(api, interval_seconds=RECONCILE_INTERVAL_S)
    return api, app, reconciler


def _check_policy_targets(policy: Policy, settings: Settings) -> None:
    for key, entry in policy.tasks.items():
        for name in {*entry.targets, entry.default_target}:
            if name not in settings.targets:
                raise ValueError(
                    f"policy entry {key!r} names target {name!r}, which is not in the "
                    f"operator config (targets: {sorted(settings.targets)})"
                )


def assemble_app(core: Any, tokens: Tokens, allowed_hosts: list[str] | None = None) -> Any:
    """The HTTP app with the MCP app mounted at /mcp and both lifespans run.

    A parent app does not run a mounted sub-app's lifespan, and the MCP session manager starts in
    that lifespan, so the parent's lifespan enters it.
    """
    app = create_app(core, tokens)
    mcp_app = mounted_app(core, tokens, allowed_hosts)
    app.mount("/mcp", mcp_app)
    http_lifespan = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(app_: Any) -> AsyncIterator[None]:
        async with http_lifespan(app_):
            async with mcp_app.router.lifespan_context(mcp_app):
                yield

    app.router.lifespan_context = lifespan
    return app


def allowed_hosts_from_env(environ: Mapping[str, str] | None = None) -> list[str] | None:
    """Extra Host values from AIIDA_TASKS_ALLOWED_HOSTS (comma-separated), or None if unset."""
    raw = (os.environ if environ is None else environ).get(ALLOWED_HOSTS_ENV, "")
    hosts = [host.strip() for host in raw.split(",") if host.strip()]
    return hosts or None
