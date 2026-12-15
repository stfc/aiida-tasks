"""Assembles the running service from Settings: worker, plans, execution, facade and transports."""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import AsyncIterator, Callable, Mapping, MutableMapping
from typing import Any, Literal

from mcp.server.auth.routes import build_resource_metadata_url, create_protected_resource_routes
from pydantic import AnyHttpUrl

from aiida_tasks.api import AiidaTasks
from aiida_tasks.auth import OAuthVerifier, Tokens, load_tokens
from aiida_tasks.config import OAuthSettings, Settings
from aiida_tasks.execution import Execution
from aiida_tasks.plans import PlanStore
from aiida_tasks.policy import Policy
from aiida_tasks.provenance import environment_record
from aiida_tasks.reconciler import Reconciler
from aiida_tasks.registry import Registry, ViewRegistry
from aiida_tasks.results import Results
from aiida_tasks.transports.http import create_app
from aiida_tasks.transports.mcp import mounted_app
from aiida_tasks.transports.mcp_apps import derive_view_secret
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
    registry = Registry(tasks_dir=settings.tasks_dir)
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
    app = assemble_app(
        api,
        tokens,
        allowed_hosts_from_env(),
        oauth=settings.oauth,
        base_url=settings.base_url,
        approve_base_url=settings.approve_base_url,
        approval_mode=settings.effective_approval_mode,
    )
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


def assemble_app(
    core: Any,
    tokens: Tokens,
    allowed_hosts: list[str] | None = None,
    *,
    oauth: OAuthSettings | None = None,
    verifier: OAuthVerifier | None = None,
    base_url: str | None = None,
    approve_base_url: str | None = None,
    approval_mode: Literal["elicitation", "url"] = "elicitation",
) -> Any:
    """The HTTP app with the MCP app mounted at /mcp and both lifespans run.

    A parent app does not run a mounted sub-app's lifespan, and the MCP session manager starts in
    that lifespan, so the parent's lifespan enters it.

    With `oauth` (and `base_url`, where clients reach the service) the service is an OAuth 2.1
    resource server: RFC 9728 metadata is served at `/.well-known/oauth-protected-resource/mcp`,
    HTTP and MCP accept JWT bearer tokens through `verifier` (built from `oauth` when omitted), and
    an MCP 401 points at the metadata. The static tokens stay unless `oauth.allow_static_tokens`
    is off. The metadata route sits on the parent app, so `/mcp` stays one mounted app.

    `approval_mode` is how `propose_run` asks an MCP client's person to approve (see
    `Settings.approval_mode`).

    The signed viewer pages (`/ui/*`) and the `view_url` of MCP tool results share one secret,
    derived from the agent token, so a link survives a restart until it expires.
    """
    resource_metadata_url = None
    if oauth is not None:
        if base_url is None:
            raise ValueError("assemble_app needs base_url when oauth is configured")
        resource_url = f"{base_url.rstrip('/')}/mcp"
        if verifier is None:
            verifier = OAuthVerifier(oauth, tokens, audience=oauth.audience or resource_url)
        resource = AnyHttpUrl(resource_url)
        resource_metadata_url = str(build_resource_metadata_url(resource))
    view_secret = derive_view_secret(tokens.agent)
    app = create_app(core, tokens, verifier, view_secret)
    if oauth is not None:
        app.router.routes.extend(
            create_protected_resource_routes(
                resource_url=resource,
                authorization_servers=[AnyHttpUrl(oauth.issuer_url)],
                scopes_supported=oauth.scopes_supported,
                resource_name="aiida-tasks",
            )
        )
    mcp_app = mounted_app(
        core,
        tokens,
        allowed_hosts,
        verifier,
        resource_metadata_url,
        approve_base_url or base_url,
        approval_mode,
        view_secret=view_secret,
    )
    app.mount("/mcp", mcp_app)
    app.add_middleware(_McpTrailingSlash)
    http_lifespan = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(app_: Any) -> AsyncIterator[None]:
        async with http_lifespan(app_):
            async with mcp_app.router.lifespan_context(mcp_app):
                yield

    app.router.lifespan_context = lifespan
    return app


class _McpTrailingSlash:
    """ASGI middleware: a request for `/mcp` is routed as `/mcp/`.

    A Starlette `Mount` answers `/mcp` with `307 Temporary Redirect` to `/mcp/`, which MCP clients
    pay for on every POST. Rewriting the path here serves both forms directly.
    """

    def __init__(self, app: Callable[..., Any]) -> None:
        self.app = app

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Callable[..., Any],
        send: Callable[..., Any],
    ) -> None:
        if scope["type"] == "http" and scope["path"] == f"{scope.get('root_path', '')}/mcp":
            scope = {**scope, "path": f"{scope['path']}/"}
            if "raw_path" in scope:
                scope["raw_path"] = scope["raw_path"] + b"/"
        await self.app(scope, receive, send)


def allowed_hosts_from_env(environ: Mapping[str, str] | None = None) -> list[str] | None:
    """Extra Host values from AIIDA_TASKS_ALLOWED_HOSTS (comma-separated), or None if unset."""
    raw = (os.environ if environ is None else environ).get(ALLOWED_HOSTS_ENV, "")
    hosts = [host.strip() for host in raw.split(",") if host.strip()]
    return hosts or None
