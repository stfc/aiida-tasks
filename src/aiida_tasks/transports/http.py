"""FastAPI transport over the API: bearer auth from `ops.py`, structured errors, the approval page.

Every route is registered from its `Operation` in `ops.py`, so its method, path and scope cannot
drift from the table.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from importlib.resources import files
from typing import TYPE_CHECKING, Any, cast

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse

from aiida_tasks.auth import (
    AuthenticatedPrincipal,
    OAuthVerifier,
    Principal,
    Tokens,
    identify,
    permits,
)
from aiida_tasks.models import (
    APPROVED_VIA_CLI,
    APPROVED_VIA_HTTP,
    APPROVED_VIA_PAGE,
    CHAINS_DEFAULT_LIMIT,
    CLIENT_HEADER,
    EVENTS_DEFAULT_LIMIT,
    ApproveRequest,
    Capabilities,
    ChainSummary,
    CheckResponse,
    ContinueRequest,
    Envelope,
    ErrorResponse,
    EventsResponse,
    Investigation,
    InvestigationSpec,
    InvestigationUpdate,
    Issue,
    NodeDescriptor,
    PlanSpec,
    PlanState,
    ProposeResponse,
    ReloadResponse,
    SearchTasksRequest,
    Session,
    SessionEnd,
    SessionStart,
    TaskError,
    TaskInfo,
    WhatChanged,
)
from aiida_tasks.ops import Operation, by_name
from aiida_tasks.transports.mcp_apps import (
    VIEWER_CSP,
    inject_standalone_data,
    load_plot_viewer_html,
    load_structure_viewer_html,
    load_workflow_viewer_html,
    verify_view_sig,
)

if TYPE_CHECKING:
    from aiida_tasks.api import AiidaTasks

logger = logging.getLogger(__name__)

CORRELATION_HEADER = "x-correlation-id"
APPROVE_PAGE_CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
# Views that the structure viewer page renders rather than the plot viewer.
STRUCTURE_VIEW_NAMES = frozenset({"structure", "trajectory"})
# FastAPI's own documentation routes; they are not operations.
DOCS_PATHS = frozenset({"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"})


def openapi_document() -> dict[str, Any]:
    """The API's OpenAPI document, built with no service, profile or tokens. The core and the
    tokens are only used by the handlers, per request, so the schema does not depend on them."""
    return create_app(cast("AiidaTasks", None), cast(Tokens, None)).openapi()


def create_app(
    core: AiidaTasks,
    tokens: Tokens,
    verifier: OAuthVerifier | None = None,
    view_secret: bytes | None = None,
) -> FastAPI:
    """Build the HTTP app. Endpoints are sync because the API blocks on the AiiDA worker.

    With a `verifier`, OAuth JWTs are accepted (and the static tokens too when it allows them).
    An approval or continue by an OAuth principal is recorded under its verified subject.

    With a `view_secret`, the read-only viewer pages `/ui/*` are served. They take no bearer
    token: each URL carries an expiry and an HMAC signature (`sign_view_url`) that covers its
    path and query, so a link works for whoever holds it until it expires.
    """
    app = FastAPI(title="aiida-tasks", version="0.0.1")
    approve_page = (
        files("aiida_tasks.transports").joinpath("approve_page.html").read_text(encoding="utf-8")
    )

    def require(required: Principal) -> Callable[..., AuthenticatedPrincipal]:
        def dependency(
            request: Request, authorization: str | None = Header(default=None)
        ) -> AuthenticatedPrincipal:
            if verifier is not None:
                principal = verifier.authenticate_header(authorization)
            else:
                principal = identify(authorization, tokens)
            if principal is None:
                raise TaskError(
                    [
                        Issue(
                            code="unauthenticated",
                            message="missing or invalid bearer token",
                            hint="send 'Authorization: Bearer <token>'",
                        )
                    ],
                    status=401,
                )
            request.state.principal = principal
            if not permits(principal.role, required):
                raise TaskError(
                    [
                        Issue(
                            code="forbidden",
                            message=f"the {principal.role} token cannot perform this operation",
                            hint="approve, continue, stop and reload need the approver token",
                        )
                    ],
                    status=403,
                )
            return principal

        return dependency

    def route(name: str, **kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        op: Operation = by_name(name)
        return app.api_route(
            op.path,
            methods=[op.method],
            dependencies=[Depends(require(op.scope))],
            **kwargs,
        )

    @app.exception_handler(TaskError)
    async def _task_error(request: Request, exc: TaskError) -> JSONResponse:
        return _error_response(exc.status, exc.issues)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        issues = [
            Issue(
                code="invalid_request",
                message=str(err["msg"]),
                field=".".join(str(part) for part in err["loc"][1:]) or None,
            )
            for err in exc.errors()
        ]
        return _error_response(422, issues)

    @app.middleware("http")
    async def _log_requests(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        authenticated = getattr(request.state, "principal", None)
        principal = authenticated.role if authenticated is not None else "none"
        logger.info(
            "%s %s status=%s principal=%s correlation_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            principal,
            request.headers.get(CORRELATION_HEADER, "-"),
        )
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/approve/{plan_id}", response_class=HTMLResponse)
    def approval_page() -> HTMLResponse:
        return HTMLResponse(approve_page, headers={"Content-Security-Policy": APPROVE_PAGE_CSP})

    if view_secret is not None:
        _add_viewer_routes(app, core, view_secret)

    @route("search_tasks", response_model=list[TaskInfo])
    def search_tasks(body: SearchTasksRequest | None = None) -> list[TaskInfo]:
        request = body or SearchTasksRequest()
        return core.search_tasks(request.query, detail=request.detail)

    @route("propose_run", response_model=ProposeResponse)
    def propose_run(plan: PlanSpec) -> ProposeResponse:
        return core.propose_run(plan)

    @route("list_chains", response_model=list[ChainSummary])
    def list_chains(
        states: list[PlanState] | None = Query(default=None),
        task_id: str | None = None,
        since: str | None = None,
        active: bool = False,
        investigation: str | None = None,
        element: str | None = None,
        query: str | None = None,
        limit: int = CHAINS_DEFAULT_LIMIT,
    ) -> list[ChainSummary]:
        return core.list_chains(
            states=states,
            task_id=task_id,
            since=since,
            active=active,
            investigation=investigation,
            element=element,
            query=query,
            limit=limit,
        )

    @route("check", response_model=CheckResponse)
    def check(plan_id: str) -> CheckResponse:
        return core.check(plan_id)

    @route("get_proposal", response_model=ProposeResponse)
    def get_proposal(plan_id: str, include_cifs: bool = False) -> ProposeResponse:
        return core.get_proposal(plan_id, include_cifs=include_cifs)

    @route("advance", response_model=CheckResponse)
    def advance(plan_id: str) -> CheckResponse:
        return core.advance(plan_id)

    @route("plan_events", response_model=EventsResponse)
    def plan_events(
        plan_id: str, after: int = 0, limit: int = EVENTS_DEFAULT_LIMIT
    ) -> EventsResponse:
        return core.plan_events(plan_id, after=after, limit=limit)

    @route("events", response_model=EventsResponse)
    def events(after: int = 0, limit: int = EVENTS_DEFAULT_LIMIT) -> EventsResponse:
        return core.events(after=after, limit=limit)

    @route("capabilities", response_model=Capabilities)
    def capabilities() -> Capabilities:
        return core.capabilities()

    @route("create_investigation", response_model=Investigation)
    def create_investigation(spec: InvestigationSpec) -> Investigation:
        return core.create_investigation(spec)

    @route("list_investigations", response_model=list[Investigation])
    def list_investigations() -> list[Investigation]:
        return core.list_investigations()

    @route("get_investigation", response_model=Investigation)
    def get_investigation(slug: str) -> Investigation:
        return core.get_investigation(slug)

    @route("update_investigation", response_model=Investigation)
    def update_investigation(slug: str, update: InvestigationUpdate) -> Investigation:
        return core.update_investigation(slug, update)

    @route("session_start", response_model=Session)
    def session_start(start: SessionStart) -> Session:
        return core.session_start(start)

    @route("session_end", response_model=Session)
    def session_end(session_id: str, end: SessionEnd | None = None) -> Session:
        return core.session_end(session_id, end.transcript if end is not None else None)

    @route("what_changed", response_model=WhatChanged)
    def what_changed(
        slug: str,
        after_seq: int = 0,
        limit: int = EVENTS_DEFAULT_LIMIT,
        session_id: str | None = None,
    ) -> WhatChanged:
        return core.what_changed(slug, after_seq=after_seq, limit=limit, session_id=session_id)

    @route("get_result", response_model=Envelope | NodeDescriptor)
    def get_result(uuid: str) -> Envelope | NodeDescriptor:
        return core.get_result(uuid)

    @route("get_view")
    def get_view(uuid: str, name: str, request: Request) -> dict[str, Any]:
        """A read-only view of a result: its named, typed parameters are the query string.

        The view validates its parameters; a bad value is a 422 naming the field.
        """
        return core.get_view(uuid, name, dict(request.query_params) or None)

    @route("approve", response_model=CheckResponse)
    def approve(
        plan_id: str,
        http_request: Request,
        body: ApproveRequest | None = None,
        client: str | None = Header(default=None, alias=CLIENT_HEADER),
    ) -> CheckResponse:
        request = body or ApproveRequest()
        return core.approve(
            plan_id,
            approver_name=_approver_name(http_request, request.approver_name),
            approved_via=_approved_via(client),
        )

    @route("continue_", response_model=CheckResponse)
    def continue_(
        plan_id: str,
        http_request: Request,
        body: ContinueRequest | None = None,
        client: str | None = Header(default=None, alias=CLIENT_HEADER),
    ) -> CheckResponse:
        request = body or ContinueRequest()
        return core.continue_(
            plan_id,
            override_flags=request.override_flags,
            approver_name=_approver_name(http_request, request.approver_name),
            approved_via=_approved_via(client),
        )

    @route("stop", response_model=CheckResponse)
    def stop(plan_id: str) -> CheckResponse:
        return core.stop(plan_id)

    @route("reload", response_model=ReloadResponse)
    def reload() -> ReloadResponse:
        return core.reload()

    return app


def _add_viewer_routes(app: FastAPI, core: AiidaTasks, secret: bytes) -> None:
    def page(
        request: Request,
        html_of: Callable[[Any], str],
        payload_of: Callable[[dict[str, str]], Any],
    ) -> Any:
        """The page `html_of(payload)` with the payload embedded, for a valid signature."""
        query = dict(request.query_params)
        if not verify_view_sig(
            request.url.path,
            secret,
            exp=query.pop("exp", None),
            sig=query.pop("sig", None),
            query=query,
        ):
            return _error_response(
                403,
                [
                    Issue(
                        code="invalid_signature",
                        message="the link is invalid or has expired",
                        hint="ask for a new link",
                    )
                ],
            )
        params = {k: v for k, v in query.items() if v}
        payload = payload_of(params)
        return HTMLResponse(
            inject_standalone_data(html_of(payload), payload),
            headers={"Content-Security-Policy": VIEWER_CSP, "Cache-Control": "no-store"},
        )

    @app.get("/ui/plans/{plan_id}", response_class=HTMLResponse, include_in_schema=False)
    def plan_page(plan_id: str, request: Request) -> Any:
        def payload(params: dict[str, str]) -> Any:
            read = core.get_proposal if params.get("kind") == "proposal" else core.check
            return read(plan_id).model_dump(mode="json")

        return page(request, lambda _: load_workflow_viewer_html(), payload)

    @app.get("/ui/results/{uuid}", response_class=HTMLResponse, include_in_schema=False)
    def result_page(uuid: str, request: Request) -> Any:
        return page(
            request,
            lambda _: load_structure_viewer_html(),
            lambda params: _result_viewer_payload(core, uuid),
        )

    @app.get("/ui/views/{uuid}/{view_name}", response_class=HTMLResponse, include_in_schema=False)
    def view_page(uuid: str, view_name: str, request: Request) -> Any:
        def html_of(view: dict[str, Any]) -> str:
            if (
                view_name in STRUCTURE_VIEW_NAMES
                or "structure" in view
                or "trajectory" in view
                or view.get("too_large") is True
            ):
                return load_structure_viewer_html()
            return load_plot_viewer_html()

        return page(request, html_of, lambda params: core.get_view(uuid, view_name, params or None))


def _result_viewer_payload(core: AiidaTasks, uuid: str) -> dict[str, Any]:
    """Result descriptor/envelope with its structure or trajectory view merged in, matching MCP
    `get_result`, so standalone `/ui/results/{uuid}` pages carry drawable atoms."""
    result = core.get_result(uuid).model_dump(mode="json")
    name = next(
        (ref["name"] for ref in result.get("views", []) if ref["name"] in STRUCTURE_VIEW_NAMES),
        None,
    )
    if name is None:
        return result
    try:
        view = core.get_view(uuid, name, None)
    except TaskError:
        return result
    drawn = {key: value for key, value in view.items() if key != "summary"}
    return {**result, **drawn}


def _approver_name(http_request: Request, requested: str) -> str:
    """The name recorded as the approver: the verified OAuth subject, else the name in the body."""
    principal: AuthenticatedPrincipal = http_request.state.principal
    if principal.via == "oauth" and principal.subject:
        return principal.subject
    return requested


def _approved_via(client: str | None) -> str:
    """How an approval arrived: the CLI and the approve page say so in `CLIENT_HEADER`; any other
    or missing value is plain HTTP. The header is a label for the record, not an authentication."""
    if client in (APPROVED_VIA_CLI, APPROVED_VIA_PAGE):
        return client
    return APPROVED_VIA_HTTP


def _error_response(status: int, issues: list[Issue]) -> JSONResponse:
    body = ErrorResponse(errors=issues).model_dump(mode="json")
    return JSONResponse(status_code=status, content=body)
