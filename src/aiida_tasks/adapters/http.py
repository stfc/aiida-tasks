"""FastAPI transport over the core: bearer auth, structured errors, and the approval page."""

from __future__ import annotations

import logging
from importlib.resources import files
from typing import TYPE_CHECKING, Any

from fastapi import Body, Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse

from aiida_tasks.auth import Principal, Tokens, authenticate, permits
from aiida_tasks.models import (
    ChainSummary,
    CheckResponse,
    Envelope,
    ErrorResponse,
    Issue,
    NodeDescriptor,
    PlanSpec,
    ProposeResponse,
    TaskError,
    TaskInfo,
)

if TYPE_CHECKING:
    from aiida_tasks.core import AiidaTasks

logger = logging.getLogger(__name__)

CORRELATION_HEADER = "x-correlation-id"
APPROVE_PAGE_CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


def create_app(core: AiidaTasks, tokens: Tokens) -> FastAPI:
    """Build the HTTP app. Endpoints are sync because the core blocks on the AiiDA worker."""
    app = FastAPI(title="aiida-tasks", version="0.0.1")
    approve_page = files("aiida_tasks").joinpath("approve_page.html").read_text(encoding="utf-8")

    def require(required: Principal):
        def dependency(authorization: str | None = Header(default=None)) -> Principal:
            principal = authenticate(authorization, tokens)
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
            if not permits(principal, required):
                raise TaskError(
                    [
                        Issue(
                            code="forbidden",
                            message=f"the {principal} token cannot perform this operation",
                            hint="approve, continue and stop need the approver token",
                        )
                    ],
                    status=403,
                )
            return principal

        return dependency

    agent_only = [Depends(require("agent"))]
    approver_only = [Depends(require("approver"))]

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
        principal = authenticate(request.headers.get("authorization"), tokens) or "none"
        response = await call_next(request)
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

    @app.post("/search_tasks", response_model=list[TaskInfo], dependencies=agent_only)
    def search_tasks(query: str | None = Body(default=None, embed=True)) -> list[TaskInfo]:
        return core.search_tasks(query)

    @app.post("/propose_run", response_model=ProposeResponse, dependencies=agent_only)
    def propose_run(plan: PlanSpec) -> ProposeResponse:
        return core.propose_run(plan)

    @app.get("/plans", response_model=list[ChainSummary], dependencies=agent_only)
    def list_chains(
        states: list[str] | None = Query(default=None),
        task_id: str | None = None,
        since: str | None = None,
        active: bool = False,
    ) -> list[ChainSummary]:
        return core.list_chains(states=states, task_id=task_id, since=since, active=active)

    @app.get("/plans/{plan_id}", response_model=CheckResponse, dependencies=agent_only)
    def check(plan_id: str) -> CheckResponse:
        return core.check(plan_id)

    @app.get("/plans/{plan_id}/proposal", response_model=ProposeResponse, dependencies=agent_only)
    def get_proposal(plan_id: str) -> ProposeResponse:
        return core.get_proposal(plan_id)

    @app.get("/results/{uuid}", response_model=Envelope | NodeDescriptor, dependencies=agent_only)
    def get_result(uuid: str) -> Envelope | NodeDescriptor:
        return core.get_result(uuid)

    @app.get("/results/{uuid}/series", dependencies=agent_only)
    def get_series(
        uuid: str,
        fmt: str = Query(default="series", alias="format"),
        view: str | None = None,
        max_frames: int | None = None,
        max_sites: int | None = None,
        kmin: float | None = None,
        kmax: float | None = None,
        dk: float | None = None,
        window: str | None = None,
        kweight: int | None = None,
        rmax: float | None = None,
    ) -> dict[str, Any]:
        """Plot-ready results series of an EXAFS ensemble archive.

        `format=series` (default) returns the JSON series; `format=vega-lite` returns one
        Vega-Lite spec for `view` (chi_k by default; chi_k, chi_r, sites or frames).
        `view` limits the series to the sections that view plots (format=series with no view
        returns sites and frames too). `max_frames` (1 to 50) and `max_sites` (1 to 100) cap the
        per-frame and per-site spectra, evenly subsampled; the defaults are 20 and 50.

        Fourier-transform parameters are optional; omit them all to use the archive's stored
        values. `kmin`, `kmax`, `dk` and `rmax` are floats (rmax at most 30 A), `window` is
        one of hanning, parzen, welch, gaussian, sine, kaiser, and `kweight` is an integer
        from 0 to 4. Supplied values recompute chi(R) and the k-weighting of chi(k), and the
        response sets `ft_params_source` to "request". Invalid values are 422 with one issue
        per problem, naming the field.
        """
        ft_params = {
            name: value
            for name, value in {
                "kmin": kmin,
                "kmax": kmax,
                "dk": dk,
                "window": window,
                "kweight": kweight,
                "rmax": rmax,
            }.items()
            if value is not None
        }
        return core.get_series(
            uuid,
            fmt=fmt,
            view=view,
            ft_params=ft_params or None,
            max_frames=max_frames,
            max_sites=max_sites,
        )

    @app.post("/plans/{plan_id}/approve", response_model=CheckResponse, dependencies=approver_only)
    def approve(plan_id: str) -> CheckResponse:
        return core.approve(plan_id)

    @app.post("/plans/{plan_id}/continue", response_model=CheckResponse, dependencies=approver_only)
    def continue_(
        plan_id: str, override_flags: list[str] | None = Body(default=None, embed=True)
    ) -> CheckResponse:
        return core.continue_(plan_id, override_flags=override_flags)

    @app.post("/plans/{plan_id}/stop", response_model=CheckResponse, dependencies=approver_only)
    def stop(plan_id: str) -> CheckResponse:
        return core.stop(plan_id)

    return app


def _error_response(status: int, issues: list[Issue]) -> JSONResponse:
    body = ErrorResponse(errors=issues).model_dump(mode="json")
    return JSONResponse(status_code=status, content=body)
