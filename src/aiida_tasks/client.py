"""Synchronous HTTP client for the aiida-tasks service, mirroring the core API."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx
from pydantic import ValidationError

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


class TasksClient:
    """Calls the HTTP API with one bearer token. Errors are raised as `TaskError`.

    `transport` is for tests (for example an `httpx.MockTransport` over the app).
    """

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {token}"},
            transport=transport,
            timeout=timeout,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> TasksClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def search_tasks(self, query: str | None = None) -> list[TaskInfo]:
        data = self._request("POST", "/search_tasks", json={"query": query})
        return [TaskInfo.model_validate(item) for item in data]

    def propose_run(self, plan: PlanSpec) -> ProposeResponse:
        data = self._request("POST", "/propose_run", json=plan.model_dump(mode="json"))
        return ProposeResponse.model_validate(data)

    def check(self, plan_id: str) -> CheckResponse:
        data = self._request("GET", f"/plans/{_segment(plan_id)}")
        return CheckResponse.model_validate(data)

    def get_proposal(self, plan_id: str) -> ProposeResponse:
        data = self._request("GET", f"/plans/{_segment(plan_id)}/proposal")
        return ProposeResponse.model_validate(data)

    def list_chains(
        self,
        states: list[str] | None = None,
        task_id: str | None = None,
        since: str | None = None,
        active: bool = False,
    ) -> list[ChainSummary]:
        params: dict[str, Any] = {"active": active}
        if states is not None:
            params["states"] = states
        if task_id is not None:
            params["task_id"] = task_id
        if since is not None:
            params["since"] = since
        data = self._request("GET", "/plans", params=params)
        return [ChainSummary.model_validate(item) for item in data]

    def get_result(self, uuid: str) -> Envelope | NodeDescriptor:
        data = self._request("GET", f"/results/{_segment(uuid)}")
        if "task_id" in data:
            return Envelope.model_validate(data)
        return NodeDescriptor.model_validate(data)

    def get_series(
        self,
        uuid: str,
        fmt: str = "series",
        view: str | None = None,
        ft_params: dict[str, Any] | None = None,
        max_frames: int | None = None,
        max_sites: int | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"format": fmt}
        if view is not None:
            params["view"] = view
        params.update({k: v for k, v in (ft_params or {}).items() if v is not None})
        if max_frames is not None:
            params["max_frames"] = max_frames
        if max_sites is not None:
            params["max_sites"] = max_sites
        data: dict[str, Any] = self._request(
            "GET", f"/results/{_segment(uuid)}/series", params=params
        )
        return data

    def approve(self, plan_id: str) -> CheckResponse:
        data = self._request("POST", f"/plans/{_segment(plan_id)}/approve")
        return CheckResponse.model_validate(data)

    def continue_(self, plan_id: str, override_flags: list[str] | None = None) -> CheckResponse:
        data = self._request(
            "POST",
            f"/plans/{_segment(plan_id)}/continue",
            json={"override_flags": override_flags},
        )
        return CheckResponse.model_validate(data)

    def stop(self, plan_id: str) -> CheckResponse:
        data = self._request("POST", f"/plans/{_segment(plan_id)}/stop")
        return CheckResponse.model_validate(data)

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._http.request(method, path, **kwargs)
        if response.is_success:
            return response.json()
        raise _task_error(response)


def _segment(value: str) -> str:
    return quote(value, safe="")


def _task_error(response: httpx.Response) -> TaskError:
    try:
        issues = ErrorResponse.model_validate(response.json()).errors
    except (ValueError, ValidationError):
        issues = [
            Issue(
                code="http_error",
                message=f"HTTP {response.status_code}: {response.text[:200]}",
            )
        ]
    return TaskError(issues, status=response.status_code)
