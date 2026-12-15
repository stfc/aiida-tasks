"""Synchronous HTTP client for the aiida-tasks service, mirroring the API.

Method names and routes come from `ops.py`: each method sends the operation's verb and path.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx
from pydantic import ValidationError

from aiida_tasks.models import (
    CHAINS_DEFAULT_LIMIT,
    CLIENT_HEADER,
    DEFAULT_APPROVER_NAME,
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
    ProposeResponse,
    ReloadResponse,
    SearchTasksRequest,
    Session,
    SessionEnd,
    SessionStart,
    TaskDetail,
    TaskError,
    TaskInfo,
    WhatChanged,
)
from aiida_tasks.ops import by_name


class TasksClient:
    """Calls the HTTP API with one bearer token. Errors are raised as `TaskError`.

    `transport` is for tests (for example an `httpx.MockTransport` over the app). `via` names the
    kind of client in `CLIENT_HEADER` (`models.APPROVED_VIA_CLI` for the command line), which the
    service records as `approved_via` on an approval.
    """

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 60.0,
        via: str | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {token}"}
        if via is not None:
            headers[CLIENT_HEADER] = via
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers=headers,
            transport=transport,
            timeout=timeout,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> TasksClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def search_tasks(
        self, query: str | None = None, detail: TaskDetail = "summary"
    ) -> list[TaskInfo]:
        body = SearchTasksRequest(query=query, detail=detail).model_dump(mode="json")
        data = self._call("search_tasks", json=body)
        return [TaskInfo.model_validate(item) for item in data]

    def propose_run(self, plan: PlanSpec) -> ProposeResponse:
        data = self._call("propose_run", json=plan.model_dump(mode="json"))
        return ProposeResponse.model_validate(data)

    def check(self, plan_id: str) -> CheckResponse:
        data = self._call("check", plan_id=plan_id)
        return CheckResponse.model_validate(data)

    def get_proposal(self, plan_id: str, include_cifs: bool = False) -> ProposeResponse:
        params = {"include_cifs": True} if include_cifs else None
        data = self._call("get_proposal", plan_id=plan_id, params=params)
        return ProposeResponse.model_validate(data)

    def advance(self, plan_id: str) -> CheckResponse:
        data = self._call("advance", plan_id=plan_id)
        return CheckResponse.model_validate(data)

    def plan_events(
        self, plan_id: str, after: int = 0, limit: int = EVENTS_DEFAULT_LIMIT
    ) -> EventsResponse:
        data = self._call(
            "plan_events", params={"after": after, "limit": limit}, plan_id=plan_id
        )
        return EventsResponse.model_validate(data)

    def events(self, after: int = 0, limit: int = EVENTS_DEFAULT_LIMIT) -> EventsResponse:
        data = self._call("events", params={"after": after, "limit": limit})
        return EventsResponse.model_validate(data)

    def list_chains(
        self,
        states: list[str] | None = None,
        task_id: str | None = None,
        since: str | None = None,
        active: bool = False,
        investigation: str | None = None,
        element: str | None = None,
        query: str | None = None,
        limit: int = CHAINS_DEFAULT_LIMIT,
    ) -> list[ChainSummary]:
        params: dict[str, Any] = {"active": active, "limit": limit}
        if states is not None:
            params["states"] = states
        if task_id is not None:
            params["task_id"] = task_id
        if since is not None:
            params["since"] = since
        if investigation is not None:
            params["investigation"] = investigation
        if element is not None:
            params["element"] = element
        if query is not None:
            params["query"] = query
        data = self._call("list_chains", params=params)
        return [ChainSummary.model_validate(item) for item in data]

    def capabilities(self) -> Capabilities:
        return Capabilities.model_validate(self._call("capabilities"))

    def create_investigation(self, spec: InvestigationSpec) -> Investigation:
        data = self._call("create_investigation", json=spec.model_dump(mode="json"))
        return Investigation.model_validate(data)

    def list_investigations(self) -> list[Investigation]:
        data = self._call("list_investigations")
        return [Investigation.model_validate(item) for item in data]

    def get_investigation(self, slug: str) -> Investigation:
        return Investigation.model_validate(self._call("get_investigation", slug=slug))

    def update_investigation(self, slug: str, update: InvestigationUpdate) -> Investigation:
        data = self._call(
            "update_investigation", slug=slug, json=update.model_dump(mode="json")
        )
        return Investigation.model_validate(data)

    def session_start(self, start: SessionStart) -> Session:
        data = self._call("session_start", json=start.model_dump(mode="json"))
        return Session.model_validate(data)

    def session_end(self, session_id: str, transcript: str | None = None) -> Session:
        body = SessionEnd(transcript=transcript).model_dump(mode="json")
        return Session.model_validate(self._call("session_end", session_id=session_id, json=body))

    def what_changed(
        self,
        investigation: str,
        after_seq: int = 0,
        limit: int = EVENTS_DEFAULT_LIMIT,
        session_id: str | None = None,
    ) -> WhatChanged:
        data = self._call(
            "what_changed",
            params={"after_seq": after_seq, "limit": limit, "session_id": session_id},
            slug=investigation,
        )
        return WhatChanged.model_validate(data)

    def get_result(self, uuid: str) -> Envelope | NodeDescriptor:
        data = self._call("get_result", uuid=uuid)
        if "task_id" in data:
            return Envelope.model_validate(data)
        return NodeDescriptor.model_validate(data)

    def get_view(
        self, uuid: str, name: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        data: dict[str, Any] = self._call("get_view", uuid=uuid, name=name, params=params)
        return data

    def approve(
        self, plan_id: str, approver_name: str = DEFAULT_APPROVER_NAME
    ) -> CheckResponse:
        body = ApproveRequest(approver_name=approver_name).model_dump(mode="json")
        return CheckResponse.model_validate(self._call("approve", plan_id=plan_id, json=body))

    def continue_(
        self,
        plan_id: str,
        override_flags: list[str] | None = None,
        approver_name: str = DEFAULT_APPROVER_NAME,
    ) -> CheckResponse:
        body = ContinueRequest(override_flags=override_flags, approver_name=approver_name)
        data = self._call("continue_", plan_id=plan_id, json=body.model_dump(mode="json"))
        return CheckResponse.model_validate(data)

    def stop(self, plan_id: str) -> CheckResponse:
        data = self._call("stop", plan_id=plan_id)
        return CheckResponse.model_validate(data)

    def reload(self) -> ReloadResponse:
        return ReloadResponse.model_validate(self._call("reload"))

    def _call(
        self,
        operation: str,
        *,
        json: Any = None,
        params: dict[str, Any] | None = None,
        **path_values: str,
    ) -> Any:
        op = by_name(operation)
        segments = {key: quote(str(value), safe="") for key, value in path_values.items()}
        query = {key: value for key, value in (params or {}).items() if value is not None}
        response = self._http.request(
            op.method, op.path.format(**segments), json=json, params=query or None
        )
        if response.is_success:
            return response.json()
        raise _task_error(response)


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
