"""MCP tasks (`io.modelcontextprotocol/tasks`, SEP-2663) of the MCP transport.

A plan is the task, and its `plan_id` the task id. `tasks/get` reports the plan's state in task
vocabulary and `tasks/result` returns its `check` reply. `tasks/cancel` is always refused: stopping
a plan is a person's act on the approval page, never an agent's.
"""

from __future__ import annotations

from typing import Any, Protocol

import anyio.to_thread
from mcp import MCPError
from mcp.server.context import ServerRequestContext
from mcp.server.extension import Extension, MethodBinding
from mcp_types import INVALID_PARAMS, INVALID_REQUEST, RequestParams

from aiida_tasks.models import CheckResponse, ErrorResponse, TaskError

EXTENSION_ID = "io.modelcontextprotocol/tasks"
POLL_INTERVAL_MS = 30_000

TASK_STATUS = {
    "awaiting_approval": "input_required",
    "paused": "input_required",
    "running": "working",
    "finished": "completed",
    "failed": "failed",
    "stopped": "cancelled",
    "superseded": "cancelled",
}


class TasksBackend(Protocol):
    def check(self, plan_id: str) -> CheckResponse: ...


class TaskIdParams(RequestParams):
    task_id: str


class TasksExtension(Extension):
    identifier = EXTENSION_ID

    def __init__(self, backend: TasksBackend, approve_base_url: str | None = None) -> None:
        self._backend = backend
        self._approve_base = approve_base_url.rstrip("/") if approve_base_url else None

    def settings(self) -> dict[str, Any]:
        return {"get": True, "result": True, "cancel": False}

    def methods(self) -> list[MethodBinding]:
        return [
            MethodBinding("tasks/get", TaskIdParams, self._get),
            MethodBinding("tasks/result", TaskIdParams, self._result),
            MethodBinding("tasks/cancel", TaskIdParams, self._cancel),
        ]

    async def _check(self, task_id: str) -> CheckResponse:
        try:
            return await anyio.to_thread.run_sync(self._backend.check, task_id)
        except TaskError as exc:
            raise MCPError(
                code=INVALID_PARAMS,
                message="; ".join(issue.message for issue in exc.issues),
                data=ErrorResponse(errors=exc.issues).model_dump(mode="json"),
            ) from exc

    async def _get(
        self, ctx: ServerRequestContext[Any, Any], params: TaskIdParams
    ) -> dict[str, Any]:
        check = await self._check(params.task_id)
        return {
            "taskId": check.plan_id,
            "status": TASK_STATUS[check.state],
            "statusMessage": check.pause_reason or check.state,
            "ttl": None,
            "pollInterval": POLL_INTERVAL_MS,
        }

    async def _result(
        self, ctx: ServerRequestContext[Any, Any], params: TaskIdParams
    ) -> dict[str, Any]:
        check = await self._check(params.task_id)
        return check.model_dump(mode="json")

    async def _cancel(
        self, ctx: ServerRequestContext[Any, Any], params: TaskIdParams
    ) -> dict[str, Any]:
        url = f"{self._approve_base}/approve/{params.task_id}" if self._approve_base else None
        where = f" at {url}" if url else " on the approval page"
        raise MCPError(
            code=INVALID_REQUEST,
            message=f"an agent cannot cancel a plan: a person stops it{where}",
            data={"approve_url": url} if url else None,
        )


def build_tasks_extension(
    backend: TasksBackend, approve_base_url: str | None = None
) -> TasksExtension:
    return TasksExtension(backend, approve_base_url)
