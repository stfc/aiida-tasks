"""MCP events (`io.modelcontextprotocol/events`, SEP-3415) of the MCP transport.

Serves `events/list` (the typed event catalog, one SEP-3415 descriptor per event: `name`,
`description`, `delivery`, `inputSchema`, `payloadSchema`), `events/poll` (one page of events after
a cursor) and `events/stream`. The feed is the plan store's event log, read through
`backend.what_changed` for one investigation (`arguments.investigation`) or `backend.events` for
everything. The cursor is the log's `seq`, so it is the same one `what_changed` and `events` use.
Calls to the backend run off the event loop.

`events/stream` has two forms. With `name` and no `timeout_seconds` it is the SEP-3415 push stream:
a long-lived request that sends `notifications/events/active`, then `notifications/events/event`
for each matching event and `notifications/events/heartbeat` while idle, on the request's own
response stream, until the client cancels. Otherwise it is a stateless poll that waits up to
`timeout_seconds` for the first matching event and returns that page.
"""

from __future__ import annotations

from typing import Any, Protocol

import anyio
import anyio.to_thread
from mcp import MCPError
from mcp.server.context import ServerRequestContext
from mcp.server.extension import Extension, MethodBinding
from mcp_types import INVALID_PARAMS, Notification, RequestParams
from pydantic import Field

from aiida_tasks.models import (
    EVENTS_DEFAULT_LIMIT,
    EVENTS_MAX_LIMIT,
    ErrorResponse,
    EventsResponse,
    PlanEvent,
    TaskError,
    WhatChanged,
)

EXTENSION_ID = "io.modelcontextprotocol/events"
NOTEBOOK_PREFIX = "notebook."
STATE_CHANGED = "workflow.state_changed"
INPUT_REQUIRED = "workflow.input_required"
COMPLETED = "workflow.completed"
FAILED = "workflow.failed"
NOTEBOOK_UPDATED = "notebook.updated"
NOTEBOOK_SAVED = "notebook.saved"
SUBSCRIPTION_ID_KEY = "io.modelcontextprotocol/subscriptionId"
DELIVERY = ["poll", "push"]
DEFAULT_HEARTBEAT_MS = 15_000
MIN_HEARTBEAT_MS = 100
MAX_HEARTBEAT_MS = 60_000

_Notification = Notification[dict[str, Any], str]

_ARGS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "investigation": {
            "type": "string",
            "description": "Only events of this investigation (its slug). Omit for all events.",
        }
    },
    "additionalProperties": False,
}

_PAYLOAD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "investigation": {"type": "string"},
        "plan_id": {"type": ["string", "null"]},
        "kind": {"type": "string"},
        "detail": {"type": "object", "additionalProperties": True},
        "approve_url": {"type": "string"},
    },
    "required": ["kind", "detail"],
    "additionalProperties": True,
}

EVENT_CATALOG: tuple[dict[str, Any], ...] = tuple(
    {
        "name": name,
        "description": description,
        "delivery": list(DELIVERY),
        "inputSchema": _ARGS_SCHEMA,
        "payloadSchema": _PAYLOAD_SCHEMA,
    }
    for name, description in (
        (STATE_CHANGED, "A plan or one of its steps moved to another state."),
        (
            INPUT_REQUIRED,
            "A plan needs a person: it was proposed and awaits approval, or it paused. "
            "Carries approve_url when known.",
        ),
        (COMPLETED, "A plan finished."),
        (FAILED, "A plan failed or was stopped."),
        (
            NOTEBOOK_UPDATED,
            "An investigation notebook was edited. Opt in: not in the default feed.",
        ),
        (
            NOTEBOOK_SAVED,
            "An investigation notebook snapshot was saved. Opt in: not in the default feed.",
        ),
    )
)
EVENT_NAMES = frozenset(entry["name"] for entry in EVENT_CATALOG)


class EventsBackend(Protocol):
    def events(self, after: int = 0, limit: int = EVENTS_DEFAULT_LIMIT) -> EventsResponse: ...

    def what_changed(
        self, investigation: str, after_seq: int = 0, limit: int = EVENTS_DEFAULT_LIMIT
    ) -> WhatChanged: ...


class EventsListParams(RequestParams):
    pass


class EventsPollParams(RequestParams):
    name: str | None = None
    arguments: dict[str, Any] | None = None
    cursor: str | None = None
    event: str | None = None
    events: list[str] | None = None
    args: dict[str, Any] | None = None
    after: str | int | None = None
    limit: int = Field(default=EVENTS_DEFAULT_LIMIT, ge=1, le=EVENTS_MAX_LIMIT)


class EventsStreamParams(EventsPollParams):
    timeout_seconds: float | None = Field(default=None, ge=0.0, le=30.0)
    poll_interval_seconds: float = Field(default=0.25, ge=0.05, le=5.0)
    heartbeat_ms: int | None = Field(default=None, ge=0)
    max_age_ms: int | None = Field(default=None, ge=0)


def classify(event: PlanEvent) -> str | None:
    """The typed MCP event of a log entry, or None for an investigation or session event."""
    kind = event.kind
    if kind in ("notebook_updated", NOTEBOOK_UPDATED):
        return NOTEBOOK_UPDATED
    if kind in ("notebook_saved", NOTEBOOK_SAVED):
        return NOTEBOOK_SAVED
    if event.plan_id is None:
        return None
    if kind == "proposed":
        return INPUT_REQUIRED
    if kind == "state_changed":
        to = event.detail.get("to")
        if to == "finished":
            return COMPLETED
        if to in ("failed", "stopped"):
            return FAILED
        if to in ("awaiting_approval", "paused") or event.detail.get("pause_code"):
            return INPUT_REQUIRED
    return STATE_CHANGED


def _invalid(message: str, data: Any = None) -> MCPError:
    return MCPError(code=INVALID_PARAMS, message=message, data=data)


def parse_cursor(after: str | int | None) -> int:
    """`after` as a non-negative `seq`: None and "" start from the beginning."""
    if after is None or after == "":
        return 0
    try:
        cursor = int(after)
    except ValueError:
        raise _invalid(f"invalid cursor {after!r}: expected a sequence number") from None
    if cursor < 0:
        raise _invalid(f"invalid cursor {after!r}: must be 0 or more")
    return cursor


def _investigation(params: EventsPollParams) -> str | None:
    value = (params.arguments or params.args or {}).get("investigation")
    if value is not None and not isinstance(value, str):
        raise _invalid("arguments.investigation must be a string")
    return value or None


def _wanted(params: EventsPollParams) -> frozenset[str] | None:
    """The event types asked for, or None for the default feed (workflow events only)."""
    names = {
        *(params.events or ()),
        *([params.event] if params.event else ()),
        *([params.name] if params.name else ()),
    }
    unknown = sorted(names - EVENT_NAMES)
    if unknown:
        raise _invalid(f"unknown event {unknown[0]!r}", {"known": sorted(EVENT_NAMES)})
    return frozenset(names) if names else None


class EventsExtension(Extension):
    identifier = EXTENSION_ID

    def __init__(self, backend: EventsBackend, approve_base_url: str | None = None) -> None:
        self._backend = backend
        self._approve_base = approve_base_url.rstrip("/") if approve_base_url else None

    def settings(self) -> dict[str, Any]:
        return {"poll": True, "stream": True}

    def methods(self) -> list[MethodBinding]:
        return [
            MethodBinding("events/list", EventsListParams, self._list),
            MethodBinding("events/poll", EventsPollParams, self._poll),
            MethodBinding("events/stream", EventsStreamParams, self._stream),
        ]

    async def _list(self, ctx: ServerRequestContext[Any, Any], params: Any) -> dict[str, Any]:
        return {"events": [dict(entry) for entry in EVENT_CATALOG]}

    async def _poll(
        self, ctx: ServerRequestContext[Any, Any], params: EventsPollParams
    ) -> dict[str, Any]:
        return await self._read(params)

    async def _stream(
        self, ctx: ServerRequestContext[Any, Any], params: EventsStreamParams
    ) -> dict[str, Any]:
        if params.name is not None and params.timeout_seconds is None:
            return await self._push(ctx, params)
        deadline = anyio.current_time() + (params.timeout_seconds or 0.0)
        while True:
            page = await self._read(params)
            now = anyio.current_time()
            if page["events"] or now >= deadline:
                return page
            params = params.model_copy(update={"after": page["cursor"]})
            if not page["hasMore"]:
                await anyio.sleep(min(params.poll_interval_seconds, deadline - now))

    async def _push(
        self, ctx: ServerRequestContext[Any, Any], params: EventsStreamParams
    ) -> dict[str, Any]:
        """The SEP-3415 push stream: runs until the client cancels or disconnects."""
        _wanted(params)
        investigation = _investigation(params)
        cursor = params.cursor if params.cursor not in (None, "") else params.after
        if cursor in (None, ""):
            after = await anyio.to_thread.run_sync(self._head, investigation)
        else:
            after = parse_cursor(cursor)
            await anyio.to_thread.run_sync(self._fetch, investigation, after, 1)
        heartbeat_ms = min(
            max(params.heartbeat_ms or DEFAULT_HEARTBEAT_MS, MIN_HEARTBEAT_MS), MAX_HEARTBEAT_MS
        )

        async def notify(method: str, body: dict[str, Any]) -> None:
            meta = {SUBSCRIPTION_ID_KEY: ctx.request_id}
            note = _Notification(method=method, params={**body, "_meta": meta})
            await ctx.session.send_notification(note, related_request_id=ctx.request_id)

        await notify(
            "notifications/events/active",
            {"cursor": str(after), "truncated": False, "heartbeatMs": heartbeat_ms},
        )
        last_sent = anyio.current_time()
        while True:
            page = await self._read(params.model_copy(update={"after": after, "cursor": None}))
            for item in page["events"]:
                await notify(
                    "notifications/events/event",
                    {
                        "eventId": item["id"],
                        "name": item["event"],
                        "timestamp": item["timestamp"],
                        "data": item["data"],
                        "cursor": item["id"],
                    },
                )
            after = int(page["cursor"])
            if page["events"]:
                last_sent = anyio.current_time()
            if page["hasMore"]:
                continue
            await anyio.sleep(params.poll_interval_seconds)
            now = anyio.current_time()
            if now - last_sent >= heartbeat_ms / 1000:
                await notify("notifications/events/heartbeat", {"cursor": str(after)})
                last_sent = now

    def _head(self, investigation: str | None) -> int:
        """The seq of the newest event: where a stream with no cursor starts ("from now")."""
        after = 0
        while True:
            page = self._fetch(investigation, after, EVENTS_MAX_LIMIT)
            after = page.next_after
            if len(page.events) < EVENTS_MAX_LIMIT:
                return after

    async def _read(self, params: EventsPollParams) -> dict[str, Any]:
        after = parse_cursor(params.after if params.after is not None else params.cursor)
        wanted = _wanted(params)
        investigation = _investigation(params)
        page = await anyio.to_thread.run_sync(self._fetch, investigation, after, params.limit)
        items = []
        for event in page.events:
            name = classify(event)
            if name is None or not self._matches(name, wanted):
                continue
            items.append(self._item(event, name, investigation))
        return {
            "events": items,
            "cursor": str(page.next_after),
            "hasMore": len(page.events) >= params.limit,
        }

    def _fetch(
        self, investigation: str | None, after: int, limit: int
    ) -> EventsResponse | WhatChanged:
        try:
            if investigation:
                return self._backend.what_changed(investigation, after, limit)
            return self._backend.events(after, limit)
        except TaskError as exc:
            raise _invalid(
                "; ".join(issue.message for issue in exc.issues),
                ErrorResponse(errors=exc.issues).model_dump(mode="json"),
            ) from exc

    @staticmethod
    def _matches(name: str, wanted: frozenset[str] | None) -> bool:
        if wanted is None:
            return not name.startswith(NOTEBOOK_PREFIX)
        return name in wanted

    def _item(self, event: PlanEvent, name: str, investigation: str | None) -> dict[str, Any]:
        scope = investigation or event.investigation
        data: dict[str, Any] = {
            **({"investigation": scope} if scope else {}),
            "plan_id": event.plan_id,
            "kind": event.kind,
            "detail": event.detail,
        }
        if name == INPUT_REQUIRED and self._approve_base and event.plan_id:
            data["approve_url"] = f"{self._approve_base}/approve/{event.plan_id}"
        return {
            "id": str(event.seq),
            "seq": event.seq,
            "event": name,
            "timestamp": event.at,
            "data": data,
        }


def build_events_extension(
    backend: EventsBackend, approve_base_url: str | None = None
) -> EventsExtension:
    return EventsExtension(backend, approve_base_url)
