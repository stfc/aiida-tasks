"""`io.modelcontextprotocol/events` and `io.modelcontextprotocol/tasks` over real Streamable HTTP:
a client talks to `assemble_app` through an in-process ASGI transport."""

from __future__ import annotations

import contextlib
import time
from typing import Any

import anyio
import httpx2
import pytest
from mcp import Client, MCPError
from mcp.client.streamable_http import streamable_http_client
from mcp_types import INVALID_PARAMS, INVALID_REQUEST, Request, RequestParams, Result
from pydantic import ConfigDict, Field
from transport_fakes import make_tokens

from aiida_tasks.models import (
    CheckResponse,
    EventsResponse,
    Issue,
    PlanEvent,
    TaskError,
    WhatChanged,
)
from aiida_tasks.service import assemble_app

BASE_URL = "http://127.0.0.1:8765"
APPROVE_URL = "https://approve.example"
PLAN_A = "plan_aaaaaaaaaaaa"
PLAN_B = "plan_bbbbbbbbbbbb"
ALL_EVENTS = {
    "workflow.state_changed",
    "workflow.input_required",
    "workflow.completed",
    "workflow.failed",
    "notebook.updated",
    "notebook.saved",
}


def _event(seq: int, kind: str, plan_id: str | None, investigation: str, **detail: Any):
    # model_construct: notebook kinds are not in the log's EventKind yet.
    return PlanEvent.model_construct(
        seq=seq,
        plan_id=plan_id,
        investigation=investigation,
        kind=kind,
        at=f"2026-11-05T10:00:{seq:02d}+00:00",
        detail=detail,
    )


def event_log() -> list[PlanEvent]:
    return [
        _event(1, "proposed", PLAN_A, "inv-a"),
        _event(2, "investigation_created", None, "inv-a"),
        _event(
            3, "state_changed", PLAN_A, "inv-a", **{"from": "awaiting_approval", "to": "running"}
        ),
        _event(4, "state_changed", PLAN_A, "inv-a", to="paused", pause_code="flags"),
        _event(5, "state_changed", PLAN_A, "inv-a", to="finished"),
        _event(6, "state_changed", PLAN_B, "inv-b", to="failed"),
        _event(7, "session_started", None, "inv-b"),
        _event(8, "state_changed", PLAN_B, "inv-b", to="stopped"),
        _event(9, "superseded", PLAN_B, "inv-b"),
        _event(10, "notebook_updated", None, "inv-a", path="notes.md"),
        _event(11, "notebook_saved", None, "inv-a"),
    ]


class EventBackend:
    """Duck-typed backend: a growing event log, `check`, and nothing else the events need."""

    def __init__(self) -> None:
        self.log = event_log()
        self.states = {PLAN_A: "paused", PLAN_B: "stopped"}
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def _page(self, after: int, limit: int, investigation: str | None = None):
        rows = [
            e
            for e in self.log
            if e.seq > after and (investigation is None or e.investigation == investigation)
        ][:limit]
        return rows, rows[-1].seq if rows else after

    def events(self, after: int = 0, limit: int = 100) -> EventsResponse:
        self.calls.append(("events", (after, limit)))
        rows, cursor = self._page(after, limit)
        return EventsResponse(events=rows, next_after=cursor)

    def what_changed(
        self, investigation: str, after_seq: int = 0, limit: int = 100, session_id=None
    ) -> WhatChanged:
        self.calls.append(("what_changed", (investigation, after_seq, limit)))
        if investigation not in ("inv-a", "inv-b"):
            raise TaskError(
                [Issue(code="unknown_investigation", message=f"no investigation {investigation}")],
                status=404,
            )
        rows, cursor = self._page(after_seq, limit, investigation)
        return WhatChanged(investigation=investigation, events=rows, next_after=cursor)

    def check(self, plan_id: str) -> CheckResponse:
        if plan_id not in self.states:
            raise TaskError([Issue(code="unknown_plan", message=f"no plan {plan_id}")], status=404)
        paused = self.states[plan_id] == "paused"
        return CheckResponse(
            plan_id=plan_id,
            state=self.states[plan_id],
            steps=[],
            pause_reason="flags failed" if paused else None,
            pause_code="flags" if paused else None,
            taskset_hash="abc",
            correlation_id="corr",
        )


class _Params(RequestParams):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class _Call(Request[_Params, str]):
    method: str


class _Reply(Result):
    model_config = ConfigDict(extra="allow")


class _Page(Result):
    """What goldilocks-agent's `McpClient` reads from `events/list` and `events/poll`."""

    events: list[dict[str, Any]] = Field(default_factory=list)
    cursor: str | None = None
    has_more: bool = False


@contextlib.asynccontextmanager
async def connected(backend: EventBackend, tmp_path, **client_kwargs: Any):
    app = assemble_app(
        backend, make_tokens(tmp_path), base_url=BASE_URL, approve_base_url=APPROVE_URL
    )
    async with app.router.lifespan_context(app):
        http = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            base_url=BASE_URL,
            headers={"Authorization": "Bearer agent-secret"},
        )
        async with http:
            transport = streamable_http_client(f"{BASE_URL}/mcp/", http_client=http)
            async with Client(transport, **client_kwargs) as client:
                yield client


async def call(client: Client, method: str, **params: Any) -> _Page:
    return await client.session.send_request(_Call(method=method, params=_Params(**params)), _Page)


def run(tmp_path, body, backend: EventBackend | None = None, **client_kwargs: Any):
    backend = backend or EventBackend()

    async def main():
        async with connected(backend, tmp_path, **client_kwargs) as client:
            return await body(client)

    return anyio.run(main)


def names(page: _Page) -> list[str]:
    return [e["event"] for e in page.events]


def seqs(page: _Page) -> list[int]:
    return [e["seq"] for e in page.events]


def test_the_server_advertises_the_events_and_tasks_extensions(tmp_path):
    async def body(client):
        return client.server_capabilities.extensions

    extensions = run(tmp_path, body)
    assert extensions["io.modelcontextprotocol/events"] == {"poll": True, "stream": True}
    assert "io.modelcontextprotocol/tasks" in extensions
    assert "io.modelcontextprotocol/ui" in extensions


def test_a_handshake_era_client_can_poll_too(tmp_path):
    async def body(client):
        return await call(client, "events/poll", args={"investigation": "inv-b"}, limit=2)

    page = run(tmp_path, body, mode="legacy")
    assert names(page) == ["workflow.failed"]
    assert (page.cursor, page.has_more) == ("7", True)


def test_events_list_describes_the_six_typed_events_with_an_investigation_argument(tmp_path):
    async def body(client):
        return await call(client, "events/list")

    listed = run(tmp_path, body).events
    assert {e["event"] for e in listed} == ALL_EVENTS
    for entry in listed:
        assert entry["description"]
        schema = entry["argsSchema"]
        assert schema["type"] == "object"
        assert schema["properties"]["investigation"]["type"] == "string"
        assert "required" not in schema


def test_poll_types_events_and_leaves_notebook_events_out_by_default(tmp_path):
    async def body(client):
        return await call(client, "events/poll", after="0")

    page = run(tmp_path, body)
    assert names(page) == [
        "workflow.input_required",
        "workflow.state_changed",
        "workflow.input_required",
        "workflow.completed",
        "workflow.failed",
        "workflow.failed",
        "workflow.state_changed",
    ]
    assert seqs(page) == [1, 3, 4, 5, 6, 8, 9]
    assert page.cursor == "11"
    assert page.has_more is False


def test_poll_events_have_the_documented_shape_and_an_approve_url_on_input_required(tmp_path):
    async def body(client):
        return await call(client, "events/poll", args={"investigation": "inv-a"})

    page = run(tmp_path, body)
    first, second, third = page.events[:3]
    assert first == {
        "id": "1",
        "seq": 1,
        "event": "workflow.input_required",
        "timestamp": "2026-11-05T10:00:01+00:00",
        "data": {
            "investigation": "inv-a",
            "plan_id": PLAN_A,
            "kind": "proposed",
            "detail": {},
            "approve_url": f"{APPROVE_URL}/approve/{PLAN_A}",
        },
    }
    assert "approve_url" not in second["data"]
    assert second["data"]["detail"] == {"from": "awaiting_approval", "to": "running"}
    assert third["event"] == "workflow.input_required"
    assert third["data"]["detail"]["pause_code"] == "flags"
    assert third["data"]["approve_url"].endswith(f"/approve/{PLAN_A}")


def test_poll_filters_by_investigation(tmp_path):
    backend = EventBackend()

    async def body(client):
        a = await call(client, "events/poll", args={"investigation": "inv-a"})
        b = await call(client, "events/poll", args={"investigation": "inv-b"})
        return a, b

    a, b = run(tmp_path, body, backend)
    assert {e["data"]["plan_id"] for e in a.events} == {PLAN_A}
    assert {e["data"]["plan_id"] for e in b.events} == {PLAN_B}
    assert [name for name, _ in backend.calls] == ["what_changed", "what_changed"]


def test_poll_without_an_investigation_reads_the_whole_log(tmp_path):
    backend = EventBackend()

    async def body(client):
        return await call(client, "events/poll")

    run(tmp_path, body, backend)
    assert backend.calls == [("events", (0, 100))]


def test_poll_filters_by_event_type_with_event_and_with_events(tmp_path):
    async def body(client):
        one = await call(client, "events/poll", event="workflow.failed")
        several = await call(
            client, "events/poll", events=["workflow.completed", "workflow.failed"]
        )
        state = await call(client, "events/poll", events=["workflow.state_changed"])
        return one, several, state

    one, several, state = run(tmp_path, body)
    assert seqs(one) == [6, 8]
    assert seqs(several) == [5, 6, 8]
    assert seqs(state) == [3, 9]


def test_poll_includes_notebook_events_only_when_asked_for(tmp_path):
    async def body(client):
        notebook = await call(client, "events/poll", events=["notebook.updated", "notebook.saved"])
        saved = await call(client, "events/poll", event="notebook.saved")
        return notebook, saved

    notebook, saved = run(tmp_path, body)
    assert names(notebook) == ["notebook.updated", "notebook.saved"]
    assert notebook.events[0]["data"] == {
        "investigation": "inv-a",
        "plan_id": None,
        "kind": "notebook_updated",
        "detail": {"path": "notes.md"},
    }
    assert names(saved) == ["notebook.saved"]


def test_the_cursor_is_monotonic_and_pages_until_has_more_is_false(tmp_path):
    async def body(client):
        pages, after = [], "0"
        while True:
            page = await call(client, "events/poll", after=after, limit=3)
            pages.append(page)
            if not page.has_more:
                return pages
            after = page.cursor

    pages = run(tmp_path, body)
    cursors = [int(p.cursor) for p in pages]
    assert cursors == sorted(set(cursors))
    assert [p.has_more for p in pages] == [True, True, True, False]
    assert sorted(s for p in pages for s in seqs(p)) == [1, 3, 4, 5, 6, 8, 9]


def test_the_cursor_moves_past_events_a_filter_drops_and_stays_put_when_nothing_is_new(tmp_path):
    async def body(client):
        filtered = await call(client, "events/poll", event="workflow.completed", limit=2)
        caught_up = await call(client, "events/poll", after="11")
        return filtered, caught_up

    filtered, caught_up = run(tmp_path, body)
    assert filtered.events == [] and filtered.cursor == "2" and filtered.has_more is True
    assert caught_up.events == [] and caught_up.cursor == "11" and caught_up.has_more is False


@pytest.mark.parametrize("after", ["-1", -5, "abc"])
def test_an_invalid_cursor_is_an_invalid_params_error(after, tmp_path):
    async def body(client):
        with pytest.raises(MCPError) as caught:
            await call(client, "events/poll", after=after)
        return caught.value.code

    assert run(tmp_path, body) == INVALID_PARAMS


def test_an_unknown_event_type_or_investigation_is_an_invalid_params_error(tmp_path):
    async def body(client):
        codes = []
        for params in (
            {"event": "workflow.exploded"},
            {"args": {"investigation": "nope"}},
            {"args": {"investigation": 7}},
            {"limit": 0},
        ):
            with pytest.raises(MCPError) as caught:
                await call(client, "events/poll", **params)
            codes.append(caught.value.code)
        return codes

    assert run(tmp_path, body) == [INVALID_PARAMS] * 4


def test_stream_returns_at_once_when_events_exist(tmp_path):
    async def body(client):
        started = time.monotonic()
        page = await call(client, "events/stream", timeout_seconds=20)
        return page, time.monotonic() - started

    page, elapsed = run(tmp_path, body)
    assert seqs(page) == [1, 3, 4, 5, 6, 8, 9]
    assert elapsed < 5


def test_stream_without_a_timeout_is_a_poll(tmp_path):
    async def body(client):
        return await call(client, "events/stream", after="11")

    page = run(tmp_path, body)
    assert (page.events, page.cursor, page.has_more) == ([], "11", False)


def test_stream_wakes_when_a_new_event_arrives_during_the_wait(tmp_path):
    backend = EventBackend()

    async def body(client):
        async def publish():
            await anyio.sleep(0.4)
            backend.log.append(_event(12, "state_changed", PLAN_A, "inv-a", to="finished"))

        async with anyio.create_task_group() as tg:
            tg.start_soon(publish)
            started = time.monotonic()
            page = await call(
                client,
                "events/stream",
                after="11",
                args={"investigation": "inv-a"},
                events=["workflow.completed"],
                timeoutSeconds=10,
                pollIntervalSeconds=0.05,
            )
            return page, time.monotonic() - started

    page, elapsed = run(tmp_path, body, backend)
    assert seqs(page) == [12]
    assert names(page) == ["workflow.completed"]
    assert page.cursor == "12"
    assert 0.3 < elapsed < 5


def test_stream_ignores_unmatched_events_and_returns_empty_at_the_timeout(tmp_path):
    backend = EventBackend()

    async def body(client):
        async def publish():
            await anyio.sleep(0.2)
            backend.log.append(_event(12, "state_changed", PLAN_A, "inv-a", to="running"))

        async with anyio.create_task_group() as tg:
            tg.start_soon(publish)
            started = time.monotonic()
            page = await call(
                client,
                "events/stream",
                after="11",
                event="workflow.failed",
                timeoutSeconds=0.8,
                pollIntervalSeconds=0.05,
            )
            return page, time.monotonic() - started

    page, elapsed = run(tmp_path, body, backend)
    assert page.events == []
    assert page.cursor == "12"
    assert elapsed >= 0.7


def test_a_goldilocks_style_client_reads_the_feed(tmp_path):
    async def body(client):
        page = await call(client, "events/poll", args={"investigation": "inv-a"}, after="0")
        return page

    page = run(tmp_path, body)
    assert isinstance(page.cursor, str)
    assert all({"id", "seq", "event", "timestamp", "data"} <= set(e) for e in page.events)
    assert all(int(e["id"]) == e["seq"] for e in page.events)


# ---- io.modelcontextprotocol/tasks ----


async def task_call(client: Client, method: str, task_id: str):
    return await client.session.send_request(
        _Call(method=method, params=_Params(taskId=task_id)), _Reply
    )


def test_tasks_get_reports_the_plan_state_as_a_task_status(tmp_path):
    async def body(client):
        paused = await task_call(client, "tasks/get", PLAN_A)
        stopped = await task_call(client, "tasks/get", PLAN_B)
        return paused.model_extra, stopped.model_extra

    paused, stopped = run(tmp_path, body)
    assert (paused["taskId"], paused["status"]) == (PLAN_A, "input_required")
    assert paused["statusMessage"] == "flags failed"
    assert (stopped["taskId"], stopped["status"]) == (PLAN_B, "cancelled")


def test_tasks_result_is_the_check_reply(tmp_path):
    async def body(client):
        return (await task_call(client, "tasks/result", PLAN_A)).model_extra

    result = run(tmp_path, body)
    assert result["plan_id"] == PLAN_A
    assert result["state"] == "paused"
    assert result["pause_code"] == "flags"


def test_tasks_cancel_is_refused_and_points_at_the_approval_page(tmp_path):
    async def body(client):
        with pytest.raises(MCPError) as caught:
            await task_call(client, "tasks/cancel", PLAN_A)
        return caught.value

    error = run(tmp_path, body)
    assert error.code == INVALID_REQUEST
    assert error.data == {"approve_url": f"{APPROVE_URL}/approve/{PLAN_A}"}


def test_tasks_get_of_an_unknown_plan_is_an_invalid_params_error(tmp_path):
    async def body(client):
        with pytest.raises(MCPError) as caught:
            await task_call(client, "tasks/get", "plan_000000000000")
        return caught.value.code

    assert run(tmp_path, body) == INVALID_PARAMS
