from __future__ import annotations

import json
from typing import Any

import anyio
from mcp import Client
from starlette.testclient import TestClient
from stubs import INVESTIGATION

from aiida_tasks.auth import Tokens, hash_token
from aiida_tasks.models import (
    PAUSE_CODES,
    Capabilities,
    ChainSummary,
    CheckResponse,
    Envelope,
    EventsResponse,
    Investigation,
    InvestigationSpec,
    InvestigationUpdate,
    Issue,
    PlanEvent,
    PlanSpec,
    ProposeResponse,
    ResolvedStep,
    Session,
    SessionStart,
    TaskError,
    TaskInfo,
    WhatChanged,
)
from aiida_tasks.ops import agent_ops, approver_ops
from aiida_tasks.transports.mcp import build_mcp, mounted_app

PLAN_ID = "plan_0a1b2c3d4e5f"
SESSION_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
TOKENS = Tokens(agent="agent-secret-token", approver_sha256=hash_token("approver-secret-token"))
TOOL_NAMES = {op.mcp_name for op in agent_ops() if op.mcp_name is not None}
APP_ONLY_TOOL_NAMES = {"approve_from_app"}


class FakeBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.propose_error: TaskError | None = None

    def search_tasks(self, query: str | None = None, detail: str = "summary") -> list[TaskInfo]:
        self.calls.append(("search_tasks", (query, detail)))
        full = detail == "full"
        return [
            TaskInfo(
                id="mlip.md.v1",
                version=1,
                description="MLIP molecular dynamics",
                usage="Runs MD with the MLIP; chain it into the EXAFS task." if full else None,
                examples=(
                    [{"task_id": "mlip.md.v1", "version": 1, "inputs": {"steps": 100}}]
                    if full
                    else None
                ),
                fingerprint="f" * 16,
                targets=["gpu"],
                input_schema={"type": "object"} if full else None,
                outputs={"traj_output": "TrajectoryData"},
            ),
            TaskInfo(
                id="exafs.ensemble.v1",
                version=1,
                description="Ensemble-averaged EXAFS",
                usage="" if full else None,
                examples=[] if full else None,
                fingerprint="e" * 16,
                targets=["gpu"],
                input_schema={"type": "object"} if full else None,
                outputs={"archive": "ExafsArchiveData"},
            ),
        ]

    def propose_run(self, plan: PlanSpec) -> ProposeResponse:
        self.calls.append(("propose_run", plan))
        if self.propose_error is not None:
            raise self.propose_error
        return ProposeResponse(
            plan_id=PLAN_ID,
            approve_url=f"http://127.0.0.1:8765/approve/{PLAN_ID}",
            state="awaiting_approval",
            steps=[
                ResolvedStep(
                    index=0,
                    task_id=plan.steps[0].task_id,
                    version=plan.steps[0].version,
                    target="gpu",
                    inputs=plan.steps[0].inputs,
                    fingerprint="f" * 16,
                )
            ],
            taskset_hash="abc",
            correlation_id=plan.correlation_id or "none",
            investigation=plan.investigation,
        )

    def check(self, plan_id: str) -> CheckResponse:
        self.calls.append(("check", plan_id))
        return CheckResponse(
            plan_id=plan_id,
            state="awaiting_approval",
            steps=[],
            taskset_hash="abc",
            correlation_id="none",
        )

    def get_proposal(self, plan_id: str, include_cifs: bool = False) -> ProposeResponse:
        self.calls.append(("get_proposal", (plan_id, include_cifs)))
        return ProposeResponse(
            plan_id=plan_id,
            approve_url=f"http://127.0.0.1:8765/approve/{plan_id}",
            state="awaiting_approval",
            steps=[],
            taskset_hash="abc",
            correlation_id="none",
            investigation=INVESTIGATION,
        )

    def plan_events(self, plan_id: str, after: int = 0, limit: int = 100) -> EventsResponse:
        self.calls.append(("plan_events", (plan_id, after, limit)))
        return EventsResponse(events=[_event(PLAN_ID)], next_after=4)

    def events(self, after: int = 0, limit: int = 100) -> EventsResponse:
        self.calls.append(("events", (after, limit)))
        return EventsResponse(events=[_event(PLAN_ID)], next_after=4)

    def list_chains(
        self,
        states=None,
        task_id=None,
        since=None,
        active=False,
        investigation=None,
        element=None,
        query=None,
        limit=100,
    ):
        self.calls.append(
            (
                "list_chains",
                (states, task_id, since, active, investigation, element, query, limit),
            )
        )
        return [
            ChainSummary(
                plan_id=PLAN_ID,
                state="running",
                created="2026-11-05T10:00:00",
                investigation=INVESTIGATION,
                formulas=["Au32"],
                task_ids=["mlip.md.v1"],
                correlation_id="none",
            )
        ]

    def get_result(self, uuid: str) -> Envelope:
        self.calls.append(("get_result", uuid))
        return Envelope(task_id="mlip.md.v1", task_version=1, uuid=uuid, pk=7, status="finished")

    def get_view(self, uuid: str, name: str, params: dict[str, Any] | None = None):
        self.calls.append(("get_view", (uuid, name, params)))
        return {"view": name, "data": {"k": [1.0]}}

    def capabilities(self) -> Capabilities:
        self.calls.append(("capabilities", None))
        return Capabilities(
            workspace="w",
            policy_mode="locked",
            actions=["propose_registered_tasks"],
            approval={"*": "plan"},
        )

    def _investigation(self, slug: str, goal: str = "", status: str = "active") -> Investigation:
        return Investigation(
            slug=slug,
            uuid="99999999-7777-8888-9999-000000000000",
            pk=3,
            goal=goal,
            status=status,
            workspace="w",
            created="2026-11-05T09:00:00+00:00",
        )

    def create_investigation(self, spec: InvestigationSpec) -> Investigation:
        self.calls.append(("create_investigation", spec))
        return self._investigation(spec.slug, spec.goal)

    def list_investigations(self) -> list[Investigation]:
        self.calls.append(("list_investigations", None))
        return [self._investigation(INVESTIGATION)]

    def get_investigation(self, slug: str) -> Investigation:
        self.calls.append(("get_investigation", slug))
        return self._investigation(slug)

    def update_investigation(self, slug: str, update: InvestigationUpdate) -> Investigation:
        self.calls.append(("update_investigation", (slug, update)))
        return self._investigation(slug, update.goal or "", update.status or "active")

    def _session(self, state: str) -> Session:
        return Session(
            session_id=SESSION_ID,
            investigation=INVESTIGATION,
            harness="opencode",
            harness_version="",
            model="",
            skills={},
            mcp={},
            goal=None,
            started_at="2026-11-05T09:30:00+00:00",
            state=state,
        )

    def session_start(self, start: SessionStart) -> Session:
        self.calls.append(("session_start", start))
        return self._session("open")

    def session_end(self, session_id: str, transcript: str | None = None) -> Session:
        self.calls.append(("session_end", (session_id, transcript)))
        return self._session("ended")

    def what_changed(
        self,
        investigation: str,
        after_seq: int = 0,
        limit: int = 100,
        session_id: str | None = None,
    ) -> WhatChanged:
        self.calls.append(("what_changed", (investigation, after_seq, limit, session_id)))
        return WhatChanged(
            investigation=investigation, events=[_event(PLAN_ID)], next_after=4
        )


class ApprovingBackend(FakeBackend):
    """A backend the caller may approve through: `approve_from_app` is registered over it."""

    def __init__(self) -> None:
        super().__init__()
        self.approved = False

    def approve(
        self, plan_id: str, approver_name: str = "approver", approved_via: str = "http"
    ) -> None:
        self.calls.append(("approve", (plan_id, approver_name, approved_via)))
        self.approved = True

    def check(self, plan_id: str) -> CheckResponse:
        result = super().check(plan_id)
        if self.approved:
            result.state = "running"
        return result


def _event(plan_id: str) -> PlanEvent:
    return PlanEvent(
        seq=4,
        plan_id=plan_id,
        kind="state_changed",
        at="2026-11-05T10:00:00+00:00",
        detail={"from": "running", "to": "paused"},
    )


def _plan_args() -> dict[str, Any]:
    return {
        "investigation": INVESTIGATION,
        "steps": [
            {
                "task_id": "mlip.md.v1",
                "version": 1,
                "inputs": {"structure": {"mp_id": "mp-13"}, "steps": 100},
            },
            {
                "task_id": "exafs.ensemble.v1",
                "version": 1,
                "inputs": {"trajectory": {"step": 0, "output": "traj_output"}},
            },
        ],
        "correlation_id": "run-1",
    }


def _run(backend: FakeBackend, body, **build_kwargs):
    async def main():
        async with Client(build_mcp(backend, **build_kwargs)) as client:
            return await body(client)

    return anyio.run(main)


def _list_tools(backend: FakeBackend | None = None, **build_kwargs):
    async def body(client):
        return await client.list_tools()

    return _run(backend or FakeBackend(), body, **build_kwargs).tools


def _app_only(tool) -> bool:
    return bool(tool.meta) and tool.meta.get("ui", {}).get("visibility") == ["app"]


def _walk_keys(node: Any):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _walk_keys(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_keys(item)


def test_tools_are_exactly_the_agent_operations_that_name_a_tool():
    assert {tool.name for tool in _list_tools()} == TOOL_NAMES
    assert TOOL_NAMES == {
        "search_tasks",
        "propose_run",
        "get_proposal",
        "check",
        "plan_events",
        "events",
        "list_chains",
        "get_result",
        "get_view",
        "capabilities",
        "create_investigation",
        "list_investigations",
        "get_investigation",
        "update_investigation",
        "session_start",
        "session_end",
        "what_changed",
    }


def test_approve_from_app_is_an_app_only_tool_of_an_approving_backend():
    tools = _list_tools(ApprovingBackend())
    assert {tool.name for tool in tools if not _app_only(tool)} == TOOL_NAMES
    assert {tool.name for tool in tools if _app_only(tool)} == APP_ONLY_TOOL_NAMES


def test_approve_from_app_is_not_registered_without_elicitation_approval():
    names = {tool.name for tool in _list_tools(ApprovingBackend(), approval_mode="url")}
    assert not names & APP_ONLY_TOOL_NAMES
    assert not {tool.name for tool in _list_tools(FakeBackend())} & APP_ONLY_TOOL_NAMES


def _approve_from_app(backend: ApprovingBackend, **arguments):
    async def body(client):
        proposed = await client.call_tool("propose_run", {"plan": _plan_args()})
        plan_id = proposed.structured_content["plan_id"]
        return await client.call_tool("approve_from_app", {"plan_id": plan_id, **arguments})

    return _run(backend, body)


def test_approve_from_app_approves_and_returns_the_check():
    backend = ApprovingBackend()
    result = _approve_from_app(backend, confirm=" Approve ", approver_name=" Alice ")
    assert not result.is_error
    assert result.structured_content["plan_id"] == PLAN_ID
    assert result.structured_content["state"] == "running"
    assert ("approve", (PLAN_ID, "Alice", "elicitation")) in backend.calls


def test_approve_from_app_accepts_the_plan_id_and_defaults_the_name():
    backend = ApprovingBackend()
    result = _approve_from_app(backend, confirm=PLAN_ID)
    assert not result.is_error
    assert ("approve", (PLAN_ID, "approver", "elicitation")) in backend.calls


def test_approve_from_app_refuses_a_wrong_confirmation():
    backend = ApprovingBackend()
    assert _approve_from_app(backend, confirm="yes").is_error
    assert not backend.approved


def test_approve_from_app_refuses_a_reserved_approver_name():
    backend = ApprovingBackend()
    assert _approve_from_app(backend, confirm="approve", approver_name="Auto").is_error
    assert not backend.approved


def test_the_guide_prompt_lists_every_task_with_its_usage_and_the_pause_guidance():
    async def body(client):
        listed = await client.list_prompts()
        return [prompt.name for prompt in listed.prompts], await client.get_prompt(
            "aiida_tasks_guide"
        )

    names, prompt = _run(FakeBackend(), body)
    assert names == ["aiida_tasks_guide"]
    text = prompt.messages[0].content.text
    assert "mlip.md.v1" in text
    assert "exafs.ensemble.v1" in text
    assert "Runs MD with the MLIP; chain it into the EXAFS task." in text
    assert '"steps": 100' in text
    for code in PAUSE_CODES:
        assert f"pause_code {code}" in text


def test_advance_is_not_a_tool():
    assert "advance" not in {tool.name for tool in _list_tools()}


def test_no_approver_operation_is_a_tool():
    names = {tool.name for tool in _list_tools()}
    approver_names = {op.name for op in approver_ops()}
    assert not names & approver_names
    assert not names & {"approve", "continue", "stop", "continue_", "reload"}


def test_schemas_carry_no_credential_argument():
    for tool in _list_tools():
        keys = {key.lower() for key in _walk_keys(tool.input_schema)}
        assert not any("token" in key or "credential" in key for key in keys), tool.name


def test_propose_run_schema_requires_an_explicit_version_per_step():
    propose = next(tool for tool in _list_tools() if tool.name == "propose_run")
    root = propose.input_schema
    plan = _resolve(root["properties"]["plan"], root)
    step = _resolve(plan["properties"]["steps"]["items"], root)
    assert "version" in step["required"]


def _resolve(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    while "$ref" in schema:
        schema = root["$defs"][schema["$ref"].rsplit("/", 1)[-1]]
    return schema


def test_propose_run_round_trip():
    backend = FakeBackend()

    async def body(client):
        return await client.call_tool("propose_run", {"plan": _plan_args()})

    result = _run(backend, body)
    assert not result.is_error
    assert result.structured_content["plan_id"] == PLAN_ID
    assert result.structured_content["approve_url"].endswith(f"/approve/{PLAN_ID}")
    (name, plan) = backend.calls[0]
    assert name == "propose_run"
    assert isinstance(plan, PlanSpec)
    assert plan.steps[0].version == 1
    assert plan.steps[1].inputs["trajectory"] == {"step": 0, "output": "traj_output"}
    assert plan.correlation_id == "run-1"
    assert plan.investigation == INVESTIGATION


def test_propose_run_refuses_a_step_without_a_version():
    args = _plan_args()
    del args["steps"][0]["version"]

    async def body(client):
        return await client.call_tool("propose_run", {"plan": args})

    backend = FakeBackend()
    assert _run(backend, body).is_error
    assert backend.calls == []


def test_propose_run_rejects_unknown_fields():
    async def body(client):
        args = _plan_args()
        args["steps"][0]["token"] = "leak"
        return await client.call_tool("propose_run", {"plan": args})

    result = _run(FakeBackend(), body)
    assert result.is_error


def test_task_error_becomes_tool_error_with_issues():
    backend = FakeBackend()
    backend.propose_error = TaskError(
        [Issue(code="limit_exceeded", message="too many atoms", field="natoms", hint="smaller")]
    )

    async def body(client):
        return await client.call_tool("propose_run", {"plan": _plan_args()})

    result = _run(backend, body)
    assert result.is_error
    payload = json.loads(result.content[0].text.split(": ", 1)[1])
    assert payload["errors"][0]["code"] == "limit_exceeded"
    assert payload["errors"][0]["hint"] == "smaller"


def test_read_tools_forward_arguments():
    backend = FakeBackend()

    async def body(client):
        await client.call_tool("search_tasks", {"query": "md", "detail": "full"})
        await client.call_tool("check", {"plan_id": PLAN_ID})
        await client.call_tool(
            "list_chains",
            {
                "states": ["paused"],
                "task_id": "mlip.md.v1",
                "active": True,
                "investigation": INVESTIGATION,
                "element": "Au",
                "query": "smoke",
                "limit": 10,
            },
        )
        return await client.call_tool("get_result", {"uuid": "abc-123"})

    result = _run(backend, body)
    assert result.structured_content["pk"] == 7
    assert backend.calls[0] == ("search_tasks", ("md", "full"))
    assert backend.calls[1] == ("check", PLAN_ID)
    assert backend.calls[2] == (
        "list_chains",
        (["paused"], "mlip.md.v1", None, True, INVESTIGATION, "Au", "smoke", 10),
    )
    assert backend.calls[3] == ("get_result", "abc-123")


def test_proposal_and_event_tools_forward_arguments():
    backend = FakeBackend()

    async def body(client):
        await client.call_tool("get_proposal", {"plan_id": PLAN_ID, "include_cifs": True})
        await client.call_tool("plan_events", {"plan_id": PLAN_ID, "after": 2, "limit": 9})
        return await client.call_tool("events", {"after": 4})

    result = _run(backend, body)
    assert not result.is_error
    assert result.structured_content["next_after"] == 4
    assert backend.calls[0] == ("get_proposal", (PLAN_ID, True))
    assert backend.calls[1] == ("plan_events", (PLAN_ID, 2, 9))
    assert backend.calls[2] == ("events", (4, 100))


def test_events_refuse_a_negative_cursor_and_an_oversized_page():
    async def body(client):
        bad_cursor = await client.call_tool("events", {"after": -1})
        bad_limit = await client.call_tool("events", {"limit": 10_000})
        return bad_cursor.is_error, bad_limit.is_error

    backend = FakeBackend()
    assert _run(backend, body) == (True, True)
    assert backend.calls == []


def test_get_view_forwards_arguments_and_returns_the_view():
    backend = FakeBackend()

    async def body(client):
        return await client.call_tool(
            "get_view",
            {"uuid": "abc-123", "name": "chi_k", "params": {"max_frames": 4}},
        )

    result = _run(backend, body)
    assert not result.is_error
    assert result.structured_content["view"] == "chi_k"
    assert backend.calls[0] == ("get_view", ("abc-123", "chi_k", {"max_frames": 4}))


def test_check_rejects_malformed_plan_id():
    async def body(client):
        return await client.call_tool("check", {"plan_id": "../../etc"})

    assert _run(FakeBackend(), body).is_error


def test_http_mount_rejects_missing_and_invalid_tokens():
    app = mounted_app(FakeBackend(), TOKENS)
    with TestClient(app, base_url="http://127.0.0.1:8765") as http:
        missing = http.post("/", json={})
        invalid = http.post("/", json={}, headers={"Authorization": "Bearer nope"})
    assert missing.status_code == 401
    assert invalid.status_code == 401
    assert missing.json()["errors"][0]["code"] == "unauthorized"


def test_http_mount_accepts_agent_token():
    app = mounted_app(FakeBackend(), TOKENS)
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    headers = {
        "Authorization": f"Bearer {TOKENS.agent}",
        "Accept": "application/json, text/event-stream",
    }
    with TestClient(app, base_url="http://127.0.0.1:8765") as http:
        response = http.post("/", json=initialize, headers=headers)
    assert response.status_code == 200


def test_http_mount_host_allowlist():
    app = mounted_app(FakeBackend(), TOKENS, allowed_hosts=["myvm.example:8765"])
    headers = {
        "Authorization": f"Bearer {TOKENS.agent}",
        "Accept": "application/json, text/event-stream",
    }
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    with TestClient(app, base_url="http://myvm.example:8765") as http:
        allowed = http.post("/", json=initialize, headers=headers)
        rejected = http.post("/", json=initialize, headers={**headers, "Host": "evil.example:8765"})
    assert allowed.status_code == 200
    assert rejected.status_code == 421


def test_investigation_and_session_tools_build_the_wire_models():
    backend = FakeBackend()

    async def body(client):
        await client.call_tool("capabilities", {})
        await client.call_tool(
            "create_investigation", {"slug": INVESTIGATION, "goal": "why", "session_id": SESSION_ID}
        )
        await client.call_tool("list_investigations", {})
        await client.call_tool("get_investigation", {"slug": INVESTIGATION})
        await client.call_tool(
            "update_investigation", {"slug": INVESTIGATION, "status": "done"}
        )
        started = await client.call_tool(
            "session_start",
            {
                "investigation": INVESTIGATION,
                "harness": "opencode",
                "skills": {"aiida-tasks": "1"},
            },
        )
        await client.call_tool("session_end", {"session_id": SESSION_ID, "transcript": "log"})
        changed = await client.call_tool(
            "what_changed",
            {"investigation": INVESTIGATION, "after_seq": 2, "limit": 10, "session_id": SESSION_ID},
        )
        return started, changed

    started, changed = _run(backend, body)
    assert started.structured_content["session_id"] == SESSION_ID
    assert changed.structured_content["next_after"] == 4
    calls = dict(backend.calls)
    assert calls["create_investigation"].session_id == SESSION_ID
    assert calls["update_investigation"][1].status == "done"
    assert calls["session_start"].skills == {"aiida-tasks": "1"}
    assert calls["session_start"].mcp == {}
    assert calls["session_end"] == (SESSION_ID, "log")
    assert calls["what_changed"] == (INVESTIGATION, 2, 10, SESSION_ID)


def test_a_bad_slug_or_status_is_refused_before_the_backend():
    backend = FakeBackend()

    async def body(client):
        bad_slug = await client.call_tool("get_investigation", {"slug": "Bad Slug"})
        bad_status = await client.call_tool(
            "update_investigation", {"slug": INVESTIGATION, "status": "bogus"}
        )
        return bad_slug, bad_status

    bad_slug, bad_status = _run(backend, body)
    assert bad_slug.is_error and bad_status.is_error
    assert backend.calls == []


def test_propose_run_schema_requires_an_investigation():
    propose = next(tool for tool in _list_tools() if tool.name == "propose_run")
    root = propose.input_schema
    plan = _resolve(root["properties"]["plan"], root)
    assert "investigation" in plan["required"]
    assert "session_id" in plan["properties"]
