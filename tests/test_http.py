import inspect
import logging

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from stubs import INVESTIGATION
from transport_fakes import (
    DONE_PLAN_ID,
    PLAN_ID,
    RESULT_UUID,
    SESSION_ID,
    VIEW_NAME,
    FakeApi,
    make_tokens,
)

from aiida_tasks.models import CLIENT_HEADER, ErrorResponse
from aiida_tasks.ops import OPERATIONS, PAGE_ROUTES, agent_ops, approver_ops, by_name
from aiida_tasks.transports.http import create_app

AGENT = {"Authorization": "Bearer agent-secret"}
APPROVER = {"Authorization": "Bearer approver-secret"}
BAD = {"Authorization": "Bearer nope"}
PLAN_BODY = {
    "investigation": "test-investigation",
    "steps": [{"task_id": "mlip.md.v1", "version": 1, "inputs": {"steps": 100}}],
}
DOCS_PATHS = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
PATH_VALUES = {
    "plan_id": PLAN_ID,
    "uuid": RESULT_UUID,
    "name": VIEW_NAME,
    "slug": INVESTIGATION,
    "session_id": SESSION_ID,
}
BODIES = {
    "search_tasks": {"query": "md"},
    "propose_run": PLAN_BODY,
    "continue_": {"override_flags": ["converged"]},
    "create_investigation": {"slug": INVESTIGATION, "goal": "g"},
    "update_investigation": {"status": "done"},
    "session_start": {"investigation": INVESTIGATION, "harness": "opencode"},
    "session_end": {"transcript": "hello"},
}
STATES = {"continue_": "paused"}


def concrete(name: str) -> tuple[str, str]:
    op = by_name(name)
    return op.method, op.path.format(**PATH_VALUES)


@pytest.fixture
def core():
    return FakeApi()


@pytest.fixture
def client(core, tmp_path):
    return TestClient(create_app(core, make_tokens(tmp_path)))


@pytest.mark.parametrize("op", agent_ops(), ids=lambda op: op.name)
def test_agent_operations_need_agent_or_approver(client, op):
    method, path = concrete(op.name)
    body = BODIES.get(op.name)
    assert client.request(method, path, json=body).status_code == 401
    assert client.request(method, path, json=body, headers=BAD).status_code == 401
    assert client.request(method, path, json=body, headers=AGENT).status_code == 200
    assert client.request(method, path, json=body, headers=APPROVER).status_code == 200


@pytest.mark.parametrize("op", approver_ops(), ids=lambda op: op.name)
def test_approver_operations_need_the_approver_token(client, core, op):
    method, path = concrete(op.name)
    core.states[PLAN_ID] = STATES.get(op.name, "awaiting_approval")
    body = BODIES.get(op.name)
    response = client.request(method, path, json=body)
    assert response.status_code == 401
    assert response.json()["errors"][0]["code"] == "unauthenticated"
    assert client.request(method, path, json=body, headers=BAD).status_code == 401
    response = client.request(method, path, json=body, headers=AGENT)
    assert response.status_code == 403
    assert response.json()["errors"][0]["code"] == "forbidden"
    assert client.request(method, path, json=body, headers=APPROVER).status_code == 200


def test_agent_token_cannot_approve(client, core):
    for action in ("approve", "continue", "stop"):
        response = client.post(f"/plans/{PLAN_ID}/{action}", headers=AGENT)
        assert response.status_code == 403
    assert core.approver_calls() == []
    assert core.states[PLAN_ID] == "awaiting_approval"


def test_routes_are_exactly_the_operations_and_the_page_routes(client):
    listed = {
        (method, route.path)
        for route in client.app.routes
        for method in getattr(route, "methods", ())
        if route.path not in DOCS_PATHS
    }
    expected = {(op.method, op.path) for op in OPERATIONS} | set(PAGE_ROUTES)
    assert listed == expected


def test_page_routes_need_no_token(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get(f"/approve/{PLAN_ID}").status_code == 200


def test_approval_page_is_self_contained_and_not_framable(client):
    response = client.get(f"/approve/{PLAN_ID}")
    assert response.headers["content-type"].startswith("text/html")
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    assert "<script>" in response.text
    assert "<script src" not in response.text
    assert "<link" not in response.text
    assert "localStorage" not in response.text


def test_approval_page_shows_the_investigation_the_session_and_each_steps_note(client):
    page = client.get(f"/approve/{PLAN_ID}").text
    for shown in ("proposal.investigation", "proposal.session_id", "step.note"):
        assert shown in page


def test_openapi_lists_every_operation(client):
    spec = client.get("/openapi.json").json()
    listed = {(method, path) for path, ops in spec["paths"].items() for method in ops}
    assert {(op.method.lower(), op.path) for op in OPERATIONS} <= listed


def test_api_endpoints_are_sync(client, core, tmp_path):
    app = create_app(core, make_tokens(tmp_path))
    routes = [route for route in app.routes if isinstance(route, APIRoute)]
    assert routes
    assert all(not inspect.iscoroutinefunction(route.endpoint) for route in routes)


def test_task_error_becomes_error_response_with_its_status(client):
    response = client.post(f"/plans/{DONE_PLAN_ID}/approve", headers=APPROVER)
    assert response.status_code == 409
    body = ErrorResponse.model_validate(response.json())
    assert body.errors[0].code == "not_awaiting"


def test_unknown_plan_is_404_with_error_body(client):
    response = client.get("/plans/plan_missing00000", headers=AGENT)
    assert response.status_code == 404
    assert response.json()["errors"][0]["code"] == "unknown_plan"


def test_api_validation_error_is_422(client):
    response = client.post(
        "/propose_run", headers=AGENT, json={"investigation": "test-investigation", "steps": []}
    )
    assert response.status_code == 422
    assert response.json()["errors"][0]["code"] == "no_steps"


def test_malformed_request_is_422_error_response(client):
    response = client.post("/propose_run", headers=AGENT, json={"steps": "nope"})
    assert response.status_code == 422
    issue = response.json()["errors"][0]
    assert issue["code"] == "invalid_request"
    assert issue["field"] == "steps"


def test_step_missing_its_version_is_rejected(client, core):
    response = client.post(
        "/propose_run",
        headers=AGENT,
        json={
            "investigation": "test-investigation",
            "steps": [{"task_id": "mlip.md.v1", "inputs": {}}],
        },
    )
    assert response.status_code == 422
    assert response.json()["errors"][0]["field"] == "steps.0.version"
    assert core.calls == []


def test_happy_path_passes_arguments_to_the_api(client, core):
    response = client.post("/search_tasks", headers=AGENT, json={"query": "md", "detail": "full"})
    assert response.json()[0]["id"] == "mlip.md.v1"
    assert core.calls[-1] == ("search_tasks", ("md",), {"detail": "full"})

    response = client.post("/search_tasks", headers=AGENT)
    assert response.status_code == 200
    assert core.calls[-1] == ("search_tasks", (None,), {"detail": "summary"})

    response = client.get(
        f"/plans/{PLAN_ID}/proposal", headers=AGENT, params={"include_cifs": "true"}
    )
    assert response.status_code == 200
    assert core.calls[-1] == ("get_proposal", (PLAN_ID,), {"include_cifs": True})

    response = client.get(
        "/plans",
        headers=AGENT,
        params={
            "states": ["running", "paused"],
            "task_id": "mlip.md.v1",
            "active": "true",
            "investigation": "test-investigation",
            "element": "Cu",
            "query": "smoke",
            "limit": "25",
        },
    )
    assert response.status_code == 200
    _, _, kwargs = core.calls[-1]
    assert kwargs == {
        "states": ["running", "paused"],
        "task_id": "mlip.md.v1",
        "since": None,
        "active": True,
        "investigation": "test-investigation",
        "element": "Cu",
        "query": "smoke",
        "limit": 25,
    }

    core.states[PLAN_ID] = "paused"
    response = client.post(
        f"/plans/{PLAN_ID}/continue", headers=APPROVER, json={"override_flags": ["converged"]}
    )
    assert response.json()["state"] == "running"
    assert core.calls[-1][2] == {
        "override_flags": ["converged"],
        "approver_name": "approver",
        "approved_via": "http",
    }


@pytest.mark.parametrize(
    ("header", "via"),
    [
        (None, "http"),
        ("cli", "cli"),
        ("approve_page", "approve_page"),
        ("curl", "http"),
        ("CLI", "http"),
        ("", "http"),
    ],
)
@pytest.mark.parametrize("action", ["approve", "continue"])
def test_approved_via_comes_from_the_client_header_and_defaults_to_http(
    client, core, action, header, via
):
    core.states[PLAN_ID] = "awaiting_approval" if action == "approve" else "paused"
    headers = {**APPROVER, **({CLIENT_HEADER: header} if header is not None else {})}
    response = client.post(f"/plans/{PLAN_ID}/{action}", headers=headers)
    assert response.status_code == 200
    assert core.calls[-1][2]["approved_via"] == via


@pytest.mark.parametrize("action", ["approve", "continue"])
def test_the_approver_name_in_the_body_is_passed_on(client, core, action):
    core.states[PLAN_ID] = "awaiting_approval" if action == "approve" else "paused"
    response = client.post(
        f"/plans/{PLAN_ID}/{action}", headers=APPROVER, json={"approver_name": "  Ada  "}
    )
    assert response.status_code == 200
    assert core.calls[-1][2]["approver_name"] == "Ada"


@pytest.mark.parametrize("name", ["", "   ", "x" * 101])
def test_a_blank_or_oversized_approver_name_is_a_422(client, core, name):
    response = client.post(
        f"/plans/{PLAN_ID}/approve", headers=APPROVER, json={"approver_name": name}
    )
    assert response.status_code == 422
    assert "approver_name" in response.json()["errors"][0]["field"]
    assert core.approver_calls() == []


def test_the_approve_page_names_its_client_and_asks_for_a_name(client):
    page = client.get(f"/approve/{PLAN_ID}").text
    assert CLIENT_HEADER in page.lower()
    assert '"approve_page"' in page
    assert 'id="approver-name"' in page
    assert "approver_name" in page


def test_requests_are_logged_with_principal_and_correlation_id(client, caplog):
    caplog.set_level(logging.INFO, logger="aiida_tasks.transports.http")
    client.get(f"/plans/{PLAN_ID}", headers={**AGENT, "X-Correlation-ID": "corr-42"})
    message = caplog.records[-1].getMessage()
    assert "GET" in message
    assert f"/plans/{PLAN_ID}" in message
    assert "principal=agent" in message
    assert "correlation_id=corr-42" in message


def test_anonymous_requests_are_logged_as_none(client, caplog):
    caplog.set_level(logging.INFO, logger="aiida_tasks.transports.http")
    client.get(f"/plans/{PLAN_ID}")
    message = caplog.records[-1].getMessage()
    assert "status=401" in message
    assert "principal=none" in message


def test_view_route_passes_name_and_query_parameters_to_the_api(client, core):
    response = client.get(
        f"/results/{RESULT_UUID}/views/{VIEW_NAME}?max_frames=4&format=vega-lite",
        headers=AGENT,
    )
    assert response.status_code == 200
    assert response.json()["view"] == VIEW_NAME
    assert core.calls[-1] == (
        "get_view",
        (RESULT_UUID, VIEW_NAME, {"max_frames": "4", "format": "vega-lite"}),
        {},
    )


def test_view_route_without_parameters_passes_none(client, core):
    client.get(f"/results/{RESULT_UUID}/views/{VIEW_NAME}", headers=AGENT)
    assert core.calls[-1] == ("get_view", (RESULT_UUID, VIEW_NAME, None), {})


def test_view_route_errors_are_structured(client):
    unknown_node = client.get(f"/results/{PLAN_ID}/views/{VIEW_NAME}", headers=AGENT)
    assert unknown_node.status_code == 404
    assert unknown_node.json()["errors"][0]["code"] == "unknown_node"
    unknown_view = client.get(f"/results/{RESULT_UUID}/views/nope", headers=AGENT)
    assert unknown_view.status_code == 404
    assert unknown_view.json()["errors"][0]["code"] == "unknown_view"


def test_event_routes_pass_the_cursor_and_limit_to_the_api(client, core):
    response = client.get("/events", headers=AGENT, params={"after": 3, "limit": 5})
    assert response.status_code == 200
    assert response.json()["next_after"] == 7
    assert core.calls[-1] == ("events", (), {"after": 3, "limit": 5})

    response = client.get(f"/plans/{PLAN_ID}/events", headers=AGENT)
    assert response.json()["events"][0]["kind"] == "state_changed"
    assert core.calls[-1] == ("plan_events", (PLAN_ID,), {"after": 0, "limit": 100})


def test_advance_route_is_an_agent_operation_that_returns_the_check(client, core):
    response = client.post(f"/plans/{PLAN_ID}/advance", headers=AGENT)
    assert response.status_code == 200
    assert response.json()["plan_id"] == PLAN_ID
    assert core.calls[-1] == ("advance", (PLAN_ID,), {})


def test_view_route_does_not_run_without_a_valid_token(client, core):
    client.get(f"/results/{RESULT_UUID}/views/{VIEW_NAME}")
    client.get(f"/results/{RESULT_UUID}/views/{VIEW_NAME}", headers=BAD)
    assert core.calls == []


def test_investigation_routes_pass_their_arguments_to_the_api(client, core):
    created = client.post(
        "/investigations", json={"slug": INVESTIGATION, "goal": "g"}, headers=AGENT
    )
    assert created.status_code == 200
    assert created.json()["slug"] == INVESTIGATION
    assert client.get("/investigations", headers=AGENT).json()[0]["slug"] == INVESTIGATION
    assert client.get(f"/investigations/{INVESTIGATION}", headers=AGENT).status_code == 200
    updated = client.patch(
        f"/investigations/{INVESTIGATION}", json={"status": "done"}, headers=AGENT
    )
    assert updated.json()["status"] == "done"
    names = [name for name, _, _ in core.calls]
    assert names == [
        "create_investigation",
        "list_investigations",
        "get_investigation",
        "update_investigation",
    ]
    assert core.calls[3][1][0] == INVESTIGATION
    assert core.calls[3][1][1].status == "done"


def test_an_unknown_investigation_is_404_and_a_bad_status_is_422(client):
    assert client.get("/investigations/nope", headers=AGENT).status_code == 404
    bad = client.patch(f"/investigations/{INVESTIGATION}", json={"status": "bogus"}, headers=AGENT)
    assert bad.status_code == 422
    bad_slug = client.post("/investigations", json={"slug": "Bad Slug"}, headers=AGENT)
    assert bad_slug.status_code == 422


def test_session_end_takes_an_optional_transcript_body(client, core):
    url = f"/sessions/{SESSION_ID}/end"
    assert client.post(url, headers=AGENT).status_code == 200
    assert client.post(url, json={"transcript": "hi"}, headers=AGENT).status_code == 200
    assert [call[1] for call in core.calls] == [(SESSION_ID, None), (SESSION_ID, "hi")]


@pytest.mark.parametrize(
    ("route", "body"),
    [
        ("/investigations", {"slug": "s1", "goal": "g" * 10_001}),
        ("/sessions", {"investigation": INVESTIGATION, "harness": "h" * 201}),
        ("/sessions", {"investigation": INVESTIGATION, "harness": "h", "model": "m" * 201}),
        ("/sessions", {"investigation": INVESTIGATION, "harness": "h", "goal": "g" * 10_001}),
        ("/sessions", {"investigation": INVESTIGATION, "harness": "h", "skills": {"s" * 201: "1"}}),
        ("/sessions", {"investigation": INVESTIGATION, "harness": "h", "mcp": {"m": "v" * 201}}),
        (
            "/sessions",
            {
                "investigation": INVESTIGATION,
                "harness": "h",
                "mcp": {f"m{i}": "1" for i in range(101)},
            },
        ),
        (f"/sessions/{SESSION_ID}/end", {"transcript": "t" * 20_000_001}),
        (
            "/propose_run",
            {
                "investigation": INVESTIGATION,
                "steps": [{"task_id": "x", "version": 1, "note": "n" * 5_001}],
            },
        ),
    ],
)
def test_oversized_text_in_a_request_is_a_422_before_it_reaches_the_api(client, core, route, body):
    response = client.post(route, json=body, headers=AGENT)
    assert response.status_code == 422
    assert response.json()["errors"][0]["code"] == "invalid_request"
    assert core.calls == []


def test_what_changed_route_passes_the_cursor_and_limit(client, core):
    response = client.get(
        f"/investigations/{INVESTIGATION}/changes?after_seq=3&limit=5", headers=AGENT
    )
    assert response.status_code == 200
    assert response.json()["investigation"] == INVESTIGATION
    assert core.calls[-1] == (
        "what_changed",
        (INVESTIGATION,),
        {"after_seq": 3, "limit": 5, "session_id": None},
    )


def test_what_changed_route_passes_the_session_id(client, core):
    url = f"/investigations/{INVESTIGATION}/changes?session_id={SESSION_ID}"
    assert client.get(url, headers=AGENT).status_code == 200
    assert core.calls[-1][2]["session_id"] == SESSION_ID


def test_session_start_and_capabilities_routes(client, core):
    started = client.post(
        "/sessions", json={"investigation": INVESTIGATION, "harness": "h"}, headers=AGENT
    )
    assert started.json()["session_id"] == SESSION_ID
    assert client.get("/capabilities", headers=AGENT).json()["approval"] == {"*": "plan"}
