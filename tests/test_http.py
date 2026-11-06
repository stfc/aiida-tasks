import inspect
import logging

import pytest
from fakes import DONE_PLAN_ID, PLAN_ID, RESULT_UUID, FakeCore, make_tokens
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from aiida_tasks.adapters.http import create_app
from aiida_tasks.models import ErrorResponse

AGENT = {"Authorization": "Bearer agent-secret"}
APPROVER = {"Authorization": "Bearer approver-secret"}
BAD = {"Authorization": "Bearer nope"}
PLAN_BODY = {"steps": [{"task_id": "md.mlip.v1", "inputs": {"steps": 100}}]}

AGENT_ROUTES = [
    ("POST", "/search_tasks", {"query": "md"}),
    ("POST", "/propose_run", PLAN_BODY),
    ("GET", "/plans?states=running&active=true", None),
    ("GET", f"/plans/{PLAN_ID}", None),
    ("GET", f"/plans/{PLAN_ID}/proposal", None),
    ("GET", f"/results/{RESULT_UUID}", None),
    ("GET", f"/results/{RESULT_UUID}/series", None),
]
APPROVER_ROUTES = [
    ("POST", f"/plans/{PLAN_ID}/approve", None, "awaiting_approval"),
    ("POST", f"/plans/{PLAN_ID}/continue", {"override_flags": ["converged"]}, "paused"),
    ("POST", f"/plans/{PLAN_ID}/stop", None, "running"),
]


@pytest.fixture
def core():
    return FakeCore()


@pytest.fixture
def client(core, tmp_path):
    return TestClient(create_app(core, make_tokens(tmp_path)))


@pytest.mark.parametrize("method,path,body", AGENT_ROUTES)
def test_agent_routes_need_agent_or_approver(client, method, path, body):
    assert client.request(method, path, json=body).status_code == 401
    assert client.request(method, path, json=body, headers=BAD).status_code == 401
    assert client.request(method, path, json=body, headers=AGENT).status_code == 200
    assert client.request(method, path, json=body, headers=APPROVER).status_code == 200


@pytest.mark.parametrize("method,path,body,state", APPROVER_ROUTES)
def test_approver_routes_need_the_approver_token(client, core, method, path, body, state):
    core.states[PLAN_ID] = state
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


def test_health_and_approval_page_need_no_token(client):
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


def test_openapi_lists_every_route(client):
    spec = client.get("/openapi.json").json()
    expected = {
        ("/search_tasks", "post"),
        ("/propose_run", "post"),
        ("/plans", "get"),
        ("/plans/{plan_id}", "get"),
        ("/plans/{plan_id}/proposal", "get"),
        ("/results/{uuid}", "get"),
        ("/plans/{plan_id}/approve", "post"),
        ("/plans/{plan_id}/continue", "post"),
        ("/plans/{plan_id}/stop", "post"),
        ("/health", "get"),
        ("/approve/{plan_id}", "get"),
    }
    listed = {(path, method) for path, ops in spec["paths"].items() for method in ops}
    assert expected <= listed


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


def test_core_validation_error_is_422(client):
    response = client.post("/propose_run", headers=AGENT, json={"steps": []})
    assert response.status_code == 422
    assert response.json()["errors"][0]["code"] == "no_steps"


def test_malformed_request_is_422_error_response(client):
    response = client.post("/propose_run", headers=AGENT, json={"steps": "nope"})
    assert response.status_code == 422
    issue = response.json()["errors"][0]
    assert issue["code"] == "invalid_request"
    assert issue["field"] == "steps"


def test_happy_path_passes_arguments_to_core(client, core):
    response = client.post("/search_tasks", headers=AGENT, json={"query": "md"})
    assert response.json()[0]["id"] == "md.mlip.v1"

    response = client.get(
        "/plans",
        headers=AGENT,
        params={"states": ["running", "paused"], "task_id": "md.mlip.v1", "active": "true"},
    )
    assert response.status_code == 200
    _, _, kwargs = core.calls[-1]
    assert kwargs == {
        "states": ["running", "paused"],
        "task_id": "md.mlip.v1",
        "since": None,
        "active": True,
    }

    core.states[PLAN_ID] = "paused"
    response = client.post(
        f"/plans/{PLAN_ID}/continue", headers=APPROVER, json={"override_flags": ["converged"]}
    )
    assert response.json()["state"] == "running"
    assert core.calls[-1][2] == {"override_flags": ["converged"]}


def test_requests_are_logged_with_principal_and_correlation_id(client, caplog):
    caplog.set_level(logging.INFO, logger="aiida_tasks.adapters.http")
    client.get(f"/plans/{PLAN_ID}", headers={**AGENT, "X-Correlation-ID": "corr-42"})
    message = caplog.records[-1].getMessage()
    assert "GET" in message
    assert f"/plans/{PLAN_ID}" in message
    assert "principal=agent" in message
    assert "correlation_id=corr-42" in message


def test_anonymous_requests_are_logged_as_none(client, caplog):
    caplog.set_level(logging.INFO, logger="aiida_tasks.adapters.http")
    client.get(f"/plans/{PLAN_ID}")
    message = caplog.records[-1].getMessage()
    assert "status=401" in message
    assert "principal=none" in message


def test_series_route_passes_query_to_core(client, core):
    response = client.get(
        f"/results/{RESULT_UUID}/series?format=vega-lite&max_frames=4&max_sites=9&view=chi_r",
        headers=AGENT,
    )
    assert response.status_code == 200
    assert core.calls[-1] == (
        "get_series",
        (RESULT_UUID,),
        {
            "fmt": "vega-lite",
            "view": "chi_r",
            "ft_params": None,
            "max_frames": 4,
            "max_sites": 9,
        },
    )


def test_series_route_defaults(client, core):
    client.get(f"/results/{RESULT_UUID}/series", headers=AGENT)
    assert core.calls[-1][2] == {
        "fmt": "series",
        "view": None,
        "ft_params": None,
        "max_frames": None,
        "max_sites": None,
    }


def test_series_route_passes_only_the_supplied_ft_params(client, core):
    client.get(
        f"/results/{RESULT_UUID}/series?kmin=2.5&window=welch&kweight=1&rmax=8", headers=AGENT
    )
    assert core.calls[-1][2]["ft_params"] == {
        "kmin": 2.5,
        "window": "welch",
        "kweight": 1,
        "rmax": 8.0,
    }


@pytest.mark.parametrize(
    "query,field",
    [("kmin=abc", "kmin"), ("kweight=2.5", "kweight"), ("dk=fast", "dk"), ("rmax=far", "rmax")],
)
def test_series_route_non_numeric_ft_params_are_422(client, core, query, field):
    response = client.get(f"/results/{RESULT_UUID}/series?{query}", headers=AGENT)
    assert response.status_code == 422
    assert response.json()["errors"][0]["field"] == field
    assert core.calls == []


def test_series_route_errors_are_structured(client):
    unknown = client.get("/results/00000000-0000-0000-0000-000000000000/series", headers=AGENT)
    assert unknown.status_code == 404
    assert unknown.json()["errors"][0]["code"] == "unknown_node"
    bad = client.get(f"/results/{RESULT_UUID}/series?max_frames=many", headers=AGENT)
    assert bad.status_code == 422
    assert bad.json()["errors"][0]["field"] == "max_frames"


def test_series_route_does_not_run_without_a_valid_token(client, core):
    client.get(f"/results/{RESULT_UUID}/series")
    client.get(f"/results/{RESULT_UUID}/series", headers=BAD)
    assert core.calls == []
