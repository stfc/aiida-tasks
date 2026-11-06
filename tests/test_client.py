import httpx
import pytest
from fakes import DATA_UUID, DONE_PLAN_ID, PLAN_ID, RESULT_UUID, FakeCore, make_tokens
from fastapi.testclient import TestClient

from aiida_tasks.adapters.http import create_app
from aiida_tasks.client import TasksClient
from aiida_tasks.models import (
    ChainSummary,
    CheckResponse,
    Envelope,
    NodeDescriptor,
    PlanSpec,
    ProposeResponse,
    StepSpec,
    TaskError,
    TaskInfo,
)

AGENT_TOKEN = "agent-secret"
APPROVER_TOKEN = "approver-secret"
FORWARDED_HEADERS = ("host", "content-length")


def _asgi_transport(app) -> httpx.MockTransport:
    """Route httpx requests into the ASGI app in-process, one request at a time."""
    test_client = TestClient(app)

    def handle(request: httpx.Request) -> httpx.Response:
        headers = {k: v for k, v in request.headers.items() if k not in FORWARDED_HEADERS}
        response = test_client.request(
            request.method, str(request.url), headers=headers, content=request.content
        )
        return httpx.Response(
            response.status_code, headers=response.headers, content=response.content
        )

    return httpx.MockTransport(handle)


@pytest.fixture
def core():
    return FakeCore()


@pytest.fixture
def app(core, tmp_path):
    return create_app(core, make_tokens(tmp_path, AGENT_TOKEN, APPROVER_TOKEN))


@pytest.fixture
def approver(app):
    client = TasksClient("http://testserver", APPROVER_TOKEN, transport=_asgi_transport(app))
    yield client
    client.close()


@pytest.fixture
def agent(app):
    client = TasksClient("http://testserver", AGENT_TOKEN, transport=_asgi_transport(app))
    yield client
    client.close()


def test_search_tasks_returns_task_info(agent, core):
    tasks = agent.search_tasks("md")
    assert all(isinstance(task, TaskInfo) for task in tasks)
    assert tasks[0].id == "md.mlip.v1"
    assert core.calls[-1][1] == ("md",)


def test_propose_run_sends_plan_and_returns_proposal(agent, core):
    plan = PlanSpec(steps=[StepSpec(task_id="md.mlip.v1", inputs={"steps": 100})])
    proposal = agent.propose_run(plan)
    assert isinstance(proposal, ProposeResponse)
    assert proposal.plan_id == PLAN_ID
    assert core.calls[-1][1] == (plan,)


def test_check_and_get_proposal_return_their_models(agent):
    check = agent.check(PLAN_ID)
    assert isinstance(check, CheckResponse)
    assert check.state == "awaiting_approval"

    proposal = agent.get_proposal(PLAN_ID)
    assert isinstance(proposal, ProposeResponse)
    assert proposal.steps[0].inputs == {"steps": 100, "supercell": [1, 1, 1]}


def test_list_chains_sends_filters(agent, core):
    chains = agent.list_chains(states=["running", "paused"], task_id="md.mlip.v1", active=True)
    assert all(isinstance(chain, ChainSummary) for chain in chains)
    assert core.calls[-1][2] == {
        "states": ["running", "paused"],
        "task_id": "md.mlip.v1",
        "since": None,
        "active": True,
    }


def test_get_result_returns_envelope(agent):
    envelope = agent.get_result(RESULT_UUID)
    assert isinstance(envelope, Envelope)
    assert envelope.uuid == RESULT_UUID


def test_get_result_returns_descriptor_for_data_nodes(agent):
    descriptor = agent.get_result(DATA_UUID)
    assert isinstance(descriptor, NodeDescriptor)
    assert descriptor.type == "data.core.int.Int"


def test_get_series_sends_the_query_and_returns_the_payload(agent, core):
    series = agent.get_series(RESULT_UUID, fmt="vega-lite", view="frames", max_frames=5)
    assert series["schema_version"] == 1
    assert core.calls[-1] == (
        "get_series",
        (RESULT_UUID,),
        {
            "fmt": "vega-lite",
            "view": "frames",
            "ft_params": None,
            "max_frames": 5,
            "max_sites": None,
        },
    )


def test_get_series_forwards_ft_params_as_query_args(agent, core):
    agent.get_series(RESULT_UUID, ft_params={"kweight": 1, "kmin": 2.5, "dk": None})
    assert core.calls[-1] == (
        "get_series",
        (RESULT_UUID,),
        {
            "fmt": "series",
            "view": None,
            "ft_params": {"kweight": 1, "kmin": 2.5},
            "max_frames": None,
            "max_sites": None,
        },
    )


def test_get_series_unknown_uuid_raises_task_error(agent):
    with pytest.raises(TaskError) as excinfo:
        agent.get_series("00000000-0000-0000-0000-000000000000")
    assert excinfo.value.status == 404


def test_unknown_result_raises_task_error_with_status(agent):
    with pytest.raises(TaskError) as excinfo:
        agent.get_result("00000000-0000-0000-0000-000000000000")
    assert excinfo.value.status == 404
    assert excinfo.value.issues[0].code == "unknown_node"


def test_approver_client_runs_the_approval_lifecycle(approver, core):
    approved = approver.approve(PLAN_ID)
    assert approved.state == "running"

    core.states[PLAN_ID] = "paused"
    continued = approver.continue_(PLAN_ID, override_flags=["converged"])
    assert continued.state == "running"
    assert core.calls[-1][2] == {"override_flags": ["converged"]}

    stopped = approver.stop(PLAN_ID)
    assert stopped.state == "stopped"


def test_agent_client_is_refused_approval_with_403(agent, core):
    with pytest.raises(TaskError) as excinfo:
        agent.approve(PLAN_ID)
    assert excinfo.value.status == 403
    assert excinfo.value.issues[0].code == "forbidden"
    assert core.approver_calls() == []


def test_wrong_token_raises_401(app):
    client = TasksClient("http://testserver", "wrong", transport=_asgi_transport(app))
    with pytest.raises(TaskError) as excinfo:
        client.check(PLAN_ID)
    assert excinfo.value.status == 401


def test_core_conflict_keeps_its_status(approver):
    with pytest.raises(TaskError) as excinfo:
        approver.approve(DONE_PLAN_ID)
    assert excinfo.value.status == 409
    assert excinfo.value.issues[0].code == "not_awaiting"


def test_non_json_error_becomes_task_error_with_its_status():
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="bad gateway")

    client = TasksClient("http://testserver", AGENT_TOKEN, transport=httpx.MockTransport(handle))
    with pytest.raises(TaskError) as excinfo:
        client.check(PLAN_ID)
    assert excinfo.value.status == 502
    assert excinfo.value.issues[0].code == "http_error"


def test_client_sends_bearer_token(core):
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["authorization"])
        return httpx.Response(
            200,
            json={
                "plan_id": PLAN_ID,
                "state": "awaiting_approval",
                "steps": [],
                "taskset_hash": "abc123",
                "correlation_id": "corr-1",
            },
        )

    with TasksClient("http://testserver/", "tok", transport=httpx.MockTransport(handle)) as c:
        c.check(PLAN_ID)
    assert seen == ["Bearer tok"]
