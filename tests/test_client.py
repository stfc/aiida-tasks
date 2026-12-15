import httpx
import pytest
from fastapi.testclient import TestClient
from stubs import INVESTIGATION
from transport_fakes import (
    DATA_UUID,
    DONE_PLAN_ID,
    PLAN_ID,
    RESULT_UUID,
    SESSION_ID,
    VIEW_NAME,
    FakeApi,
    make_tokens,
)

from aiida_tasks.client import TasksClient
from aiida_tasks.models import (
    APPROVED_VIA_CLI,
    ChainSummary,
    CheckResponse,
    Envelope,
    EventsResponse,
    InvestigationSpec,
    InvestigationUpdate,
    NodeDescriptor,
    PlanSpec,
    ProposeResponse,
    SessionStart,
    StepSpec,
    TaskError,
    TaskInfo,
)
from aiida_tasks.ops import OPERATIONS
from aiida_tasks.transports.http import create_app

AGENT_TOKEN = "agent-secret"
APPROVER_TOKEN = "approver-secret"
FORWARDED_HEADERS = ("host", "content-length")
PATH_VALUES = {
    "plan_id": PLAN_ID,
    "uuid": RESULT_UUID,
    "name": VIEW_NAME,
    "slug": INVESTIGATION,
    "session_id": SESSION_ID,
}


def _asgi_transport(app, sent: list[tuple[str, str]] | None = None) -> httpx.MockTransport:
    """Route httpx requests into the ASGI app in-process, one request at a time.

    `sent` collects (method, path) of every request, without the query string.
    """
    test_client = TestClient(app)

    def handle(request: httpx.Request) -> httpx.Response:
        if sent is not None:
            sent.append((request.method, request.url.path))
        headers = {k: v for k, v in request.headers.items() if k not in FORWARDED_HEADERS}
        response = test_client.request(
            request.method, str(request.url), headers=headers, content=request.content
        )
        return httpx.Response(
            response.status_code, headers=response.headers, content=response.content
        )

    return httpx.MockTransport(handle)


def _plan() -> PlanSpec:
    return PlanSpec(
        investigation=INVESTIGATION,
        steps=[StepSpec(task_id="mlip.md.v1", version=1, inputs={"steps": 100})],
    )


SAMPLE_CALLS = {
    "search_tasks": lambda c: c.search_tasks("md"),
    "propose_run": lambda c: c.propose_run(_plan()),
    "check": lambda c: c.check(PLAN_ID),
    "get_proposal": lambda c: c.get_proposal(PLAN_ID),
    "advance": lambda c: c.advance(PLAN_ID),
    "plan_events": lambda c: c.plan_events(PLAN_ID, after=3, limit=5),
    "events": lambda c: c.events(after=3, limit=5),
    "list_chains": lambda c: c.list_chains(active=True),
    "get_result": lambda c: c.get_result(RESULT_UUID),
    "get_view": lambda c: c.get_view(RESULT_UUID, VIEW_NAME, {"max_frames": 4}),
    "capabilities": lambda c: c.capabilities(),
    "create_investigation": lambda c: c.create_investigation(
        InvestigationSpec(slug=INVESTIGATION, goal="g")
    ),
    "list_investigations": lambda c: c.list_investigations(),
    "get_investigation": lambda c: c.get_investigation(INVESTIGATION),
    "update_investigation": lambda c: c.update_investigation(
        INVESTIGATION, InvestigationUpdate(status="done")
    ),
    "session_start": lambda c: c.session_start(
        SessionStart(investigation=INVESTIGATION, harness="opencode")
    ),
    "session_end": lambda c: c.session_end(SESSION_ID, "hello"),
    "what_changed": lambda c: c.what_changed(INVESTIGATION, after_seq=3, limit=5),
    "approve": lambda c: c.approve(PLAN_ID),
    "continue_": lambda c: c.continue_(PLAN_ID, override_flags=["converged"]),
    "stop": lambda c: c.stop(PLAN_ID),
    "reload": lambda c: c.reload(),
}


@pytest.fixture
def core():
    return FakeApi()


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


def test_client_has_a_method_for_every_operation():
    assert SAMPLE_CALLS.keys() == {op.name for op in OPERATIONS}
    for op in OPERATIONS:
        assert callable(getattr(TasksClient, op.name)), op.name


def test_client_has_no_series_method():
    assert not hasattr(TasksClient, "get_series")


@pytest.mark.parametrize("op", OPERATIONS, ids=lambda op: op.name)
def test_each_method_sends_the_operations_verb_and_path(app, core, op):
    sent: list[tuple[str, str]] = []
    token = APPROVER_TOKEN if op.scope == "approver" else AGENT_TOKEN
    client = TasksClient("http://testserver", token, transport=_asgi_transport(app, sent))
    core.states[PLAN_ID] = "paused" if op.name == "continue_" else "awaiting_approval"
    SAMPLE_CALLS[op.name](client)
    client.close()
    assert sent == [(op.method, op.path.format(**PATH_VALUES))]


def test_search_tasks_returns_task_info(agent, core):
    tasks = agent.search_tasks("md")
    assert all(isinstance(task, TaskInfo) for task in tasks)
    assert tasks[0].id == "mlip.md.v1"
    assert core.calls[-1] == ("search_tasks", ("md",), {"detail": "summary"})

    full = agent.search_tasks("md", detail="full")
    assert full[0].input_schema == {}
    assert core.calls[-1] == ("search_tasks", ("md",), {"detail": "full"})


def test_propose_run_sends_plan_and_returns_proposal(agent, core):
    plan = _plan()
    proposal = agent.propose_run(plan)
    assert isinstance(proposal, ProposeResponse)
    assert proposal.plan_id == PLAN_ID
    assert core.calls[-1][1] == (plan,)


def test_check_and_get_proposal_return_their_models(agent, core):
    check = agent.check(PLAN_ID)
    assert isinstance(check, CheckResponse)
    assert check.state == "awaiting_approval"

    proposal = agent.get_proposal(PLAN_ID)
    assert isinstance(proposal, ProposeResponse)
    assert proposal.steps[0].inputs == {"steps": 100, "supercell": [1, 1, 1]}
    assert core.calls[-1] == ("get_proposal", (PLAN_ID,), {"include_cifs": False})

    agent.get_proposal(PLAN_ID, include_cifs=True)
    assert core.calls[-1] == ("get_proposal", (PLAN_ID,), {"include_cifs": True})


def test_list_chains_sends_filters(agent, core):
    chains = agent.list_chains(
        states=["running", "paused"],
        task_id="mlip.md.v1",
        active=True,
        investigation="test-investigation",
        element="Cu",
        query="smoke",
        limit=10,
    )
    assert all(isinstance(chain, ChainSummary) for chain in chains)
    assert core.calls[-1][2] == {
        "states": ["running", "paused"],
        "task_id": "mlip.md.v1",
        "since": None,
        "active": True,
        "investigation": "test-investigation",
        "element": "Cu",
        "query": "smoke",
        "limit": 10,
    }


def test_events_send_the_cursor_and_return_the_page(agent, core):
    page = agent.events(after=7, limit=20)
    assert isinstance(page, EventsResponse)
    assert page.events[0].kind == "state_changed"
    assert page.next_after == 7
    assert core.calls[-1][2] == {"after": 7, "limit": 20}


def test_plan_events_scopes_the_page_to_the_plan(agent, core):
    page = agent.plan_events(PLAN_ID)
    assert page.events[0].plan_id == PLAN_ID
    assert core.calls[-1][1] == (PLAN_ID,)
    assert core.calls[-1][2] == {"after": 0, "limit": 100}


def test_get_result_returns_envelope_with_its_views(agent):
    envelope = agent.get_result(RESULT_UUID)
    assert isinstance(envelope, Envelope)
    assert envelope.uuid == RESULT_UUID
    assert [view.name for view in envelope.views] == [VIEW_NAME]


def test_get_result_returns_descriptor_for_data_nodes(agent):
    descriptor = agent.get_result(DATA_UUID)
    assert isinstance(descriptor, NodeDescriptor)
    assert descriptor.type == "data.core.int.Int"


def test_get_view_sends_the_parameters_and_returns_the_payload(agent, core):
    payload = agent.get_view(RESULT_UUID, VIEW_NAME, {"max_frames": 5, "window": None})
    assert payload["view"] == VIEW_NAME
    assert core.calls[-1] == (
        "get_view",
        (RESULT_UUID, VIEW_NAME, {"max_frames": "5"}),
        {},
    )


def test_get_view_without_parameters_sends_none(agent, core):
    agent.get_view(RESULT_UUID, VIEW_NAME)
    assert core.calls[-1][1] == (RESULT_UUID, VIEW_NAME, None)


def test_get_view_unknown_view_raises_task_error(agent):
    with pytest.raises(TaskError) as excinfo:
        agent.get_view(RESULT_UUID, "nope")
    assert excinfo.value.status == 404
    assert excinfo.value.issues[0].code == "unknown_view"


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
    assert core.calls[-1][2] == {
        "override_flags": ["converged"],
        "approver_name": "approver",
        "approved_via": "http",
    }

    stopped = approver.stop(PLAN_ID)
    assert stopped.state == "stopped"


def test_approver_name_is_sent_in_the_body(approver, core):
    approver.approve(PLAN_ID, approver_name="Ada")
    assert core.calls[-1][2]["approver_name"] == "Ada"
    core.states[PLAN_ID] = "paused"
    approver.continue_(PLAN_ID, approver_name="Grace")
    assert core.calls[-1][2]["approver_name"] == "Grace"


def test_a_client_made_with_via_labels_its_approvals(app, core):
    with TasksClient(
        "http://testserver", APPROVER_TOKEN, transport=_asgi_transport(app), via=APPROVED_VIA_CLI
    ) as client:
        client.approve(PLAN_ID)
    assert core.calls[-1][2]["approved_via"] == "cli"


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


def test_api_conflict_keeps_its_status(approver):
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


def test_investigation_and_session_methods_return_models_and_send_the_arguments(agent, core):
    created = agent.create_investigation(InvestigationSpec(slug=INVESTIGATION, goal="why"))
    assert created.goal == "why"
    assert agent.list_investigations()[0].slug == INVESTIGATION
    assert agent.get_investigation(INVESTIGATION).slug == INVESTIGATION
    assert agent.update_investigation(INVESTIGATION, InvestigationUpdate(status="done")).status == (
        "done"
    )
    started = agent.session_start(SessionStart(investigation=INVESTIGATION, harness="h"))
    assert started.state == "open"
    assert agent.session_end(SESSION_ID, "log").state == "ended"
    page = agent.what_changed(INVESTIGATION, after_seq=3, limit=5, session_id=SESSION_ID)
    assert page.next_after == 7
    assert agent.capabilities().policy_mode == "locked"
    assert core.calls[-2] == (
        "what_changed",
        (INVESTIGATION,),
        {"after_seq": 3, "limit": 5, "session_id": SESSION_ID},
    )
    assert ("session_end", (SESSION_ID, "log"), {}) in core.calls


def test_an_unknown_investigation_raises_task_error(agent):
    with pytest.raises(TaskError) as caught:
        agent.get_investigation("nope")
    assert caught.value.status == 404
