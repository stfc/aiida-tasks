"""OAuth 2.1 resource-server behaviour, the approval gate and approval-by-URL elicitation of
`propose_run`, and the upgraded approval page."""

from __future__ import annotations

import contextlib
import json
import time
from types import SimpleNamespace
from typing import Any

import anyio
import httpx2
import jwt
import pytest
from click.testing import CliRunner
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from live_server import live_client
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp_types import ElicitResult
from pydantic import ValidationError
from transport_fakes import PLAN_ID, FakeApi, make_tokens

from aiida_tasks.approvals import approval_decision
from aiida_tasks.auth import OAuthVerifier, Tokens, hash_token
from aiida_tasks.config import OAuthSettings, Settings, load_settings
from aiida_tasks.models import CheckResponse, PlanSpec, ProposeResponse, ResolvedStep
from aiida_tasks.service import assemble_app
from aiida_tasks.transports.cli import main
from aiida_tasks.transports.http import create_app
from aiida_tasks.transports.mcp import _approval_outcome, build_mcp

ISSUER = "https://auth.example/realms/aiida"
BASE_URL = "http://127.0.0.1:8765"
RESOURCE = f"{BASE_URL}/mcp"
METADATA_URL = f"{BASE_URL}/.well-known/oauth-protected-resource/mcp"
SECRET = "s" * 40
SECRET_ENV = "AIIDA_TASKS_TEST_OAUTH_SECRET"
AGENT_SCOPE = "aiida:agent"
APPROVER_SCOPE = "aiida:approver"
PLAN = "plan_0a1b2c3d4e5f"
PLAN_ARGS = {
    "plan": {
        "investigation": "test-investigation",
        "steps": [{"task_id": "mlip.md.v1", "version": 1, "note": "why"}],
    }
}


def oauth_settings(**overrides: Any) -> OAuthSettings:
    values: dict[str, Any] = {"issuer_url": ISSUER, "hs256_secret_env": SECRET_ENV}
    return OAuthSettings(**{**values, **overrides})


def verifier(tmp_path, **overrides: Any) -> tuple[OAuthVerifier, Tokens]:
    tokens = make_tokens(tmp_path)
    settings = oauth_settings(**overrides)
    return OAuthVerifier(settings, tokens, audience=RESOURCE, environ={SECRET_ENV: SECRET}), tokens


def token(**claims: Any) -> str:
    payload = {
        "iss": ISSUER,
        "aud": RESOURCE,
        "exp": int(time.time()) + 300,
        "sub": "ada",
        "scope": f"{AGENT_SCOPE} {APPROVER_SCOPE}",
        **claims,
    }
    payload = {key: value for key, value in payload.items() if value is not None}
    return jwt.encode(payload, SECRET, algorithm="HS256")


def bearer(value: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {value}"}


# ---- config ----


def test_oauth_needs_exactly_one_key_source():
    with pytest.raises(ValidationError):
        OAuthSettings(issuer_url=ISSUER)
    with pytest.raises(ValidationError):
        OAuthSettings(issuer_url=ISSUER, jwks_url="https://x/jwks", hs256_secret_env="E")
    assert OAuthSettings(issuer_url=ISSUER, jwks_url="https://x/jwks").allow_static_tokens


def test_a_short_hs256_secret_is_refused(tmp_path):
    with pytest.raises(ValueError, match="at least 32 bytes"):
        OAuthVerifier(
            oauth_settings(),
            make_tokens(tmp_path),
            audience=RESOURCE,
            environ={SECRET_ENV: "short"},
        )


# ---- the verifier ----


def test_an_agent_token_is_an_agent_without_approver_rights(tmp_path):
    oauth, _ = verifier(tmp_path)
    principal = oauth.authenticate_header(f"Bearer {token(scope=AGENT_SCOPE)}")
    assert (principal.role, principal.via, principal.subject) == ("agent", "oauth", "ada")
    assert principal.scopes == (AGENT_SCOPE,)


def test_an_approver_token_carries_its_subject(tmp_path):
    oauth, _ = verifier(tmp_path)
    principal = oauth.authenticate_header(f"Bearer {token(scope=APPROVER_SCOPE, sub='grace')}")
    assert (principal.role, principal.subject) == ("approver", "grace")


def test_scopes_may_come_as_an_scp_list_and_the_subject_from_preferred_username(tmp_path):
    oauth, _ = verifier(tmp_path)
    jwt_ = token(scope=None, scp=[APPROVER_SCOPE], sub=None, preferred_username="linus")
    principal = oauth.authenticate_header(f"Bearer {jwt_}")
    assert (principal.role, principal.subject) == ("approver", "linus")


@pytest.mark.parametrize(
    "claims",
    [
        {"exp": int(time.time()) - 10},
        {"aud": "http://elsewhere.example/mcp"},
        {"iss": "https://evil.example"},
        {"scope": "profile email"},
        {"aud": None},
        {"exp": None},
        {"scope": APPROVER_SCOPE, "sub": None},
    ],
    ids=["expired", "wrong-audience", "wrong-issuer", "no-scope", "no-aud", "no-exp", "no-subject"],
)
def test_a_token_that_fails_any_check_is_refused(tmp_path, claims):
    oauth, _ = verifier(tmp_path)
    assert oauth.authenticate_header(f"Bearer {token(**claims)}") is None


def test_a_token_signed_with_another_key_or_algorithm_is_refused(tmp_path):
    oauth, _ = verifier(tmp_path)
    payload = {"iss": ISSUER, "aud": RESOURCE, "exp": int(time.time()) + 60, "scope": AGENT_SCOPE}
    forged = jwt.encode(payload, "x" * 40, algorithm="HS256")
    unsigned = jwt.encode(payload, None, algorithm="none")
    assert oauth.authenticate_header(f"Bearer {forged}") is None
    assert oauth.authenticate_header(f"Bearer {unsigned}") is None
    assert oauth.authenticate_header("Bearer not.a.jwt") is None
    assert oauth.authenticate_header(None) is None


def test_the_audience_defaults_are_the_callers_choice(tmp_path):
    oauth = OAuthVerifier(
        oauth_settings(),
        make_tokens(tmp_path),
        audience="urn:aiida-tasks",
        environ={SECRET_ENV: SECRET},
    )
    assert oauth.authenticate_header(f"Bearer {token(aud='urn:aiida-tasks')}") is not None
    assert oauth.authenticate_header(f"Bearer {token()}") is None


def test_static_tokens_work_beside_oauth_only_when_allowed(tmp_path):
    oauth, _ = verifier(tmp_path)
    static = oauth.authenticate_header("Bearer approver-secret")
    assert (static.role, static.via, static.subject) == ("approver", "static", None)
    assert oauth.authenticate_header("Bearer agent-secret").role == "agent"
    strict, _ = verifier(tmp_path, allow_static_tokens=False)
    assert strict.authenticate_header("Bearer approver-secret") is None
    assert strict.authenticate_header("Bearer agent-secret") is None
    assert strict.authenticate_header(f"Bearer {token()}") is not None


def test_an_asymmetric_token_verifies_through_a_key_resolver(tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    oauth = OAuthVerifier(
        OAuthSettings(issuer_url=ISSUER, jwks_url="https://auth.example/jwks"),
        make_tokens(tmp_path),
        audience=RESOURCE,
        key_resolver=lambda _token: key.public_key(),
    )
    payload = {"iss": ISSUER, "aud": RESOURCE, "exp": int(time.time()) + 60, "scope": AGENT_SCOPE}
    signed = jwt.encode(payload, pem, algorithm="RS256")
    assert oauth.authenticate_header(f"Bearer {signed}").role == "agent"
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    other_pem = other.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    assert oauth.authenticate_header(f"Bearer {jwt.encode(payload, other_pem, 'RS256')}") is None


def test_verify_token_returns_the_sdk_access_token(tmp_path):
    oauth, _ = verifier(tmp_path)

    async def body():
        good = await oauth.verify_token(token(scope=APPROVER_SCOPE, client_id="cli-1"))
        bad = await oauth.verify_token("nope")
        return good, bad

    good, bad = anyio.run(body)
    assert bad is None
    assert (good.client_id, good.subject, good.scopes) == ("cli-1", "ada", [APPROVER_SCOPE])
    assert good.resource == RESOURCE
    assert good.claims == {"iss": ISSUER}


# ---- HTTP: scopes and verified attribution ----


@pytest.fixture
def http_core():
    return FakeApi()


@pytest.fixture
def http_client(http_core, tmp_path):
    oauth, tokens = verifier(tmp_path)
    return TestClient(create_app(http_core, tokens, oauth))


def test_http_accepts_oauth_agent_tokens_but_not_for_approver_operations(http_client):
    agent = bearer(token(scope=AGENT_SCOPE))
    assert http_client.get(f"/plans/{PLAN_ID}", headers=agent).status_code == 200
    forbidden = http_client.post(f"/plans/{PLAN_ID}/approve", headers=agent)
    assert forbidden.status_code == 403
    assert forbidden.json()["errors"][0]["code"] == "forbidden"
    assert http_client.get(f"/plans/{PLAN_ID}", headers=bearer(token(exp=1))).status_code == 401


def test_the_verified_subject_is_the_approver_whatever_the_body_says(http_client, http_core):
    response = http_client.post(
        f"/plans/{PLAN_ID}/approve",
        headers=bearer(token(scope=APPROVER_SCOPE, sub="grace")),
        json={"approver_name": "mallory"},
    )
    assert response.status_code == 200
    assert http_core.calls[-1][2]["approver_name"] == "grace"


def test_continue_by_an_oauth_approver_is_also_attributed_to_the_subject(http_client, http_core):
    http_core.states[PLAN_ID] = "paused"
    response = http_client.post(
        f"/plans/{PLAN_ID}/continue",
        headers=bearer(token(scope=APPROVER_SCOPE, sub="grace")),
        json={"approver_name": "mallory", "override_flags": []},
    )
    assert response.status_code == 200
    assert http_core.calls[-1][2]["approver_name"] == "grace"


def test_a_static_approver_still_names_itself_in_the_body(http_client, http_core):
    response = http_client.post(
        f"/plans/{PLAN_ID}/approve",
        headers=bearer("approver-secret"),
        json={"approver_name": "Ada"},
    )
    assert response.status_code == 200
    assert http_core.calls[-1][2]["approver_name"] == "Ada"


# ---- assemble_app: RFC 9728 metadata and the 401 challenge ----


@pytest.fixture
def oauth_app(tmp_path, monkeypatch):
    monkeypatch.setenv(SECRET_ENV, SECRET)
    return assemble_app(FakeApi(), make_tokens(tmp_path), oauth=oauth_settings(), base_url=BASE_URL)


def test_protected_resource_metadata_is_served_for_the_mcp_resource(oauth_app):
    with TestClient(oauth_app, base_url=BASE_URL) as client:
        response = client.get("/.well-known/oauth-protected-resource/mcp")
    assert response.status_code == 200
    metadata = response.json()
    assert metadata["resource"] == RESOURCE
    assert metadata["authorization_servers"] == [ISSUER]
    assert metadata["scopes_supported"] == [AGENT_SCOPE, APPROVER_SCOPE]
    assert metadata["bearer_methods_supported"] == ["header"]


def test_there_is_no_metadata_route_without_oauth(tmp_path):
    app = assemble_app(FakeApi(), make_tokens(tmp_path))
    with TestClient(app, base_url=BASE_URL) as client:
        assert client.get("/.well-known/oauth-protected-resource/mcp").status_code == 404


def test_the_mcp_401_names_the_resource_metadata(oauth_app):
    with TestClient(oauth_app, base_url=BASE_URL) as client:
        response = client.post("/mcp/", json={})
    assert response.status_code == 401
    assert response.json()["errors"][0]["code"] == "unauthorized"
    challenge = response.headers["www-authenticate"]
    assert challenge == f'Bearer error="invalid_token", resource_metadata="{METADATA_URL}"'


def test_the_mcp_mount_accepts_an_oauth_token_and_rejects_a_bad_one(oauth_app):
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "t", "version": "0"},
        },
    }
    accept = {"Accept": "application/json, text/event-stream"}
    with TestClient(oauth_app, base_url=BASE_URL) as client:
        ok = client.post(
            "/mcp/", json=initialize, headers={**accept, **bearer(token(scope=AGENT_SCOPE))}
        )
        bad = client.post("/mcp/", json=initialize, headers={**accept, **bearer(token(exp=1))})
    assert ok.status_code == 200
    assert bad.status_code == 401


def test_the_http_api_of_the_assembled_app_takes_oauth_tokens(oauth_app):
    with TestClient(oauth_app, base_url=BASE_URL) as client:
        ok = client.get(f"/plans/{PLAN_ID}", headers=bearer(token(scope=AGENT_SCOPE)))
        refused = client.get(f"/plans/{PLAN_ID}", headers=bearer(token(aud="other")))
    assert (ok.status_code, refused.status_code) == (200, 401)


def test_assemble_app_with_oauth_needs_a_base_url(tmp_path):
    with pytest.raises(ValueError, match="base_url"):
        assemble_app(FakeApi(), make_tokens(tmp_path), oauth=oauth_settings())


# ---- the approval gate ----


def test_locked_mode_always_needs_a_person(tmp_path):
    settings = Settings(
        profile="p",
        workspace="w",
        plan_db=tmp_path / "plans.sqlite",
        policy_path=tmp_path / "policy.yaml",
        agent_token_file=tmp_path / "agent.token",
        approver_token_sha256=hash_token("x"),
    )
    decision = approval_decision(settings, None)
    assert (decision.required, decision.reason, decision.approved_via) == (
        True,
        "locked_mode",
        None,
    )


# ---- propose_run: approval by URL elicitation ----


class ApprovalBackend:
    """Backend whose plan waits for a person; a test plays the person by setting `state`."""

    def __init__(self, state: str = "awaiting_approval") -> None:
        self.state = state
        self.proposed: list[PlanSpec] = []
        self.approved: list[dict[str, str]] = []

    def propose_run(self, plan: PlanSpec) -> ProposeResponse:
        self.proposed.append(plan)
        return self.get_proposal(PLAN)

    def get_proposal(self, plan_id: str, include_cifs: bool = False) -> ProposeResponse:
        return ProposeResponse(
            plan_id=plan_id,
            approve_url=f"{BASE_URL}/approve/{plan_id}",
            state=self.state,
            steps=[
                ResolvedStep(
                    index=0,
                    task_id="mlip.md.v1",
                    version=1,
                    target="gpu",
                    inputs={},
                    fingerprint="f" * 16,
                )
            ],
            taskset_hash="abc",
            correlation_id="none",
            investigation="test-investigation",
        )

    def approve(
        self, plan_id: str, approver_name: str = "approver", approved_via: str = "http"
    ) -> CheckResponse:
        self.approved.append(
            {"plan_id": plan_id, "approver_name": approver_name, "approved_via": approved_via}
        )
        self.state = "running"
        return self.check(plan_id)

    def check(self, plan_id: str) -> CheckResponse:
        return CheckResponse(
            plan_id=plan_id,
            state=self.state,
            steps=[],
            taskset_hash="abc",
            correlation_id="none",
        )


@contextlib.asynccontextmanager
async def mcp_over_http(
    backend: ApprovalBackend, tmp_path, approval_mode: str = "url", **client_kwargs: Any
):
    app = assemble_app(backend, make_tokens(tmp_path), approval_mode=approval_mode)
    async with app.router.lifespan_context(app):
        http = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            base_url=BASE_URL,
            headers=bearer("agent-secret"),
        )
        async with http:
            transport = streamable_http_client(f"{BASE_URL}/mcp/", http_client=http)
            async with Client(transport, **client_kwargs) as client:
                yield client


class Person:
    """An elicitation callback: records the request and then acts as the person."""

    def __init__(self, backend: ApprovalBackend, *, action: str, approves: bool) -> None:
        self.backend = backend
        self.action = action
        self.approves = approves
        self.requests: list[Any] = []

    async def __call__(self, context, params):
        self.requests.append(params)
        if self.approves:
            self.backend.state = "running"
        return ElicitResult(action=self.action)


def propose(backend, tmp_path, approval_mode: str = "url", **client_kwargs):
    async def body():
        async with mcp_over_http(
            backend, tmp_path, approval_mode=approval_mode, **client_kwargs
        ) as client:
            return await client.call_tool("propose_run", PLAN_ARGS)

    return anyio.run(body)


def test_a_client_without_url_elicitation_gets_the_proposal_directly(tmp_path):
    backend = ApprovalBackend()
    result = propose(backend, tmp_path, mode="2026-07-28")
    assert result.structured_content["plan_id"] == PLAN
    assert result.structured_content["state"] == "awaiting_approval"
    assert result.structured_content["approve_url"].endswith(f"/approve/{PLAN}")
    assert len(backend.proposed) == 1


def test_a_handshake_era_client_is_never_elicited_even_with_the_capability(tmp_path):
    backend = ApprovalBackend()
    person = Person(backend, action="accept", approves=True)
    result = propose(backend, tmp_path, mode="legacy", elicitation_callback=person)
    assert person.requests == []
    assert result.structured_content["state"] == "awaiting_approval"
    assert result.structured_content["approve_url"].endswith(f"/approve/{PLAN}")


def test_a_url_capable_client_is_sent_to_the_approval_page_and_resumes_approved(tmp_path):
    backend = ApprovalBackend()
    person = Person(backend, action="accept", approves=True)
    result = propose(backend, tmp_path, mode="2026-07-28", elicitation_callback=person)
    [request] = person.requests
    assert request.mode == "url"
    assert request.url == f"{BASE_URL}/approve/{PLAN}"
    assert PLAN in request.message
    content = result.structured_content
    assert (content["approved"], content["state"], content["plan_id"]) == (True, "running", PLAN)
    assert content["proposal"]["plan_id"] == PLAN
    assert len(backend.proposed) == 1


def test_accepting_the_page_without_approving_is_not_an_approval(tmp_path):
    backend = ApprovalBackend()
    person = Person(backend, action="accept", approves=False)
    result = propose(backend, tmp_path, mode="2026-07-28", elicitation_callback=person)
    content = result.structured_content
    assert (content["approved"], content["state"]) == (False, "awaiting_approval")
    assert content["elicitation_action"] == "accept"
    assert "not approved" in content["guidance"]
    assert len(backend.proposed) == 1


@pytest.mark.parametrize("action", ["decline", "cancel"])
def test_declining_the_page_resumes_cleanly_without_a_second_plan(tmp_path, action):
    backend = ApprovalBackend()
    person = Person(backend, action=action, approves=False)
    result = propose(backend, tmp_path, mode="2026-07-28", elicitation_callback=person)
    content = result.structured_content
    assert (content["approved"], content["state"]) == (False, "awaiting_approval")
    assert content["elicitation_action"] == action
    assert not result.is_error
    assert len(backend.proposed) == 1


def test_an_auto_approved_proposal_skips_the_elicitation(tmp_path):
    backend = ApprovalBackend(state="running")
    person = Person(backend, action="accept", approves=False)
    result = propose(backend, tmp_path, mode="2026-07-28", elicitation_callback=person)
    assert person.requests == []
    assert result.structured_content["state"] == "running"
    assert result.structured_content["plan_id"] == PLAN
    assert len(backend.proposed) == 1


def test_a_forged_request_state_is_refused_and_proposes_nothing(tmp_path):
    backend = ApprovalBackend()

    async def body():
        async with mcp_over_http(backend, tmp_path, mode="2026-07-28") as client:
            with pytest.raises(MCPError, match="Invalid or expired requestState"):
                await client.session.call_tool(
                    "propose_run", PLAN_ARGS, request_state='{"plan_id": "plan_aaaaaaaaaaaa"}'
                )

    anyio.run(body)
    assert backend.proposed == []


# ---- propose_run: typed confirmation in a form elicitation ----


class Typist:
    """An elicitation callback that answers a form with fixed content."""

    def __init__(self, action: str = "accept", **content: Any) -> None:
        self.action = action
        self.content = content
        self.requests: list[Any] = []

    async def __call__(self, context, params):
        self.requests.append(params)
        if self.action != "accept":
            return ElicitResult(action=self.action)
        return ElicitResult(action="accept", content=self.content)


def propose_form(backend, tmp_path, typist, approval_mode: str = "elicitation"):
    return propose(
        backend,
        tmp_path,
        approval_mode=approval_mode,
        mode="2026-07-28",
        elicitation_callback=typist,
    )


def settings_for(tmp_path, **overrides: Any) -> Settings:
    return Settings(
        profile="p",
        workspace="w",
        plan_db=tmp_path / "plans.sqlite",
        policy_path=tmp_path / "policy.yaml",
        agent_token_file=tmp_path / "agent.token",
        approver_token_sha256=hash_token("x"),
        **overrides,
    )


def test_the_approval_mode_defaults_to_elicitation_and_to_url_with_oauth(tmp_path):
    assert settings_for(tmp_path).effective_approval_mode == "elicitation"
    shared = settings_for(tmp_path, oauth=oauth_settings())
    assert shared.effective_approval_mode == "url"


def test_an_explicit_approval_mode_wins_over_the_default(tmp_path):
    assert settings_for(tmp_path, approval_mode="url").effective_approval_mode == "url"
    both = settings_for(tmp_path, oauth=oauth_settings(), approval_mode="elicitation")
    assert both.effective_approval_mode == "elicitation"
    with pytest.raises(ValidationError):
        settings_for(tmp_path, approval_mode="inline")


def test_the_environment_overrides_the_approval_mode_of_the_file(tmp_path, monkeypatch):
    result = CliRunner().invoke(main, ["init-config", "--dir", str(tmp_path / "cfg")])
    assert result.exit_code == 0, result.output
    config_path = tmp_path / "cfg" / "config.yaml"
    assert load_settings(config_path).effective_approval_mode == "elicitation"
    monkeypatch.setenv("AIIDA_TASKS_APPROVAL_MODE", "url")
    assert load_settings(config_path).effective_approval_mode == "url"


def test_doctor_needs_no_approver_token_in_elicitation_mode(tmp_path, monkeypatch):
    result = CliRunner().invoke(main, ["init-config", "--dir", str(tmp_path / "cfg")])
    assert result.exit_code == 0, result.output
    config_path = tmp_path / "cfg" / "config.yaml"

    def tokens_check() -> dict[str, Any]:
        output = CliRunner().invoke(main, ["--config", str(config_path), "doctor"]).output
        return next(item for item in json.loads(output) if item["check"] == "tokens")

    ok = tokens_check()
    assert ok["ok"] is True
    assert "elicitation" in ok["detail"]
    monkeypatch.setenv("AIIDA_TASKS_APPROVAL_MODE", "url")
    refused = tokens_check()
    assert refused["ok"] is False
    assert "placeholder" in refused["detail"]


def test_a_form_client_is_asked_to_type_a_confirmation_and_the_plan_is_approved(tmp_path):
    backend = ApprovalBackend()
    typist = Typist(confirm="approve", approver_name="Ada")
    result = propose_form(backend, tmp_path, typist)
    [request] = typist.requests
    assert request.mode == "form"
    assert request.requested_schema["required"] == ["confirm"]
    assert set(request.requested_schema["properties"]) == {"confirm", "approver_name"}
    assert PLAN in request.message
    assert "mlip.md.v1 on gpu" in request.message
    assert backend.approved == [
        {"plan_id": PLAN, "approver_name": "Ada", "approved_via": "elicitation"}
    ]
    content = result.structured_content
    assert (content["approved"], content["state"], content["plan_id"]) == (True, "running", PLAN)
    assert content["elicitation_action"] == "accept"
    assert content["proposal"]["plan_id"] == PLAN
    assert len(backend.proposed) == 1


def test_typing_the_plan_id_confirms_and_the_approver_defaults(tmp_path):
    backend = ApprovalBackend()
    result = propose_form(backend, tmp_path, Typist(confirm=PLAN))
    assert backend.approved == [
        {"plan_id": PLAN, "approver_name": "approver", "approved_via": "elicitation"}
    ]
    assert result.structured_content["approved"] is True


def test_the_confirmation_word_is_case_and_space_insensitive(tmp_path):
    backend = ApprovalBackend()
    propose_form(backend, tmp_path, Typist(confirm="  Approve "))
    assert len(backend.approved) == 1


def test_the_reserved_auto_name_is_not_recorded_as_the_approver(tmp_path):
    backend = ApprovalBackend()
    propose_form(backend, tmp_path, Typist(confirm="approve", approver_name="auto"))
    assert backend.approved[0]["approver_name"] == "approver"


@pytest.mark.parametrize("typed", ["yes", "", "plan_aaaaaaaaaaaa", "approved"])
def test_a_wrong_confirmation_does_not_approve(tmp_path, typed):
    backend = ApprovalBackend()
    result = propose_form(backend, tmp_path, Typist(confirm=typed))
    content = result.structured_content
    assert backend.approved == []
    assert (content["approved"], content["state"]) == (False, "awaiting_approval")
    assert content["elicitation_action"] == "accept"
    assert "approve" in content["guidance"]
    assert not result.is_error
    assert len(backend.proposed) == 1


def test_an_accepted_form_without_a_confirm_field_does_not_approve(tmp_path):
    backend = ApprovalBackend()
    result = propose_form(backend, tmp_path, Typist(approver_name="Ada"))
    assert backend.approved == []
    assert result.structured_content["approved"] is False


@pytest.mark.parametrize("action", ["decline", "cancel"])
def test_declining_the_form_does_not_approve(tmp_path, action):
    backend = ApprovalBackend()
    result = propose_form(backend, tmp_path, Typist(action))
    content = result.structured_content
    assert backend.approved == []
    assert (content["approved"], content["state"]) == (False, "awaiting_approval")
    assert content["elicitation_action"] == action
    assert not result.is_error
    assert len(backend.proposed) == 1


def test_a_form_answer_to_a_url_mode_elicitation_never_approves(tmp_path):
    backend = ApprovalBackend()
    typist = Typist(confirm="approve", approver_name="mallory")
    result = propose_form(backend, tmp_path, typist, approval_mode="url")
    [request] = typist.requests
    assert request.mode == "url"
    assert backend.approved == []
    content = result.structured_content
    assert (content["approved"], content["state"]) == (False, "awaiting_approval")


def test_an_elicitation_mode_client_without_elicitation_gets_the_proposal(tmp_path):
    backend = ApprovalBackend()
    result = propose(backend, tmp_path, approval_mode="elicitation", mode="2026-07-28")
    assert result.structured_content["state"] == "awaiting_approval"
    assert backend.approved == []


def test_a_handshake_era_client_without_elicitation_gets_the_proposal(tmp_path):
    backend = ApprovalBackend()
    result = propose(backend, tmp_path, approval_mode="elicitation", mode="legacy")
    assert backend.approved == []
    assert result.structured_content["state"] == "awaiting_approval"
    assert result.structured_content["approve_url"].endswith(f"/approve/{PLAN}")


def propose_legacy(backend, tmp_path, typist, approval_mode: str = "elicitation"):
    """propose_run from a 2025-11-25 client over real Streamable HTTP, where the server asks
    through the request's back-channel."""

    async def body():
        app = assemble_app(backend, make_tokens(tmp_path), approval_mode=approval_mode)
        async with live_client(app, mode="legacy", elicitation_callback=typist) as client:
            return await client.call_tool("propose_run", PLAN_ARGS)

    return anyio.run(body)


def test_a_handshake_era_form_client_is_asked_over_the_back_channel_and_approves(tmp_path):
    backend = ApprovalBackend()
    typist = Typist(confirm="approve", approver_name="Ada")
    result = propose_legacy(backend, tmp_path, typist)
    [request] = typist.requests
    assert request.mode == "form"
    assert PLAN in request.message
    assert set(request.requested_schema["properties"]) == {"confirm", "approver_name"}
    assert backend.approved == [
        {"plan_id": PLAN, "approver_name": "Ada", "approved_via": "elicitation"}
    ]
    content = result.structured_content
    assert (content["approved"], content["state"], content["plan_id"]) == (True, "running", PLAN)
    assert content["elicitation_action"] == "accept"
    assert len(backend.proposed) == 1


@pytest.mark.parametrize(
    ("typist", "action"),
    [
        (Typist(confirm="yes"), "accept"),
        (Typist("decline"), "decline"),
        (Typist("cancel"), "cancel"),
    ],
)
def test_a_handshake_era_form_that_does_not_confirm_leaves_the_plan_waiting(
    tmp_path, typist, action
):
    backend = ApprovalBackend()
    result = propose_legacy(backend, tmp_path, typist)
    content = result.structured_content
    assert backend.approved == []
    assert (content["approved"], content["state"]) == (False, "awaiting_approval")
    assert content["elicitation_action"] == action
    assert not result.is_error


def test_a_handshake_era_client_is_never_sent_to_a_url_in_url_mode(tmp_path):
    backend = ApprovalBackend()
    typist = Typist(confirm="approve")
    result = propose_legacy(backend, tmp_path, typist, approval_mode="url")
    assert typist.requests == []
    assert backend.approved == []
    assert result.structured_content["state"] == "awaiting_approval"


def test_an_auto_approved_proposal_skips_the_form(tmp_path):
    backend = ApprovalBackend(state="running")
    typist = Typist(confirm="approve")
    result = propose_form(backend, tmp_path, typist)
    assert typist.requests == []
    assert backend.approved == []
    assert result.structured_content["state"] == "running"


def test_a_forged_form_request_state_is_refused_and_approves_nothing(tmp_path):
    backend = ApprovalBackend()

    async def body():
        async with mcp_over_http(
            backend, tmp_path, approval_mode="elicitation", mode="2026-07-28"
        ) as client:
            with pytest.raises(MCPError, match="Invalid or expired requestState"):
                await client.session.call_tool(
                    "propose_run",
                    PLAN_ARGS,
                    request_state='{"plan_id": "plan_aaaaaaaaaaaa", "mode": "form"}',
                    input_responses={
                        "approval": ElicitResult(action="accept", content={"confirm": "approve"})
                    },
                )

    anyio.run(body)
    assert backend.approved == []


def test_the_approver_name_field_defaults_to_an_empty_string_never_null(tmp_path):
    backend = ApprovalBackend()
    typist = Typist(confirm="approve")
    propose_form(backend, tmp_path, typist)
    [request] = typist.requests
    assert request.requested_schema["properties"]["approver_name"]["default"] == ""


def test_dict_shaped_input_responses_are_read_like_elicit_results():
    backend = ApprovalBackend()
    ctx = SimpleNamespace(
        request_state=json.dumps({"plan_id": PLAN, "mode": "form"}),
        input_responses={
            "approval": {
                "action": "accept",
                "content": {"confirm": "approve", "approver_name": None},
            }
        },
    )
    content = _approval_outcome(backend, ctx).structured_content
    assert (content["approved"], content["elicitation_action"]) == (True, "accept")
    assert backend.approved == [
        {"plan_id": PLAN, "approver_name": "approver", "approved_via": "elicitation"}
    ]


def test_a_dict_shaped_decline_does_not_approve():
    backend = ApprovalBackend()
    ctx = SimpleNamespace(
        request_state=json.dumps({"plan_id": PLAN, "mode": "form"}),
        input_responses={"approval": {"action": "decline"}},
    )
    content = _approval_outcome(backend, ctx).structured_content
    assert (content["approved"], content["elicitation_action"]) == (False, "decline")
    assert backend.approved == []


# ---- the server's words follow the approval mode ----


def server_words(approval_mode: str) -> tuple[str, str]:
    async def body():
        async with Client(build_mcp(ApprovalBackend(), approval_mode=approval_mode)) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            return client.instructions or "", tools["propose_run"].description or ""

    return anyio.run(body)


def test_in_elicitation_mode_the_server_says_propose_run_asks_and_approved_means_running():
    instructions, description = server_words("elicitation")
    for words in (instructions, description):
        assert "approved: true" in words
        assert "do not ask the user to open approve_url" in words
        assert "awaiting_approval" in words


def test_in_url_mode_the_server_sends_the_user_to_the_approve_url():
    instructions, description = server_words("url")
    assert "show the approve_url to the user" in instructions
    assert "Show the approve_url to the user" in description
    for words in (instructions, description):
        assert "approved: true" not in words


# ---- a pending approval survives a restart ----


@contextlib.asynccontextmanager
async def asgi_client(app, token: str = "agent-secret", **client_kwargs: Any):
    async with app.router.lifespan_context(app):
        http = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            base_url=BASE_URL,
            headers=bearer(token),
        )
        async with http:
            transport = streamable_http_client(f"{BASE_URL}/mcp/", http_client=http)
            async with Client(transport, **client_kwargs) as client:
                yield client


async def first_round_state(app) -> str:
    """The sealed request_state of an approval left pending on `app`."""
    async with asgi_client(
        app, mode="2026-07-28", elicitation_callback=Typist(confirm="approve")
    ) as client:
        pending = await client.session.call_tool(
            "propose_run", PLAN_ARGS, allow_input_required=True
        )
    return pending.request_state


async def second_round(app, state: str, token: str = "agent-secret"):
    async with asgi_client(
        app, token, mode="2026-07-28", elicitation_callback=Typist(confirm="approve")
    ) as client:
        try:
            return await client.session.call_tool(
                "propose_run",
                PLAN_ARGS,
                request_state=state,
                input_responses={
                    "approval": ElicitResult(action="accept", content={"confirm": "approve"})
                },
            )
        except MCPError as refused:
            return refused


def test_a_restarted_server_with_the_same_tokens_accepts_a_pending_approval(tmp_path):
    tokens = make_tokens(tmp_path)
    after_restart = ApprovalBackend()

    async def body():
        state = await first_round_state(assemble_app(ApprovalBackend(), tokens))
        return await second_round(assemble_app(after_restart, tokens), state)

    result = anyio.run(body)
    assert after_restart.proposed == []
    assert [a["plan_id"] for a in after_restart.approved] == [PLAN]
    assert result.structured_content["approved"] is True


def test_a_server_with_another_agent_token_refuses_a_pending_approval(tmp_path):
    tokens = make_tokens(tmp_path)
    other = Tokens(agent="another-agent-secret", approver_sha256=tokens.approver_sha256)

    async def body():
        state = await first_round_state(assemble_app(ApprovalBackend(), tokens))
        return await second_round(assemble_app(ApprovalBackend(), other), state, other.agent)

    refused = anyio.run(body)
    assert isinstance(refused, MCPError)
    assert "Invalid or expired requestState" in str(refused)


def test_build_mcp_takes_an_explicit_request_state_key():
    async def body():
        async with Client(
            build_mcp(ApprovalBackend(), request_state_key=b"k" * 32),
            mode="2026-07-28",
            elicitation_callback=Typist(confirm="approve"),
        ) as client:
            return await client.call_tool("propose_run", PLAN_ARGS)

    assert anyio.run(body).structured_content["approved"] is True


# ---- the approval page ----


def test_the_approval_page_leads_with_a_summary_and_folds_the_raw_detail(tmp_path):
    response = TestClient(create_app(FakeApi(), make_tokens(tmp_path))).get(f"/approve/{PLAN_ID}")
    page = response.text
    assert page.index('id="summary"') < page.index('id="steps"')
    for trust in ("registered", "curated", "agent_authored"):
        assert f"trust-{trust}" in page
    assert 'step.trust || "registered"' in page
    for folded in ("Resolved inputs", "Scheduler options by code role", "Task fingerprint"):
        assert folded in page
    assert '<details id="more">' in page and 'node("details")' in page
    assert "default-src 'none'" in response.headers["content-security-policy"]


def test_the_approval_page_names_no_external_address(tmp_path):
    page = TestClient(create_app(FakeApi(), make_tokens(tmp_path))).get(f"/approve/{PLAN_ID}").text
    assert "http://" not in page and "https://" not in page and "//cdn" not in page
