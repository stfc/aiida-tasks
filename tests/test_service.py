"""Service wiring: policy checked against the config, the facade and transports assembled, MCP
lifespan through the parent app, allowed hosts."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient
from transport_fakes import FakeApi, make_tokens

from aiida_tasks import service
from aiida_tasks.api import AiidaTasks
from aiida_tasks.auth import hash_token
from aiida_tasks.config import Settings, TargetConfig
from aiida_tasks.service import allowed_hosts_from_env, assemble_app, build_service

LOOPBACK = "http://127.0.0.1:8765"


def _settings(tmp_path, policy: str = "tasks: {}\n", targets=None) -> Settings:
    make_tokens(tmp_path)
    (tmp_path / "policy.yaml").write_text(policy)
    return Settings(
        profile="test",
        workspace="w",
        plan_db=tmp_path / "plans.sqlite",
        policy_path=tmp_path / "policy.yaml",
        agent_token_file=tmp_path / "agent.token",
        approver_token_sha256=hash_token("approver-secret"),
        targets=targets if targets is not None else {"local": TargetConfig(computer="localhost")},
    )


class InlineWorker:
    """Runs callables on the calling thread, so the service can be built without a profile."""

    def __init__(self):
        self.profiles: list[str] = []

    def load_profile(self, profile):
        self.profiles.append(profile)

    def run(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)


def _initialize(client: TestClient, token: str, path: str = "/mcp", **kwargs):
    return client.post(
        path,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
        **kwargs,
    )


def test_allowed_hosts_from_env_parses_comma_list():
    assert allowed_hosts_from_env({}) is None
    assert allowed_hosts_from_env({"AIIDA_TASKS_ALLOWED_HOSTS": " "}) is None
    assert allowed_hosts_from_env({"AIIDA_TASKS_ALLOWED_HOSTS": "a.example:8765, b.example:*"}) == [
        "a.example:8765",
        "b.example:*",
    ]


def test_mcp_initialize_works_through_parent_app(tmp_path):
    tokens = make_tokens(tmp_path)
    app = assemble_app(FakeApi(), tokens)
    with TestClient(app, base_url=LOOPBACK) as client:
        response = _initialize(client, tokens.agent)
    assert response.status_code == 200, response.text
    assert "serverInfo" in response.text
    assert "aiida-tasks" in response.text


@pytest.mark.parametrize("path", ["/mcp", "/mcp/"])
def test_mcp_post_is_served_directly_without_a_redirect(tmp_path, path):
    tokens = make_tokens(tmp_path)
    app = assemble_app(FakeApi(), tokens)
    with TestClient(app, base_url=LOOPBACK) as client:
        response = _initialize(client, tokens.agent, path, follow_redirects=False)
    assert response.status_code == 200, response.text
    assert "aiida-tasks" in response.text


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_mcp_get_and_delete_without_a_trailing_slash_are_not_redirected(tmp_path, method):
    tokens = make_tokens(tmp_path)
    with TestClient(assemble_app(FakeApi(), tokens), base_url=LOOPBACK) as client:
        response = client.request(
            method,
            "/mcp",
            headers={
                "Authorization": f"Bearer {tokens.agent}",
                "Accept": "application/json, text/event-stream",
            },
            follow_redirects=False,
        )
    assert response.status_code not in (307, 308)


def test_the_mcp_401_is_not_a_redirect_either(tmp_path):
    tokens = make_tokens(tmp_path)
    with TestClient(assemble_app(FakeApi(), tokens), base_url=LOOPBACK) as client:
        response = _initialize(client, "wrong-token", follow_redirects=False)
    assert response.status_code == 401


def test_mcp_rejects_missing_token(tmp_path):
    tokens = make_tokens(tmp_path)
    with TestClient(assemble_app(FakeApi(), tokens), base_url=LOOPBACK) as client:
        response = _initialize(client, "wrong-token")
    assert response.status_code == 401


def test_mcp_honours_allowed_hosts(tmp_path):
    tokens = make_tokens(tmp_path)
    app = assemble_app(FakeApi(), tokens, ["testserver"])
    with TestClient(app) as client:
        response = _initialize(client, tokens.agent)
    assert response.status_code == 200, response.text


def test_build_service_assembles_the_facade_app_and_reconciler(
    aiida_profile_clean, tmp_path, monkeypatch
):
    monkeypatch.setattr(service, "AiiDAWorker", InlineWorker)
    settings = _settings(tmp_path)
    api, app, reconciler = build_service(settings)

    assert isinstance(api, AiidaTasks)
    assert app is not None
    assert reconciler is not None
    assert settings.plan_db.exists()


def test_a_policy_entry_naming_an_unknown_target_stops_the_service(
    aiida_profile_clean, tmp_path, monkeypatch
):
    monkeypatch.setattr(service, "AiiDAWorker", InlineWorker)
    policy = "tasks:\n  mlip.md.v1@1:\n    targets: [scarf]\n    default_target: scarf\n"
    with pytest.raises(ValueError, match="'scarf'.*not in the operator config"):
        build_service(_settings(tmp_path, policy=policy))


def test_policy_problems_are_logged_and_do_not_stop_the_service(
    aiida_profile_clean, tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(service, "AiiDAWorker", InlineWorker)
    policy = "tasks:\n  no.such.task@1:\n    targets: [local]\n    default_target: local\n"
    with caplog.at_level(logging.WARNING, logger="aiida_tasks.service"):
        api, _app, _reconciler = build_service(_settings(tmp_path, policy=policy))

    assert isinstance(api, AiidaTasks)
    assert any("no.such.task@1" in record.getMessage() for record in caplog.records)
