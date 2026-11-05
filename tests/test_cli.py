"""The `aiida-tasks` CLI: JSON output, token routing, bind rules, config and token files."""

from __future__ import annotations

import json
import logging
import stat

import pytest
from click.testing import CliRunner

from aiida_tasks.adapters import cli
from aiida_tasks.adapters.cli import main
from aiida_tasks.models import Issue, TaskError


class FakeClient:
    def __init__(self, token: str, base_url: str) -> None:
        self.token = token
        self.base_url = base_url

    def __getattr__(self, name: str):
        def call(*args, **kwargs):
            if name == "stop":
                raise TaskError([Issue(code="forbidden", message="approver only")], status=403)
            return {"method": name, "args": list(args), "kwargs": kwargs}

        return call


@pytest.fixture
def clients(monkeypatch):
    made: list[FakeClient] = []

    def factory(settings, token):
        client = FakeClient(token, settings.base_url)
        made.append(client)
        return client

    monkeypatch.setattr(cli, "make_client", factory)
    return made


@pytest.fixture
def config(tmp_path):
    base = tmp_path / "cfg"
    result = CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    assert result.exit_code == 0, result.output
    return base / "config.yaml", base


EXPECTED_METHODS = {"search_tasks", "check", "list_chains", "get_result"}


def _tokens(base):
    return (base / "agent.token").read_text().strip(), (base / "approver.token").read_text().strip()


def test_approve_uses_approver_token(config, clients):
    config_path, base = config
    agent, approver = _tokens(base)
    result = CliRunner().invoke(
        main, ["--config", str(config_path), "approve", "plan_0123456789ab"]
    )
    assert result.exit_code == 0, result.output
    assert clients[-1].token == approver
    assert json.loads(result.output)["method"] == "approve"


@pytest.mark.parametrize(
    "args",
    [
        ["search"],
        ["check", "plan_0123456789ab"],
        ["list", "--active"],
        ["result", "11111111-2222-3333-4444-555555555555"],
    ],
)
def test_agent_commands_use_agent_token(config, clients, args):
    config_path, base = config
    agent, approver = _tokens(base)
    result = CliRunner().invoke(main, ["--config", str(config_path), *args])
    assert result.exit_code == 0, result.output
    assert clients[-1].token == agent
    assert json.loads(result.output)["method"] in EXPECTED_METHODS


def test_continue_passes_override_flags(config, clients):
    config_path, _ = config
    result = CliRunner().invoke(
        main,
        ["--config", str(config_path), "continue", "plan_0123456789ab", "--override", "completed"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["kwargs"] == {"override_flags": ["completed"]}


def test_propose_reads_plan_file(config, clients, tmp_path):
    config_path, _ = config
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"steps": [{"task_id": "md.mlip.v1", "inputs": {}}]}))
    result = CliRunner().invoke(main, ["--config", str(config_path), "propose", str(plan)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["method"] == "propose_run"
    assert payload["args"][0]["steps"][0]["task_id"] == "md.mlip.v1"


def test_propose_rejects_invalid_plan(config, clients, tmp_path):
    config_path, _ = config
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"steps": "nope"}))
    result = CliRunner().invoke(main, ["--config", str(config_path), "propose", str(plan)])
    assert result.exit_code != 0


def test_task_error_is_json_on_stderr_with_exit_1(config, clients):
    config_path, _ = config
    result = CliRunner().invoke(main, ["--config", str(config_path), "stop", "plan_0123456789ab"])
    assert result.exit_code == 1
    assert "forbidden" in result.stderr
    assert result.stdout == ""


def test_pretty_indents_output(config, clients):
    config_path, _ = config
    result = CliRunner().invoke(main, ["--config", str(config_path), "--pretty", "search"])
    assert result.exit_code == 0
    assert "\n  " in result.output


def test_missing_config_is_a_clean_error(tmp_path):
    result = CliRunner().invoke(main, ["--config", str(tmp_path / "none.yaml"), "search"])
    assert result.exit_code == 1
    assert "config file not found" in result.output


def test_serve_refuses_non_loopback_without_tls(monkeypatch):
    monkeypatch.delenv("AIIDA_TASKS_ALLOW_CONTAINER_BIND", raising=False)
    result = CliRunner().invoke(main, ["serve", "--host", "0.0.0.0"])
    assert result.exit_code == 2
    assert "refusing to bind 0.0.0.0" in result.output


def test_serve_accepts_non_loopback_with_container_override(monkeypatch, caplog, config):
    config_path, _ = config
    monkeypatch.setenv("AIIDA_TASKS_ALLOW_CONTAINER_BIND", "1")
    import aiida_tasks.service as service

    def fake_build(settings, **kwargs):
        raise RuntimeError("reached build_service")

    monkeypatch.setattr(service, "build_service", fake_build)
    with caplog.at_level(logging.WARNING, logger="aiida_tasks.adapters.cli"):
        result = CliRunner().invoke(
            main, ["--config", str(config_path), "serve", "--host", "0.0.0.0"]
        )
    assert isinstance(result.exception, RuntimeError)
    assert "reached build_service" in str(result.exception)
    assert any("without TLS" in record.message for record in caplog.records)


def test_serve_requires_both_tls_files(tmp_path):
    cert = tmp_path / "cert.pem"
    cert.write_text("x")
    result = CliRunner().invoke(main, ["serve", "--tls-certfile", str(cert)])
    assert result.exit_code == 2
    assert "both" in result.output


def test_init_config_creates_0600_token_files(tmp_path):
    base = tmp_path / "cfg"
    result = CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    assert result.exit_code == 0, result.output
    for name in ("agent.token", "approver.token"):
        assert stat.S_IMODE((base / name).stat().st_mode) == 0o600
    config_text = (base / "config.yaml").read_text()
    assert f'agent_token_file: "{base}/agent.token"' in config_text
    assert (base / "policy.yaml").exists()
    assert json.loads(result.output)["tokens"]["agent"]["created"] is True


def test_init_config_keeps_existing_tokens(tmp_path):
    base = tmp_path / "cfg"
    CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    before = _tokens(base)
    result = CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    assert result.exit_code == 0
    assert _tokens(base) == before
    assert json.loads(result.output)["tokens"]["approver"]["created"] is False


def test_token_generate_does_not_print_secret_by_default(tmp_path):
    base = tmp_path / "cfg"
    CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    config_path = base / "config.yaml"
    (base / "approver.token").unlink()
    result = CliRunner().invoke(
        main, ["--config", str(config_path), "token", "generate", "--role", "approver"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["created"] is True
    assert "token" not in payload
    assert stat.S_IMODE((base / "approver.token").stat().st_mode) == 0o600
    shown = CliRunner().invoke(
        main, ["--config", str(config_path), "token", "generate", "--role", "approver", "--show"]
    )
    assert json.loads(shown.output)["created"] is False
    assert json.loads(shown.output)["token"] == (base / "approver.token").read_text().strip()


def test_init_config_writes_container_paths_and_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("AIIDA_TASKS_PROFILE", "containerised")
    base = tmp_path / "config"
    result = CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    assert result.exit_code == 0, result.output
    text = (base / "config.yaml").read_text()
    assert 'profile: "containerised"' in text
    assert f'plan_db: "{base}/plans.sqlite"' in text
    assert f'policy_path: "{base}/policy.yaml"' in text
    assert f'approver_token_file: "{base}/approver.token"' in text


def test_init_config_is_idempotent_and_never_rotates(tmp_path, monkeypatch):
    monkeypatch.setenv("AIIDA_TASKS_PROFILE", "first")
    base = tmp_path / "config"
    CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    text_before = (base / "config.yaml").read_text()
    tokens_before = _tokens(base)
    monkeypatch.setenv("AIIDA_TASKS_PROFILE", "second")
    result = CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["written"] == []
    assert (base / "config.yaml").read_text() == text_before
    assert _tokens(base) == tokens_before
