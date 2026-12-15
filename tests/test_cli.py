"""The `aiida-tasks` CLI: JSON output, token routing, bind rules, config, token files and doctor."""

from __future__ import annotations

import json
import logging
import signal
import stat
import threading
from dataclasses import dataclass, field
from types import SimpleNamespace

import click
import pytest
import yaml
from aiida import orm
from click.testing import CliRunner

from aiida_tasks.auth import authenticate, hash_token, load_tokens
from aiida_tasks.config import TargetConfig, load_settings
from aiida_tasks.models import Issue, ReloadResponse, TaskError
from aiida_tasks.ops import OPERATIONS
from aiida_tasks.policy import Policy
from aiida_tasks.transports import cli
from aiida_tasks.transports.cli import main

PLAN_ID = "plan_0123456789ab"
UUID = "11111111-2222-3333-4444-555555555555"
PLAN = {
    "investigation": "test-investigation",
    "steps": [{"task_id": "mlip.md.v1", "version": 1, "inputs": {}}],
}


class FakeClient:
    """Answers every call with its method name and arguments, so tests can see what was sent."""

    def __init__(self, token: str, base_url: str) -> None:
        self.token = token
        self.base_url = base_url

    def __getattr__(self, name: str):
        def call(*args, **kwargs):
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


TYPED = "typed-approver-token"
NAME = "Dr Test"


@pytest.fixture
def tty(monkeypatch):
    """The approver prompts see a terminal and the human types TYPED, then NAME."""
    monkeypatch.setattr(cli, "_stdin_is_tty", lambda: True)
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": TYPED)
    monkeypatch.setattr(cli, "_prompt_approver_name", lambda: NAME)


@pytest.fixture
def tty_out(monkeypatch):
    """stdout is a terminal, so `approver-token` may print."""
    monkeypatch.setattr(cli, "_stdout_is_tty", lambda: True)


def _agent_token(base):
    return (base / "agent.token").read_text().strip()


def _argv(tmp_path) -> dict[str, list[str]]:
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(PLAN))
    return {
        "search": ["search"],
        "propose": ["propose", str(plan)],
        "check": ["check", PLAN_ID],
        "list": ["list", "--active"],
        "result": ["result", UUID],
        "view": ["view", UUID, "chi_k", "--param", "max_frames=4"],
        "approve": ["approve", PLAN_ID],
        "continue": ["continue", PLAN_ID],
        "stop": ["stop", PLAN_ID],
        "reload": ["reload"],
        "advance": ["advance", PLAN_ID],
        "events": ["events"],
        "capabilities": ["capabilities"],
        "create-investigation": ["create-investigation", "inv-1", "--goal", "why"],
        "list-investigations": ["list-investigations"],
        "get-investigation": ["get-investigation", "inv-1"],
        "update-investigation": ["update-investigation", "inv-1", "--status", "done"],
        "session-start": ["session-start", "inv-1", "--harness", "opencode"],
        "session-end": ["session-end", UUID],
        "what-changed": ["what-changed", "inv-1"],
    }


def test_every_operation_with_a_command_is_invoked_with_its_scope_and_method(
    config, clients, tmp_path, tty
):
    config_path, base = config
    agent, approver = _agent_token(base), TYPED
    argv = _argv(tmp_path)
    with_command = [op for op in OPERATIONS if op.cli_name is not None]
    assert set(argv) == {op.cli_name for op in with_command}
    for op in with_command:
        result = CliRunner().invoke(main, ["--config", str(config_path), *argv[op.cli_name]])
        assert result.exit_code == 0, (op.name, result.output)
        expected_token = approver if op.scope == "approver" else agent
        assert clients[-1].token == expected_token, op.name
        assert json.loads(result.output)["method"] == op.name


def test_propose_takes_the_investigation_and_session_from_options(config, clients, tmp_path):
    config_path, _ = config
    plan = tmp_path / "bare.json"
    plan.write_text(json.dumps({"steps": PLAN["steps"]}))
    result = CliRunner().invoke(
        main,
        ["--config", str(config_path), "propose", str(plan), "--investigation", "inv-1"]
        + ["--session", UUID],
    )
    assert result.exit_code == 0, result.output
    spec = json.loads(result.output)["args"][0]
    assert spec["investigation"] == "inv-1"
    assert spec["session_id"] == UUID


def test_search_and_list_forward_detail_and_discovery_filters(config, clients):
    config_path, _ = config
    search = CliRunner().invoke(main, ["--config", str(config_path), "search", "md", "--full"])
    assert search.exit_code == 0, search.output
    assert json.loads(search.output) == {
        "method": "search_tasks",
        "args": ["md"],
        "kwargs": {"detail": "full"},
    }

    listed = CliRunner().invoke(
        main,
        [
            "--config",
            str(config_path),
            "list",
            "--state",
            "running",
            "--state",
            "paused",
            "--since",
            "2026-01-01T00:00:00+00:00",
            "--investigation",
            "inv-1",
            "--element",
            "Au",
            "--query",
            "smoke",
            "--task-id",
            "mlip.md.v1",
            "--limit",
            "15",
        ],
    )
    assert listed.exit_code == 0, listed.output
    assert json.loads(listed.output) == {
        "method": "list_chains",
        "args": [],
        "kwargs": {
            "states": ["running", "paused"],
            "task_id": "mlip.md.v1",
            "since": "2026-01-01T00:00:00+00:00",
            "active": False,
            "investigation": "inv-1",
            "element": "Au",
            "query": "smoke",
            "limit": 15,
        },
    }


def test_propose_without_an_investigation_is_refused_before_any_call(config, clients, tmp_path):
    config_path, _ = config
    plan = tmp_path / "bare.json"
    plan.write_text(json.dumps({"steps": PLAN["steps"]}))
    result = CliRunner().invoke(main, ["--config", str(config_path), "propose", str(plan)])
    assert result.exit_code == 1
    assert clients == []


def test_session_end_sends_the_transcript_file(config, clients, tmp_path):
    config_path, _ = config
    transcript = tmp_path / "t.jsonl"
    transcript.write_text('{"role": "user", "content": "hi"}\n')
    result = CliRunner().invoke(
        main, ["--config", str(config_path), "session-end", UUID, "--transcript", str(transcript)]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["method"] == "session_end"
    assert payload["args"] == [UUID, '{"role": "user", "content": "hi"}\n']


def test_session_start_collects_skills_and_mcp_versions(config, clients):
    config_path, _ = config
    result = CliRunner().invoke(
        main,
        ["--config", str(config_path), "session-start", "inv-1", "--harness", "opencode"]
        + ["--skill", "aiida-tasks=1.2", "--skill", "other=3", "--mcp", "aiida-tasks=0.1"],
    )
    assert result.exit_code == 0, result.output
    start = json.loads(result.output)["args"][0]
    assert start["skills"] == {"aiida-tasks": "1.2", "other": "3"}
    assert start["mcp"] == {"aiida-tasks": "0.1"}


def test_session_start_rejects_a_malformed_skill(config, clients):
    config_path, _ = config
    result = CliRunner().invoke(
        main,
        ["--config", str(config_path), "session-start", "inv-1", "--harness", "h"]
        + ["--skill", "noversion"],
    )
    assert result.exit_code == 2
    assert clients == []


def test_what_changed_passes_the_cursor_and_limit(config, clients):
    config_path, _ = config
    result = CliRunner().invoke(
        main,
        ["--config", str(config_path), "what-changed", "inv-1", "--after", "4", "--limit", "9"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["args"] == ["inv-1"]
    assert payload["kwargs"] == {"after_seq": 4, "limit": 9, "session_id": None}


def test_what_changed_passes_the_session_id(config, clients):
    config_path, _ = config
    result = CliRunner().invoke(
        main, ["--config", str(config_path), "what-changed", "inv-1", "--session", UUID]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["kwargs"]["session_id"] == UUID


def test_events_pages_all_plans_or_one_plan_with_the_cursor(config, clients):
    config_path, _ = config
    everything = CliRunner().invoke(
        main, ["--config", str(config_path), "events", "--after", "5", "--limit", "10"]
    )
    assert everything.exit_code == 0, everything.output
    payload = json.loads(everything.output)
    assert payload["method"] == "events"
    assert payload["kwargs"] == {"after": 5, "limit": 10}

    one = CliRunner().invoke(main, ["--config", str(config_path), "events", "--plan", PLAN_ID])
    assert one.exit_code == 0, one.output
    payload = json.loads(one.output)
    assert payload["method"] == "plan_events"
    assert payload["args"] == [PLAN_ID]
    assert payload["kwargs"] == {"after": 0, "limit": 100}


def test_events_rejects_a_limit_above_the_maximum(config, clients):
    config_path, _ = config
    result = CliRunner().invoke(
        main, ["--config", str(config_path), "events", "--limit", "100000"]
    )
    assert result.exit_code == 2
    assert clients == []


def test_approve_sends_the_typed_token(config, clients, tty):
    config_path, _ = config
    result = CliRunner().invoke(main, ["--config", str(config_path), "approve", PLAN_ID])
    assert result.exit_code == 0, result.output
    assert clients[-1].token == TYPED
    assert json.loads(result.output)["kwargs"] == {"approver_name": NAME}


def test_the_approver_name_is_asked_after_the_token_and_defaults(config, clients, monkeypatch):
    config_path, _ = config
    monkeypatch.setattr(cli, "_stdin_is_tty", lambda: True)
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": TYPED)
    typed = CliRunner().invoke(
        main, ["--config", str(config_path), "approve", PLAN_ID], input="Ada Lovelace\n"
    )
    assert json.loads(typed.output.splitlines()[-1])["kwargs"] == {"approver_name": "Ada Lovelace"}
    empty = CliRunner().invoke(
        main, ["--config", str(config_path), "approve", PLAN_ID], input="\n"
    )
    assert json.loads(empty.output.splitlines()[-1])["kwargs"] == {"approver_name": "approver"}


def test_stop_asks_for_no_name(config, clients, monkeypatch):
    config_path, _ = config
    monkeypatch.setattr(cli, "_stdin_is_tty", lambda: True)
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": TYPED)
    monkeypatch.setattr(cli, "_prompt_approver_name", lambda: pytest.fail("asked for a name"))
    result = CliRunner().invoke(main, ["--config", str(config_path), "stop", PLAN_ID])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("command", ["approve", "stop", "continue", "reload"])
def test_approver_commands_refuse_without_a_terminal(config, clients, command):
    config_path, _ = config
    args = [] if command == "reload" else [PLAN_ID]
    result = CliRunner().invoke(main, ["--config", str(config_path), command, *args])
    assert result.exit_code == 1
    assert "terminal" in result.output
    assert clients == []


def test_approver_token_is_not_read_from_the_environment_or_stdin(config, clients, monkeypatch):
    config_path, _ = config
    monkeypatch.setenv("APPROVER_TOKEN", "from-env")
    result = CliRunner().invoke(
        main, ["--config", str(config_path), "approve", PLAN_ID], input="piped-token\n"
    )
    assert result.exit_code == 1
    assert clients == []


def test_prompt_refuses_when_stdin_is_not_a_tty(monkeypatch):
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": pytest.fail("prompted"))
    with pytest.raises(click.ClickException, match="terminal"):
        cli._prompt_approver_token()


def test_prompt_reads_the_token_with_getpass_on_a_tty(monkeypatch):
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": "  secret \n")
    assert cli._prompt_approver_token() == "secret"


def test_an_empty_typed_token_is_refused(config, clients, monkeypatch):
    config_path, _ = config
    monkeypatch.setattr(cli, "_stdin_is_tty", lambda: True)
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": "   ")
    result = CliRunner().invoke(main, ["--config", str(config_path), "approve", PLAN_ID])
    assert result.exit_code == 1
    assert clients == []


def test_continue_passes_override_flags(config, clients, tty):
    config_path, _ = config
    result = CliRunner().invoke(
        main,
        ["--config", str(config_path), "continue", PLAN_ID, "--override", "completed"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["kwargs"] == {
        "override_flags": ["completed"],
        "approver_name": NAME,
    }


def test_view_passes_name_and_typed_parameters(config, clients):
    config_path, _ = config
    result = CliRunner().invoke(
        main,
        [
            "--config",
            str(config_path),
            "view",
            UUID,
            "chi_r",
            "--param",
            "max_frames=4",
            "--param",
            "window=welch",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["method"] == "get_view"
    assert payload["args"] == [UUID, "chi_r", {"max_frames": "4", "window": "welch"}]


def test_view_without_parameters_sends_none(config, clients):
    config_path, _ = config
    result = CliRunner().invoke(main, ["--config", str(config_path), "view", UUID, "chi_k"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["args"] == [UUID, "chi_k", None]


def test_view_rejects_a_parameter_without_a_value(config, clients):
    config_path, _ = config
    result = CliRunner().invoke(
        main, ["--config", str(config_path), "view", UUID, "chi_k", "--param", "max_frames"]
    )
    assert result.exit_code == 2
    assert clients == []


def test_propose_reads_plan_file(config, clients, tmp_path):
    config_path, _ = config
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(PLAN))
    result = CliRunner().invoke(main, ["--config", str(config_path), "propose", str(plan)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["method"] == "propose_run"
    assert payload["args"][0]["steps"][0]["task_id"] == "mlip.md.v1"


def test_propose_rejects_invalid_plan(config, clients, tmp_path):
    config_path, _ = config
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"steps": "nope"}))
    result = CliRunner().invoke(main, ["--config", str(config_path), "propose", str(plan)])
    assert result.exit_code != 0


def test_task_error_is_json_on_stderr_with_exit_1(config, monkeypatch, tty):
    config_path, _ = config

    class RefusingClient(FakeClient):
        def stop(self, plan_id):
            raise TaskError([Issue(code="forbidden", message="approver only")], status=403)

    monkeypatch.setattr(cli, "make_client", lambda settings, token: RefusingClient(token, ""))
    result = CliRunner().invoke(main, ["--config", str(config_path), "stop", PLAN_ID])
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
    with caplog.at_level(logging.WARNING, logger="aiida_tasks.transports.cli"):
        result = CliRunner().invoke(
            main, ["--config", str(config_path), "serve", "--host", "0.0.0.0"]
        )
    assert isinstance(result.exception, RuntimeError)
    assert "reached build_service" in str(result.exception)
    assert any("without TLS" in record.message for record in caplog.records)


def _serve_with(monkeypatch, caplog, config_path):
    import aiida_tasks.service as service

    def fake_build(settings, **kwargs):
        raise RuntimeError("reached build_service")

    monkeypatch.setattr(service, "build_service", fake_build)
    with caplog.at_level(logging.WARNING, logger="aiida_tasks.transports.cli"):
        CliRunner().invoke(main, ["--config", str(config_path), "serve"])


def test_serve_warns_when_the_approver_hash_is_the_placeholder(monkeypatch, caplog, config):
    config_path, _ = config
    _serve_with(monkeypatch, caplog, config_path)
    assert any("placeholder" in record.message for record in caplog.records)


def test_serve_does_not_warn_once_a_real_hash_is_set(monkeypatch, caplog, config, tty_out):
    config_path, _ = config
    CliRunner().invoke(main, ["approver-token", "--config", str(config_path)])
    _serve_with(monkeypatch, caplog, config_path)
    assert not any("placeholder" in record.message for record in caplog.records)


def test_serve_requires_both_tls_files(tmp_path):
    cert = tmp_path / "cert.pem"
    cert.write_text("x")
    result = CliRunner().invoke(main, ["serve", "--tls-certfile", str(cert)])
    assert result.exit_code == 2
    assert "both" in result.output


def test_init_config_creates_the_agent_token_file_and_no_approver_file(tmp_path):
    base = tmp_path / "cfg"
    result = CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    assert result.exit_code == 0, result.output
    assert stat.S_IMODE((base / "agent.token").stat().st_mode) == 0o600
    assert not (base / "approver.token").exists()
    config_text = (base / "config.yaml").read_text()
    assert f'agent_token_file: "{base}/agent.token"' in config_text
    assert (base / "policy.yaml").exists()
    payload = json.loads(result.output)
    assert payload["tokens"]["agent"]["created"] is True
    assert "approver" not in payload["tokens"]


def test_init_config_keeps_an_existing_agent_token(tmp_path):
    base = tmp_path / "cfg"
    CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    before = _agent_token(base)
    result = CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    assert result.exit_code == 0
    assert _agent_token(base) == before
    assert json.loads(result.output)["tokens"]["agent"]["created"] is False


def test_token_generate_does_not_print_secret_by_default(tmp_path):
    base = tmp_path / "cfg"
    CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    config_path = base / "config.yaml"
    (base / "agent.token").unlink()
    result = CliRunner().invoke(main, ["--config", str(config_path), "token", "generate"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["created"] is True
    assert "token" not in payload
    assert stat.S_IMODE((base / "agent.token").stat().st_mode) == 0o600
    shown = CliRunner().invoke(main, ["--config", str(config_path), "token", "generate", "--show"])
    assert json.loads(shown.output)["created"] is False
    assert json.loads(shown.output)["token"] == _agent_token(base)


def _token_and_hash(output: str) -> tuple[str, str]:
    lines = output.strip().splitlines()
    assert lines[-1].startswith("approver_token_sha256: ")
    return lines[-2], lines[-1].split(": ", 1)[1]


def test_approver_token_prints_the_token_and_its_hash_and_writes_nothing(
    tmp_path, monkeypatch, tty_out
):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, ["approver-token"])
    assert result.exit_code == 0, result.output
    token, digest = _token_and_hash(result.stdout)
    assert digest == hash_token(token)
    assert list(tmp_path.iterdir()) == []


def test_approver_token_writes_the_hash_into_the_config_in_place(config, tty_out):
    config_path, base = config
    before = config_path.read_text()
    result = CliRunner().invoke(
        main, ["approver-token", "--config", str(config_path)]
    )
    assert result.exit_code == 0, result.output
    token, digest = _token_and_hash(result.stdout)
    text = config_path.read_text()
    assert text.count("approver_token_sha256:") == before.count("approver_token_sha256:")
    assert token not in text
    settings = load_settings(config_path)
    assert settings.approver_token_sha256 == digest
    tokens = load_tokens(settings)
    assert authenticate(f"Bearer {token}", tokens) == "approver"
    assert authenticate(f"Bearer {_agent_token(base)}", tokens) == "agent"

    def without_hash(source: str) -> list[str]:
        return [x for x in source.splitlines() if not x.startswith("approver_token_sha256")]

    assert without_hash(text) == without_hash(before)


def test_approver_token_refuses_when_stdout_is_not_a_terminal(config):
    config_path, _ = config
    before = config_path.read_text()
    result = CliRunner().invoke(main, ["approver-token", "--config", str(config_path)])
    assert result.exit_code == 1
    assert "terminal" in result.output
    assert len(result.stdout.strip().splitlines()) <= 1
    assert config_path.read_text() == before


def test_stdout_is_tty_follows_sys_stdout(monkeypatch):
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: True)
    assert cli._stdout_is_tty() is True
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: False)
    assert cli._stdout_is_tty() is False


def test_approver_token_replaces_a_previous_credential(config, tty_out):
    config_path, _ = config
    first = CliRunner().invoke(main, ["approver-token", "--config", str(config_path)])
    second = CliRunner().invoke(main, ["approver-token", "--config", str(config_path)])
    old_token, _ = _token_and_hash(first.stdout)
    new_token, new_digest = _token_and_hash(second.stdout)
    assert old_token != new_token
    tokens = load_tokens(load_settings(config_path))
    assert authenticate(f"Bearer {old_token}", tokens) is None
    assert authenticate(f"Bearer {new_token}", tokens) == "approver"
    assert new_digest == load_settings(config_path).approver_token_sha256


def test_init_config_writes_container_paths_and_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("AIIDA_TASKS_PROFILE", "containerised")
    base = tmp_path / "config"
    result = CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    assert result.exit_code == 0, result.output
    text = (base / "config.yaml").read_text()
    assert 'profile: "containerised"' in text
    assert f'plan_db: "{base}/plans.sqlite"' in text
    assert f'policy_path: "{base}/policy.yaml"' in text
    assert "approver_token_file" not in text


def test_init_config_is_idempotent_and_never_rotates(tmp_path, monkeypatch):
    monkeypatch.setenv("AIIDA_TASKS_PROFILE", "first")
    base = tmp_path / "config"
    CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    text_before = (base / "config.yaml").read_text()
    token_before = _agent_token(base)
    monkeypatch.setenv("AIIDA_TASKS_PROFILE", "second")
    result = CliRunner().invoke(main, ["init-config", "--dir", str(base)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["written"] == []
    assert (base / "config.yaml").read_text() == text_before
    assert _agent_token(base) == token_before


def test_reload_sends_the_typed_approver_token(config, clients, tty):
    config_path, _ = config
    result = CliRunner().invoke(main, ["--config", str(config_path), "reload"])
    assert result.exit_code == 0, result.output
    assert clients[-1].token == TYPED
    assert json.loads(result.output)["method"] == "reload"


class FakeReloadApi:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.reloaded = threading.Event()

    def reload(self) -> ReloadResponse:
        self.reloaded.set()
        if self.error is not None:
            raise self.error
        return ReloadResponse(
            loaded=["a@1"], skipped={}, delisted={}, taskset_hash="h", policy_problems=[]
        )


class FakeReconciler:
    def __init__(self):
        self.events: list[str] = []

    def start(self):
        self.events.append("start")

    def stop(self):
        self.events.append("stop")


def _serve_and_hup(monkeypatch, config_path, api, reconciler=None):
    """Run `serve` with the service and uvicorn faked; send SIGHUP's handler once while serving.
    Returns (handler seen while serving, handler after serve returned)."""
    import uvicorn

    import aiida_tasks.service as service

    reconciler = reconciler or FakeReconciler()
    monkeypatch.setattr(service, "build_service", lambda settings: (api, object(), reconciler))
    seen = {}

    def run(app, **kwargs):
        seen["handler"] = signal.getsignal(signal.SIGHUP)
        seen["handler"](signal.SIGHUP, None)
        for thread in threading.enumerate():
            if thread.name == "aiida-tasks-reload":
                thread.join(timeout=10)

    monkeypatch.setattr(uvicorn, "run", run)
    before = signal.getsignal(signal.SIGHUP)
    try:
        result = CliRunner().invoke(main, ["--config", str(config_path), "serve"])
        after = signal.getsignal(signal.SIGHUP)
    finally:
        signal.signal(signal.SIGHUP, before)
    assert result.exit_code == 0, result.output
    return before, seen["handler"], after


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform")
def test_serve_reloads_on_sighup_and_restores_the_previous_handler(
    monkeypatch, caplog, config
):
    config_path, _ = config
    api = FakeReloadApi()
    reconciler = FakeReconciler()
    with caplog.at_level(logging.INFO, logger="aiida_tasks.transports.cli"):
        before, during, after = _serve_and_hup(monkeypatch, config_path, api, reconciler)
    assert api.reloaded.is_set()
    assert during is not before
    assert after is before
    assert reconciler.events == ["start", "stop"]
    assert any("reloaded on SIGHUP" in record.message for record in caplog.records)


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform")
def test_a_failed_reload_on_sighup_is_logged_and_does_not_stop_the_server(
    monkeypatch, caplog, config
):
    config_path, _ = config
    api = FakeReloadApi(error=RuntimeError("policy is broken"))
    with caplog.at_level(logging.ERROR, logger="aiida_tasks.transports.cli"):
        _serve_and_hup(monkeypatch, config_path, api)
    assert api.reloaded.is_set()
    failures = [r for r in caplog.records if "reload on SIGHUP failed" in r.message]
    assert failures and failures[0].exc_info is not None


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform")
def test_the_sighup_handler_is_skipped_off_the_main_thread():
    found = []
    thread = threading.Thread(target=lambda: found.append(cli._install_reload_handler(object())))
    thread.start()
    thread.join()
    assert found == [None]


@pytest.fixture
def profile_with_codes(aiida_profile_clean, aiida_localhost):
    from aiida.manage.configuration import get_profile

    orm.InstalledCode(
        label="janus",
        computer=aiida_localhost,
        filepath_executable="/bin/true",
        default_calc_job_plugin="mlip.md",
    ).store()
    return get_profile().name


def _init_from_profile(base, *args):
    return CliRunner().invoke(main, ["init-config", "--dir", str(base), *args])


@pytest.mark.parametrize("bare", [False, True], ids=["named", "default-profile"])
def test_init_config_from_profile_writes_loadable_files_and_a_summary(
    profile_with_codes, tmp_path, bare
):
    base = tmp_path / "cfg"
    args = ["--from-profile"] if bare else ["--from-profile", profile_with_codes]
    result = _init_from_profile(base, *args)
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["config"] == str(base / "config.yaml")
    assert payload["written"] == [str(base / "config.yaml"), str(base / "policy.yaml")]
    assert payload["tokens"]["agent"]["created"] is True
    discovery = payload["discovery"]
    assert discovery["profile"] == profile_with_codes
    assert discovery["targets"] == {
        "local": {"computer": "localhost", "codes": {"janus": "janus@localhost"}}
    }
    assert "mlip.md.v1@1" in discovery["enabled_tasks"]
    assert "dft.scf.v1@1" in discovery["excluded_tasks"]
    assert discovery["unmapped_roles"]["pw"] == ["quantumespresso.pw"]
    assert discovery["skipped_tasks"] == {}

    settings = load_settings(base / "config.yaml")
    assert settings.profile == profile_with_codes
    assert settings.targets["local"].codes == {"janus": "janus@localhost"}
    policy = Policy.load(settings.policy_path)
    assert "mlip.md.v1@1" in policy.tasks
    assert "dft.scf.v1@1" not in policy.tasks
    assert stat.S_IMODE((base / "agent.token").stat().st_mode) == 0o600


def test_init_config_from_profile_is_idempotent_and_force_rewrites(profile_with_codes, tmp_path):
    base = tmp_path / "cfg"
    _init_from_profile(base, "--from-profile")
    config_before = (base / "config.yaml").read_text()
    token_before = _agent_token(base)
    (base / "policy.yaml").write_text("tasks: {}\n")

    again = json.loads(_init_from_profile(base, "--from-profile").output)
    assert again["written"] == []
    assert again["tokens"]["agent"]["created"] is False
    assert (base / "policy.yaml").read_text() == "tasks: {}\n"

    forced = json.loads(_init_from_profile(base, "--from-profile", "--force").output)
    assert forced["written"] == [str(base / "config.yaml"), str(base / "policy.yaml")]
    assert (base / "config.yaml").read_text() == config_before
    assert "mlip.md.v1@1" in Policy.load(base / "policy.yaml").tasks
    assert _agent_token(base) == token_before


def test_init_config_from_an_unknown_profile_is_a_clean_error(aiida_profile_clean, tmp_path):
    base = tmp_path / "cfg"
    result = _init_from_profile(base, "--from-profile", "no-such-profile")
    assert result.exit_code == 1
    assert "no-such-profile" in result.output
    assert not base.exists()


def test_init_config_from_profile_skips_discovery_when_nothing_will_be_written(
    profile_with_codes, tmp_path, monkeypatch
):
    from aiida_tasks import discover

    base = tmp_path / "cfg"
    assert _init_from_profile(base, "--from-profile").exit_code == 0

    def fail(*args, **kwargs):
        raise AssertionError("discover_profile should not be called when files already exist")

    monkeypatch.setattr(discover, "discover_profile", fail)
    result = _init_from_profile(base, "--from-profile")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["written"] == []
    assert "discovery" not in payload


def test_init_config_from_profile_maps_targets_and_reads_tasks_dir(
    aiida_profile_clean, aiida_computer, tmp_path
):
    from aiida_tasks.registry import PACKAGED_MANIFESTS_DIR

    cluster = aiida_computer(label="cluster1")
    orm.InstalledCode(
        label="janus",
        computer=cluster,
        filepath_executable="/bin/true",
        default_calc_job_plugin="mlip.md",
    ).store()
    orm.InstalledCode(
        label="pwx",
        computer=cluster,
        filepath_executable="/bin/true",
        default_calc_job_plugin="quantumespresso.pw",
    ).store()
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    data = yaml.safe_load((PACKAGED_MANIFESTS_DIR / "dft_scf.yaml").read_text(encoding="utf-8"))
    data["id"] = "site.scf.v1"
    data["targets"] = ["scarf"]
    (tasks_dir / "site.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")

    base = tmp_path / "cfg"
    result = _init_from_profile(
        base, "--from-profile", "--target", "scarf=cluster1", "--tasks-dir", str(tasks_dir)
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["discovery"]["targets"]["scarf"]["computer"] == "cluster1"
    assert {"mlip.md.v1@1", "site.scf.v1@1"} <= set(payload["discovery"]["enabled_tasks"])
    settings = load_settings(base / "config.yaml")
    assert settings.tasks_dir == tasks_dir


def test_init_config_rejects_target_or_tasks_dir_without_from_profile(tmp_path):
    base = tmp_path / "cfg"
    for flag in (("--target", "local=mybox"), ("--tasks-dir", str(tmp_path))):
        result = _init_from_profile(base, *flag)
        assert result.exit_code == 2
        assert "--from-profile" in result.output


def test_init_config_without_from_profile_still_writes_the_presets(tmp_path):
    base = tmp_path / "cfg"
    result = _init_from_profile(base)
    assert result.exit_code == 0, result.output
    assert "discovery" not in json.loads(result.output)
    assert "mlip.md.v1@1" in Policy.load(base / "policy.yaml").tasks
    assert set(load_settings(base / "config.yaml").targets) == {"local", "scarf"}


@dataclass
class FakeTask:
    id: str
    version: int
    targets: tuple[str, ...]
    code_roles: tuple[str, ...] = ()
    optional_code_roles: tuple[str, ...] = ()
    issues: list[Issue] = field(default_factory=list)

    def preflight(self, target):
        return self.issues


def _settings_with(*targets: TargetConfig):
    return SimpleNamespace(targets={target.name: target for target in targets})


def _collect(task, settings):
    checks: list[tuple[str, bool, str]] = []
    registry = SimpleNamespace(list=lambda: [task])

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))

    cli._target_checks(settings, registry, add)
    return checks


def test_doctor_reports_a_missing_role_code_by_target_and_role():
    local = TargetConfig(name="local", computer="localhost", codes={})
    task = FakeTask("mlip.md.v1", 1, ("local",), code_roles=("janus",))
    [(name, ok, detail)] = _collect(task, _settings_with(local))
    assert name == "task mlip.md.v1@1 on local"
    assert ok is False
    assert "'local'" in detail and "'janus'" in detail


def test_doctor_reports_preflight_errors_and_passes_warnings():
    local = TargetConfig(name="local", computer="localhost", codes={"janus": "janus@localhost"})
    failing = FakeTask(
        "mlip.md.v1", 1, ("local",), code_roles=("janus",), issues=[Issue(code="x", message="no")]
    )
    [(_, ok, detail)] = _collect(failing, _settings_with(local))
    assert (ok, detail) == (False, "no")
    warning = FakeTask(
        "mlip.md.v1",
        1,
        ("local",),
        code_roles=("janus",),
        issues=[Issue(code="x", message="heads up", severity="warning")],
    )
    [(_, ok, detail)] = _collect(warning, _settings_with(local))
    assert (ok, detail) == (True, "ready")


def test_doctor_checks_only_the_targets_a_task_may_run_on():
    local = TargetConfig(name="local", computer="localhost", codes={"feff": "feff@localhost"})
    scarf = TargetConfig(name="scarf", computer="scarf", codes={})
    task = FakeTask("exafs.ensemble.v1", 1, ("local",), code_roles=("feff",))
    checks = _collect(task, _settings_with(local, scarf))
    assert [name for name, _, _ in checks] == ["task exafs.ensemble.v1@1 on local"]


def test_doctor_lists_delisted_tasks_and_fails(config, monkeypatch):
    config_path, _ = config

    class FakeRegistry:
        delisted = {"broken.v1": "ImportError: boom"}
        skipped: dict[str, str] = {}

        def __init__(self, **kwargs):
            pass

        def list(self):
            return []

    monkeypatch.setattr(cli, "Registry", FakeRegistry)
    result = CliRunner().invoke(main, ["--config", str(config_path), "doctor"])
    assert result.exit_code == 1
    checks = json.loads(result.output)
    delisted = next(item for item in checks if item["check"] == "task broken.v1")
    assert delisted["ok"] is False
    assert "boom" in delisted["detail"]


def test_doctor_reports_skipped_tasks_as_ok_and_still_exits_0(config, monkeypatch):
    config_path, _ = config

    class FakeRegistry:
        delisted: dict[str, str] = {}
        skipped = {"gated.v1": "GatedTask is unavailable (optional plugin not installed)"}

        def __init__(self, **kwargs):
            pass

        def list(self):
            return []

    monkeypatch.setattr(cli, "Registry", FakeRegistry)
    monkeypatch.setattr(cli, "_doctor_policy", lambda settings, registry, add: None)
    monkeypatch.setattr(cli, "_aiida_checks", lambda settings, registry, policy, add: None)
    monkeypatch.setattr("aiida.load_profile", lambda profile: None)
    result = CliRunner().invoke(main, ["--config", str(config_path), "doctor"])
    assert result.exit_code == 0, result.output
    checks = json.loads(result.output)
    skipped = next(item for item in checks if item["check"] == "task gated.v1")
    assert skipped["ok"] is True
    assert skipped["detail"].startswith("skipped: GatedTask is unavailable")
    summary = next(item for item in checks if item["check"] == "tasks")
    assert summary["detail"] == "0 loaded, 1 skipped"


def test_doctor_names_the_config_file_it_read(config, monkeypatch):
    config_path, _ = config
    monkeypatch.setenv("AIIDA_TASKS_CONFIG", str(config_path))
    result = CliRunner().invoke(main, ["doctor"])
    checks = json.loads(result.output)
    assert next(item for item in checks if item["check"] == "config")["detail"] == str(config_path)


def test_skill_prints_the_runtime_skill_without_config():
    result = CliRunner().invoke(main, ["skill"])
    assert result.exit_code == 0
    assert result.output.startswith("---\nname: aiida-tasks\n")


def test_skill_installs_a_skill_directory(tmp_path):
    result = CliRunner().invoke(main, ["skill", "--install", str(tmp_path)])
    assert result.exit_code == 0
    installed = tmp_path / "aiida-tasks" / "SKILL.md"
    assert result.output.strip() == str(installed)
    assert installed.read_text() == CliRunner().invoke(main, ["skill"]).output


def test_the_skill_ships_with_the_package_and_names_every_agent_command():
    import tomllib
    from pathlib import Path

    pyproject = tomllib.loads((Path(cli.__file__).parents[3] / "pyproject.toml").read_text())
    assert "skills/*/SKILL.md" in pyproject["tool"]["setuptools"]["package-data"]["aiida_tasks"]
    text = cli.SKILL_FILE.read_text()
    for op in OPERATIONS:
        if op.scope == "agent" and op.mcp_name is not None:
            assert f"`{op.mcp_name}`" in text
            assert op.cli_name is None or op.cli_name in text
