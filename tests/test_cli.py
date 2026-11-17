"""The `aiida-tasks` CLI: JSON output, token routing, bind rules, config, token files and doctor."""

from __future__ import annotations

import json
import logging
import stat
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import Issue, TaskError
from aiida_tasks.ops import OPERATIONS
from aiida_tasks.transports import cli
from aiida_tasks.transports.cli import main

PLAN_ID = "plan_0123456789ab"
UUID = "11111111-2222-3333-4444-555555555555"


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


def _tokens(base):
    return (base / "agent.token").read_text().strip(), (base / "approver.token").read_text().strip()


def _argv(tmp_path) -> dict[str, list[str]]:
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"steps": [{"task_id": "mlip.md.v1", "version": 1, "inputs": {}}]}))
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
        "advance": ["advance", PLAN_ID],
        "events": ["events"],
    }


def test_every_operation_with_a_command_is_invoked_with_its_scope_and_method(
    config, clients, tmp_path
):
    config_path, base = config
    agent, approver = _tokens(base)
    argv = _argv(tmp_path)
    with_command = [op for op in OPERATIONS if op.cli_name is not None]
    assert set(argv) == {op.cli_name for op in with_command}
    for op in with_command:
        result = CliRunner().invoke(main, ["--config", str(config_path), *argv[op.cli_name]])
        assert result.exit_code == 0, (op.name, result.output)
        expected_token = approver if op.scope == "approver" else agent
        assert clients[-1].token == expected_token, op.name
        assert json.loads(result.output)["method"] == op.name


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


def test_approve_uses_approver_token(config, clients):
    config_path, base = config
    _, approver = _tokens(base)
    result = CliRunner().invoke(main, ["--config", str(config_path), "approve", PLAN_ID])
    assert result.exit_code == 0, result.output
    assert clients[-1].token == approver


def test_continue_passes_override_flags(config, clients):
    config_path, _ = config
    result = CliRunner().invoke(
        main,
        ["--config", str(config_path), "continue", PLAN_ID, "--override", "completed"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["kwargs"] == {"override_flags": ["completed"]}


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
    plan.write_text(json.dumps({"steps": [{"task_id": "mlip.md.v1", "version": 1, "inputs": {}}]}))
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


def test_task_error_is_json_on_stderr_with_exit_1(config, monkeypatch):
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

        def list(self):
            return []

    monkeypatch.setattr(cli, "Registry", FakeRegistry)
    result = CliRunner().invoke(main, ["--config", str(config_path), "doctor"])
    assert result.exit_code == 1
    checks = json.loads(result.output)
    delisted = next(item for item in checks if item["check"] == "task broken.v1")
    assert delisted["ok"] is False
    assert "boom" in delisted["detail"]
