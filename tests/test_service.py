"""Service wiring: janus version check, MCP lifespan through the parent app, allowed hosts."""

from __future__ import annotations

import subprocess

import pytest
from fakes import FakeCore, make_tokens
from fastapi.testclient import TestClient

from aiida_tasks.compute import apply_presets
from aiida_tasks.config import Settings
from aiida_tasks.service import (
    MD_TASK_ID,
    allowed_hosts_from_env,
    apply_janus_gate,
    assemble_app,
    build_service,
    check_janus_version,
)

LOOPBACK = "http://127.0.0.1:8765"

PRESETS = {
    "computers": {
        "localhost": {
            "enabled": True,
            "hostname": "localhost",
            "transport": "core.local",
            "scheduler": "core.direct",
        }
    },
    "codes": {
        "janus@localhost": {
            "kind": "containerized",
            "computer": "localhost",
            "image_name": "janus-mace:0.9.9",
            "engine_command": "/usr/local/bin/janus-docker {image_name}",
            "filepath_executable": "janus",
        }
    },
}


def _settings(tmp_path) -> Settings:
    return Settings(
        profile="test",
        plan_db=tmp_path / "plans.sqlite",
        policy_path=tmp_path / "policy.yaml",
        agent_token_file=tmp_path / "agent.token",
        approver_token_file=tmp_path / "approver.token",
        codes={"janus": "janus@localhost"},
    )


class FakeRunner:
    def __init__(self, stdout: str = "", stderr: str = "", returncode: int = 0, error=None):
        self.stdout, self.stderr, self.returncode, self.error = stdout, stderr, returncode, error
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        if self.error is not None:
            raise self.error
        return subprocess.CompletedProcess(cmd, self.returncode, self.stdout, self.stderr)


@pytest.fixture
def janus_code(aiida_profile_clean, tmp_path):
    apply_presets(PRESETS, work_dir_base=tmp_path / "work")


def test_janus_version_inside_range_passes(aiida_profile_clean, janus_code, tmp_path):
    runner = FakeRunner(stdout="janus-core 0.9.9\n")
    ok, message = check_janus_version(_settings(tmp_path), runner=runner)
    assert ok, message
    assert runner.calls == [["docker", "run", "--rm", "janus-mace:0.9.9", "janus", "--version"]]


def test_janus_check_ignores_the_engine_command(aiida_profile_clean, tmp_path):
    runner = FakeRunner(stdout="janus-core 0.9.9\n")
    apply_presets(
        {
            "computers": PRESETS["computers"],
            "codes": {
                "janus@localhost": {
                    **PRESETS["codes"]["janus@localhost"],
                    "engine_command": "podman run --rm {image_name}",
                }
            },
        },
        work_dir_base=tmp_path / "other",
    )
    ok, message = check_janus_version(_settings(tmp_path), runner=runner)
    assert ok, message
    assert runner.calls == [["docker", "run", "--rm", "janus-mace:0.9.9", "janus", "--version"]]


@pytest.mark.parametrize("found", ["0.10.0", "0.9.7", "1.0.0"])
def test_janus_version_outside_range_fails(aiida_profile_clean, janus_code, tmp_path, found):
    ok, message = check_janus_version(
        _settings(tmp_path), runner=FakeRunner(stdout=f"janus-core {found}\n")
    )
    assert not ok
    assert found in message
    assert "rebuild" in message


def test_janus_check_reports_failed_run(aiida_profile_clean, janus_code, tmp_path):
    ok, message = check_janus_version(
        _settings(tmp_path), runner=FakeRunner(stderr="no such image", returncode=125)
    )
    assert not ok
    assert "exited 125" in message


def test_janus_check_reports_missing_engine(aiida_profile_clean, janus_code, tmp_path):
    ok, message = check_janus_version(
        _settings(tmp_path), runner=FakeRunner(error=FileNotFoundError("docker"))
    )
    assert not ok
    assert "could not run" in message


def test_janus_check_without_code_fails(aiida_profile_clean, tmp_path):
    settings = _settings(tmp_path).model_copy(update={"codes": {}})
    ok, message = check_janus_version(settings, runner=FakeRunner(stdout="0.9.9"))
    assert not ok
    assert "no janus code" in message


def test_allowed_hosts_from_env_parses_comma_list():
    assert allowed_hosts_from_env({}) is None
    assert allowed_hosts_from_env({"AIIDA_TASKS_ALLOWED_HOSTS": " "}) is None
    assert allowed_hosts_from_env({"AIIDA_TASKS_ALLOWED_HOSTS": "a.example:8765, b.example:*"}) == [
        "a.example:8765",
        "b.example:*",
    ]


def _initialize(client: TestClient, token: str):
    return client.post(
        "/mcp",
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
    )


def test_mcp_initialize_works_through_parent_app(tmp_path):
    tokens = make_tokens(tmp_path)
    app = assemble_app(FakeCore(), tokens)
    with TestClient(app, base_url=LOOPBACK) as client:
        response = _initialize(client, tokens.agent)
    assert response.status_code == 200, response.text
    assert "serverInfo" in response.text
    assert "aiida-tasks" in response.text


def test_mcp_rejects_missing_token(tmp_path):
    tokens = make_tokens(tmp_path)
    with TestClient(assemble_app(FakeCore(), tokens), base_url=LOOPBACK) as client:
        response = _initialize(client, "wrong-token")
    assert response.status_code == 401


def test_mcp_honours_allowed_hosts(tmp_path):
    tokens = make_tokens(tmp_path)
    app = assemble_app(FakeCore(), tokens, ["testserver"])
    with TestClient(app) as client:
        response = _initialize(client, tokens.agent)
    assert response.status_code == 200, response.text


class BlockRecorder:
    def __init__(self) -> None:
        self.blocked: list[tuple[str, str]] = []

    def block_task(self, task_id: str, reason: str) -> None:
        self.blocked.append((task_id, reason))


class InlineWorker:
    """Runs callables on the calling thread, as the real worker does for these tests."""

    def load_profile(self, profile):
        return None

    def run(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)


class BrokenWorker:
    def run(self, fn, *args, **kwargs):
        raise RuntimeError("worker unavailable")


def test_gate_passes_without_blocking(aiida_profile_clean, janus_code, tmp_path):
    core = BlockRecorder()
    ok = apply_janus_gate(core, InlineWorker(), _settings(tmp_path), FakeRunner("janus-core 0.9.9"))
    assert ok
    assert core.blocked == []


def test_gate_blocks_md_when_docker_is_missing(aiida_profile_clean, janus_code, tmp_path):
    core = BlockRecorder()
    runner = FakeRunner(error=FileNotFoundError("docker"))
    ok = apply_janus_gate(core, InlineWorker(), _settings(tmp_path), runner)
    assert not ok
    ((task_id, reason),) = core.blocked
    assert task_id == MD_TASK_ID == "md.mlip.v1"
    assert "could not run" in reason


def test_gate_blocks_md_on_unexpected_error_without_raising(tmp_path):
    core = BlockRecorder()
    ok = apply_janus_gate(core, BrokenWorker(), _settings(tmp_path))
    assert not ok
    assert core.blocked[0][0] == MD_TASK_ID
    assert "worker unavailable" in core.blocked[0][1]


def _service_settings(tmp_path) -> Settings:
    make_tokens(tmp_path)
    (tmp_path / "policy.yaml").write_text("tasks: {}\n")
    return _settings(tmp_path)


def test_build_service_lists_md_when_janus_check_is_skipped(
    aiida_profile_clean, tmp_path, monkeypatch
):
    import aiida_tasks.worker as worker_module

    monkeypatch.setattr(worker_module, "AiiDAWorker", InlineWorker)
    apply_presets(PRESETS, work_dir_base=tmp_path / "work")
    core, _app, _reconciler = build_service(_service_settings(tmp_path), skip_janus_check=True)
    assert MD_TASK_ID in [task.id for task in core.search_tasks()]


def test_build_service_blocks_md_without_docker_and_still_starts(
    aiida_profile_clean, tmp_path, monkeypatch
):
    import aiida_tasks.worker as worker_module

    monkeypatch.setattr(worker_module, "AiiDAWorker", InlineWorker)
    apply_presets(PRESETS, work_dir_base=tmp_path / "work")
    monkeypatch.setenv("PATH", str(tmp_path))
    core, app, _reconciler = build_service(_service_settings(tmp_path))
    assert app is not None
    assert MD_TASK_ID not in [task.id for task in core.search_tasks()]
