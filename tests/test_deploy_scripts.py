"""Shell entrypoints and the janus engine wrapper, run against fake verdi and docker binaries."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

DEPLOY = Path(__file__).parent.parent / "deploy"


def _fake_bin(tmp_path: Path, name: str, body: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / name
    script.write_text(f"#!/bin/sh\n{body}\n")
    script.chmod(0o755)


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    env.pop("AIIDA_TASKS_DAEMON_HEARTBEAT", None)
    env.update(extra)
    return env


def test_daemon_exits_with_worker_status_and_touches_heartbeat(tmp_path):
    _fake_bin(tmp_path, "docker", "exit 0")
    _fake_bin(tmp_path, "verdi", "sleep 1\nexit 3")
    heartbeat = tmp_path / "daemon.heartbeat"
    result = subprocess.run(
        ["sh", str(DEPLOY / "entrypoint-daemon.sh")],
        env=_env(tmp_path, AIIDA_TASKS_DAEMON_HEARTBEAT=str(heartbeat)),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 3, result.stderr
    assert heartbeat.exists()


def test_daemon_without_heartbeat_path_writes_nothing(tmp_path):
    _fake_bin(tmp_path, "docker", "exit 0")
    _fake_bin(tmp_path, "verdi", "exit 0")
    result = subprocess.run(
        ["sh", str(DEPLOY / "entrypoint-daemon.sh")],
        env=_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.glob("*.heartbeat")) == []


def test_janus_wrapper_expands_uid_gid_and_the_job_folder(tmp_path):
    _fake_bin(tmp_path, "docker", 'printf "%s\\n" "$@"')
    calc = tmp_path / "calc"
    calc.mkdir()
    result = subprocess.run(
        ["sh", str(DEPLOY / "janus-docker.sh"), "janus-mace:0.9.9", "janus", "--version"],
        env=_env(tmp_path),
        cwd=calc,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "run",
        "--rm",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{os.path.realpath(calc)}:/workdir:rw",
        "-w",
        "/workdir",
        "janus-mace:0.9.9",
        "janus",
        "--version",
    ]
