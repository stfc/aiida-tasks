"""Shell entrypoints and the janus engine wrapper, run against fake verdi and docker binaries."""

from __future__ import annotations

import os
import shutil
import signal
import stat
import subprocess
import time
from pathlib import Path

from aiida_tasks.auth import hash_token
from aiida_tasks.config import PLACEHOLDER_SHA256, load_settings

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


def _run_janus_wrapper(tmp_path, calc: Path, **extra: str) -> list[str]:
    _fake_bin(tmp_path, "docker", 'printf "%s\\n" "$@"')
    result = subprocess.run(
        ["sh", str(DEPLOY / "janus-docker.sh"), "janus-mace:0.9.9", "janus", "--version"],
        env=_env(tmp_path, **extra),
        cwd=calc,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def test_janus_wrapper_expands_uid_gid_and_the_job_folder(tmp_path, monkeypatch):
    calc = tmp_path / "calc"
    calc.mkdir()
    monkeypatch.delenv("JANUS_CPUS", raising=False)
    monkeypatch.delenv("JANUS_THREADS", raising=False)
    args = _run_janus_wrapper(tmp_path, calc)
    assert args == [
        "run",
        "--rm",
        "--name",
        "aiida-janus-calc",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--cpus",
        "8",
        "-e",
        "OMP_NUM_THREADS=8",
        "-e",
        "MKL_NUM_THREADS=8",
        "-v",
        f"{os.path.realpath(calc)}:/workdir:rw",
        "-w",
        "/workdir",
        "janus-mace:0.9.9",
        "janus",
        "--version",
    ]


def test_janus_wrapper_caps_cores_and_threads_from_janus_cpus(tmp_path):
    calc = tmp_path / "calc"
    calc.mkdir()
    args = _run_janus_wrapper(tmp_path, calc, JANUS_CPUS="4")
    assert args[args.index("--cpus") + 1] == "4"
    assert "OMP_NUM_THREADS=4" in args
    assert "MKL_NUM_THREADS=4" in args


def _run_qe_wrapper(tmp_path, **extra: str) -> list[str]:
    calc = tmp_path / "calc"
    calc.mkdir(exist_ok=True)
    _fake_bin(tmp_path, "docker", 'printf "%s\\n" "$@"')
    result = subprocess.run(
        ["sh", str(DEPLOY / "qe-docker.sh"), "qe:7.3.1", "pw.x", "-in", "aiida.in"],
        env=_env(tmp_path, **extra),
        cwd=calc,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def test_qe_wrapper_mounts_the_job_folder_and_passes_threads_through(tmp_path):
    args = _run_qe_wrapper(tmp_path, OMP_NUM_THREADS="4")
    assert "--ipc=host" in args
    assert "--cpus" not in args
    assert "OMP_NUM_THREADS=4" in args
    assert f"{os.path.realpath(tmp_path / 'calc')}:/workdir:rw" in args


def test_qe_wrapper_starts_the_ranks_with_the_containers_own_mpirun(tmp_path):
    args = _run_qe_wrapper(tmp_path, QE_MPI_PROCS="4")
    assert args[-7:] == ["qe:7.3.1", "mpirun", "-np", "4", "pw.x", "-in", "aiida.in"]


def test_qe_wrapper_runs_one_rank_when_no_count_is_given(tmp_path, monkeypatch):
    monkeypatch.delenv("QE_MPI_PROCS", raising=False)
    args = _run_qe_wrapper(tmp_path)
    assert args[-7:-3] == ["qe:7.3.1", "mpirun", "-np", "1"]


def _run_mpirun_shim(tmp_path, *argv: str) -> subprocess.CompletedProcess:
    _fake_bin(tmp_path, "engine", 'printf "np=%s\\n" "$QE_MPI_PROCS"; printf "%s\\n" "$@"')
    return subprocess.run(
        ["sh", str(DEPLOY / "mpirun-docker.sh"), *argv],
        env=_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_mpirun_shim_hands_the_rank_count_to_the_command_and_runs_it_once(tmp_path):
    result = _run_mpirun_shim(tmp_path, "-np", "3", "engine", "qe:7.3.1", "pw.x", "-in", "aiida.in")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["np=3", "qe:7.3.1", "pw.x", "-in", "aiida.in"]


def test_mpirun_shim_rejects_anything_but_np_and_a_positive_integer(tmp_path):
    for argv in (
        ("engine",),
        ("-np", "engine"),
        ("-np", "0", "engine"),
        ("-np", "-2", "engine"),
        ("-np", "2"),
        ("--oversubscribe", "-np", "2", "engine"),
    ):
        result = _run_mpirun_shim(tmp_path, *argv)
        assert result.returncode == 2, argv
        assert result.stdout == ""
        assert "mpirun:" in result.stderr


def _start_janus_wrapper(tmp_path, calc: Path, run_body: str) -> subprocess.Popen:
    _fake_bin(
        tmp_path,
        "docker",
        f'echo "$@" >> "{tmp_path}/calls"\n'
        'case "$1" in\n'
        f'  kill) touch "{tmp_path}/killed" ;;\n'
        f"  run) {run_body} ;;\n"
        "esac",
    )
    return subprocess.Popen(
        ["sh", str(DEPLOY / "janus-docker.sh"), "janus-mace:0.9.9", "janus", "md"],
        env=_env(tmp_path),
        cwd=calc,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_janus_wrapper_forwards_the_container_exit_code(tmp_path):
    calc = tmp_path / "calc"
    calc.mkdir()
    proc = _start_janus_wrapper(tmp_path, calc, "exit 7")
    assert proc.wait(timeout=60) == 7
    assert "kill" not in (tmp_path / "calls").read_text()


def test_janus_wrapper_kills_the_named_container_when_terminated(tmp_path):
    calc = tmp_path / "calc"
    calc.mkdir()
    run_body = f'touch "{tmp_path}/started"; while [ ! -e "{tmp_path}/killed" ]; do sleep 0.1; done'
    proc = _start_janus_wrapper(tmp_path, calc, run_body)
    for _ in range(300):
        if (tmp_path / "started").exists():
            break
        time.sleep(0.1)
    assert (tmp_path / "started").exists()
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=60) == 143
    calls = (tmp_path / "calls").read_text().splitlines()
    run_call = next(c for c in calls if c.startswith("run "))
    assert "--name aiida-janus-calc" in run_call
    assert "kill aiida-janus-calc" in calls


def test_janus_threads_can_differ_from_the_core_cap(tmp_path):
    calc = tmp_path / "calc"
    calc.mkdir()
    args = _run_janus_wrapper(tmp_path, calc, JANUS_CPUS="6", JANUS_THREADS="2")
    assert args[args.index("--cpus") + 1] == "6"
    assert "OMP_NUM_THREADS=2" in args
    assert "MKL_NUM_THREADS=2" in args


def _run_init(tmp_path: Path) -> subprocess.CompletedProcess:
    """entrypoint-init.sh against fake verdi, aiida-pseudo and `compute apply`; the real
    `aiida-tasks init-config` runs."""
    real = shutil.which("aiida-tasks")
    assert real is not None
    _fake_bin(tmp_path, "verdi", "exit 0")
    _fake_bin(tmp_path, "aiida-pseudo", 'echo "SSSP/1.3/PBEsol/efficiency"')
    _fake_bin(tmp_path, "aiida-tasks", f'[ "$1" = compute ] && exit 0\nexec {real} "$@"')
    return subprocess.run(
        ["sh", str(DEPLOY / "entrypoint-init.sh")],
        env=_env(
            tmp_path,
            AIIDA_TASKS_CONFIG_DIR=str(tmp_path / "config"),
            AIIDA_TASKS_WORK_DIR=str(tmp_path / "work"),
            RABBITMQ_USER="u",
            RABBITMQ_PASSWORD="p",
            POSTGRES_PASSWORD="p",
        ),
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_init_leaves_the_placeholder_hash_and_prints_no_token(tmp_path):
    config_dir = tmp_path / "config"
    result = _run_init(tmp_path)
    assert result.returncode == 0, result.stderr
    assert stat.S_IMODE((config_dir / "agent.token").stat().st_mode) == 0o600
    assert not (config_dir / "approver.token").exists()

    assert load_settings(config_dir / "config.yaml").approver_token_sha256 == PLACEHOLDER_SHA256
    assert "approver-token" in result.stdout
    output = result.stdout + result.stderr
    agent = (config_dir / "agent.token").read_text().strip()
    assert agent not in output


def test_init_keeps_a_real_hash_set_by_the_operator(tmp_path):
    config_dir = tmp_path / "config"
    _run_init(tmp_path)
    digest = hash_token("operator-chosen-token")
    config = config_dir / "config.yaml"
    config.write_text(config.read_text().replace(PLACEHOLDER_SHA256, digest))

    again = _run_init(tmp_path)

    assert again.returncode == 0, again.stderr
    assert load_settings(config).approver_token_sha256 == digest
    assert "approver-token" not in again.stdout
