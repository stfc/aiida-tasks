"""Daemon liveness: the heartbeat file from the daemon container, or the local daemon client."""

from __future__ import annotations

import os
import time

from aiida_tasks import execution
from aiida_tasks.config import DAEMON_HEARTBEAT_ENV, Settings, load_settings
from aiida_tasks.execution import DAEMON_HEARTBEAT_MAX_AGE_S, daemon_probe_for, heartbeat_fresh


def _settings(tmp_path, heartbeat=None) -> Settings:
    return Settings(
        profile="test",
        workspace="w",
        plan_db=tmp_path / "plans.sqlite",
        policy_path=tmp_path / "policy.yaml",
        agent_token_file=tmp_path / "agent.token",
        approver_token_sha256="a" * 64,
        daemon_heartbeat_file=heartbeat,
    )


def _touch_age(path, age_s: float) -> None:
    path.write_text("")
    stamp = time.time() - age_s
    os.utime(path, (stamp, stamp))


def test_fresh_heartbeat_means_running(tmp_path):
    heartbeat = tmp_path / "daemon.heartbeat"
    _touch_age(heartbeat, 30)
    assert heartbeat_fresh(heartbeat)


def test_stale_heartbeat_means_not_running(tmp_path):
    heartbeat = tmp_path / "daemon.heartbeat"
    _touch_age(heartbeat, DAEMON_HEARTBEAT_MAX_AGE_S + 60)
    assert not heartbeat_fresh(heartbeat)


def test_missing_heartbeat_means_not_running(tmp_path):
    assert not heartbeat_fresh(tmp_path / "absent.heartbeat")


def test_probe_follows_the_heartbeat_file(tmp_path):
    heartbeat = tmp_path / "daemon.heartbeat"
    probe = daemon_probe_for(_settings(tmp_path, heartbeat))
    assert probe() is False
    _touch_age(heartbeat, 0)
    assert probe() is True
    _touch_age(heartbeat, DAEMON_HEARTBEAT_MAX_AGE_S + 1)
    assert probe() is False


def test_probe_without_heartbeat_asks_the_local_daemon_client(tmp_path, monkeypatch):
    monkeypatch.setattr(execution, "_local_daemon_probe", lambda: True)
    assert daemon_probe_for(_settings(tmp_path))() is True


def test_heartbeat_env_overrides_the_config_file(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(
        "profile: p\n"
        "workspace: w\n"
        "plan_db: a.sqlite\n"
        "policy_path: p.yaml\n"
        "agent_token_file: a.token\n"
        f"approver_token_sha256: {'a' * 64}\n"
        "daemon_heartbeat_file: /from/file\n"
    )
    assert load_settings(config).daemon_heartbeat_file.as_posix() == "/from/file"
    monkeypatch.setenv(DAEMON_HEARTBEAT_ENV, "/config/daemon.heartbeat")
    assert load_settings(config).daemon_heartbeat_file.as_posix() == "/config/daemon.heartbeat"


def test_heartbeat_is_unset_by_default(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        f"profile: p\nworkspace: w\nplan_db: a\npolicy_path: p\nagent_token_file: a\n"
        f"approver_token_sha256: {'a' * 64}\n"
    )
    assert load_settings(config).daemon_heartbeat_file is None
