"""Service settings, loaded from the YAML config file."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import field_validator

from aiida_tasks.models import Model

CONFIG_ENV = "AIIDA_TASKS_CONFIG"
BASE_URL_ENV = "AIIDA_TASKS_BASE_URL"
WORK_DIR_ENV = "AIIDA_TASKS_WORK_DIR"
DEFAULT_CONFIG_PATH = Path("~/.config/aiida-tasks/config.yaml")
DEFAULT_WORK_DIR = Path("/var/lib/aiida-tasks/work")

CodeRole = Literal["janus", "feff", "python"]


class Settings(Model):
    profile: str
    plan_db: Path
    policy_path: Path
    agent_token_file: Path
    approver_token_file: Path
    base_url: str = "http://127.0.0.1:8765"
    codes: dict[CodeRole, str] = {}  # role -> AiiDA code label, e.g. "feff@localhost"
    mp_api_key_env: str = "MP_API_KEY"
    daemon_check: bool = True
    work_dir: Path = DEFAULT_WORK_DIR  # localhost work directory; same absolute path on the host

    @field_validator(
        "plan_db", "policy_path", "agent_token_file", "approver_token_file", "work_dir"
    )
    @classmethod
    def _expand_user(cls, value: Path) -> Path:
        return value.expanduser()


def load_settings(path: str | os.PathLike[str] | None = None) -> Settings:
    """Read the YAML at `path`, else `$AIIDA_TASKS_CONFIG`, else ~/.config/aiida-tasks/config.yaml.

    `$AIIDA_TASKS_BASE_URL` and `$AIIDA_TASKS_WORK_DIR`, when set, override `base_url` and
    `work_dir` from the file (the container deployment sets them).
    Raises FileNotFoundError when the file is missing and ValueError when it is invalid.
    """
    if path is None:
        path = os.environ.get(CONFIG_ENV) or DEFAULT_CONFIG_PATH
    config_path = Path(path).expanduser()
    try:
        text = config_path.read_text()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"config file not found: {config_path} (pass a path or set {CONFIG_ENV})"
        ) from exc
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{config_path}: top level must be a mapping")
    for env_name, key in ((BASE_URL_ENV, "base_url"), (WORK_DIR_ENV, "work_dir")):
        if os.environ.get(env_name):
            data[key] = os.environ[env_name]
    return Settings.model_validate(data)
