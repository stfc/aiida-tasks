"""Service settings, loaded from the YAML config file."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, field_validator, model_validator

from aiida_tasks.models import Model

CONFIG_ENV = "AIIDA_TASKS_CONFIG"
BASE_URL_ENV = "AIIDA_TASKS_BASE_URL"
APPROVE_BASE_URL_ENV = "AIIDA_TASKS_APPROVE_BASE_URL"
WORK_DIR_ENV = "AIIDA_TASKS_WORK_DIR"
DAEMON_HEARTBEAT_ENV = "AIIDA_TASKS_DAEMON_HEARTBEAT"
APPROVAL_MODE_ENV = "AIIDA_TASKS_APPROVAL_MODE"
DEFAULT_CONFIG_PATH = Path("~/.config/aiida-tasks/config.yaml")
DEFAULT_WORK_DIR = Path("/var/lib/aiida-tasks/work")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
PLACEHOLDER_SHA256 = "0" * 64


class TargetConfig(Model):
    """One compute target, defined only by the operator.

    `codes` maps a role name (a plain string a task declares in `code_roles`) to an AiiDA code
    label. `resources` maps a role name, or `default`, to scheduler resource options.
    `max_concurrent` caps active steps on this target across all plans; None is unlimited.
    `name` is the key under `Settings.targets`, filled in when the settings load.
    """

    name: str = ""
    computer: str = Field(min_length=1)
    codes: dict[str, str] = Field(default_factory=dict)
    resources: dict[str, dict[str, Any]] = Field(default_factory=dict)
    max_concurrent: int | None = None
    clean_workdir: bool = True  # remove the remote work directory after a step finishes

    @field_validator("max_concurrent")
    @classmethod
    def _at_least_one(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("max_concurrent must be null or at least 1")
        return value


class OAuthSettings(Model):
    """OAuth 2.1 resource-server settings: bearer JWTs from an external authorization server.

    `issuer_url` is the authorization server (advertised in RFC 9728 protected-resource metadata and
    checked as `iss`). `audience` is the `aud` a token must carry; None means this service's MCP
    resource URL. Exactly one key source is configured: `jwks_url` (RS256/ES256, keys fetched and
    cached) or `hs256_secret_env` (the name of an environment variable holding a shared HS256
    secret). A token's `scope` (or `scp`) claim maps `approver_scope` to the approver role and
    `agent_scope` to the agent role; `subject_claim` names the claim recorded as the approver.
    `allow_static_tokens` keeps the loopback agent and approver tokens working beside OAuth.
    """

    issuer_url: str = Field(min_length=1)
    audience: str | None = None
    jwks_url: str | None = None
    hs256_secret_env: str | None = None
    scopes_supported: list[str] = Field(default_factory=lambda: ["aiida:agent", "aiida:approver"])
    agent_scope: str = "aiida:agent"
    approver_scope: str = "aiida:approver"
    subject_claim: str = "sub"
    allow_static_tokens: bool = True

    @model_validator(mode="after")
    def _one_key_source(self) -> OAuthSettings:
        if (self.jwks_url is None) == (self.hs256_secret_env is None):
            raise ValueError("oauth needs exactly one of jwks_url and hs256_secret_env")
        return self


class Settings(Model):
    """`workspace` names this deployment in provenance stamps. `policy_mode` is `locked`; `open`
    is a later phase and is rejected at load. `approver_token_sha256` is the hex
    SHA-256 of the approver's bearer token; the token itself is never stored on the server.
    `session_idle_timeout` (seconds) closes idle agent sessions, `transcript_max_tool_output`
    (bytes) cuts long tool output in stored transcripts, and `environment_packages` lists extra
    distributions for the environment record (None: the default list). `oauth` turns on OAuth
    bearer-token verification beside the static tokens. `approval_mode` is how `propose_run` asks
    an MCP client's person to approve: `elicitation` is a typed confirmation inside the client (no
    approver token), `url` sends them to the approval page; None picks `url` with `oauth` and
    `elicitation` without (see `effective_approval_mode`).
    """

    profile: str
    workspace: str = Field(min_length=1)
    policy_mode: Literal["locked", "open"] = "locked"
    plan_db: Path
    policy_path: Path
    agent_token_file: Path
    approver_token_sha256: str
    base_url: str = "http://127.0.0.1:8765"
    # Base of approve_url, the link a person opens. None: base_url. Set it when the service is
    # reached on another address from the approver's browser (a published container port, a tunnel).
    approve_base_url: str | None = None
    targets: dict[str, TargetConfig] = Field(default_factory=dict)
    mp_api_key_env: str = "MP_API_KEY"
    daemon_check: bool = True
    work_dir: Path = DEFAULT_WORK_DIR  # localhost work directory; same absolute path on the host
    # File the daemon touches while its worker runs. Set when the daemon is in another container, so
    # the local daemon client cannot see it. None: ask the local daemon client.
    daemon_heartbeat_file: Path | None = None
    session_idle_timeout: int = Field(default=86400, ge=1)
    transcript_max_tool_output: int = Field(default=4096, ge=1)
    environment_packages: list[str] | None = None
    oauth: OAuthSettings | None = None  # None: only the static agent and approver tokens
    approval_mode: Literal["elicitation", "url"] | None = None
    # Directory of the operator's YAML task manifests (`*.yaml`), loaded beside the entry points.
    tasks_dir: Path | None = None

    @property
    def effective_approval_mode(self) -> Literal["elicitation", "url"]:
        """`approval_mode` when set; else `url` for an OAuth (shared) deployment, so approval stays
        out of band, and `elicitation` for a local single-user one."""
        if self.approval_mode is not None:
            return self.approval_mode
        return "url" if self.oauth is not None else "elicitation"

    @field_validator("policy_mode")
    @classmethod
    def _only_locked_is_built(cls, value: str) -> str:
        if value == "open":
            raise ValueError(
                "policy_mode 'open' is not available: open mode arrives in a later phase "
                "(set policy_mode: locked)"
            )
        return value

    @field_validator("approver_token_sha256")
    @classmethod
    def _sha256_hex(cls, value: str) -> str:
        if not SHA256_HEX.fullmatch(value):
            raise ValueError("approver_token_sha256 must be 64 lowercase hex characters")
        return value

    @field_validator(
        "plan_db",
        "policy_path",
        "agent_token_file",
        "work_dir",
        "daemon_heartbeat_file",
        "tasks_dir",
    )
    @classmethod
    def _expand_user(cls, value: Path | None) -> Path | None:
        return None if value is None else value.expanduser()

    @model_validator(mode="after")
    def _name_targets(self) -> Settings:
        for key, target in self.targets.items():
            target.name = key
        return self


def load_settings(path: str | os.PathLike[str] | None = None) -> Settings:
    """Read the YAML at `path`, else `$AIIDA_TASKS_CONFIG`, else ~/.config/aiida-tasks/config.yaml.

    `$AIIDA_TASKS_BASE_URL`, `$AIIDA_TASKS_APPROVE_BASE_URL`, `$AIIDA_TASKS_WORK_DIR` and
    `$AIIDA_TASKS_DAEMON_HEARTBEAT` and `$AIIDA_TASKS_APPROVAL_MODE`, when set, override
    `base_url`, `approve_base_url`, `work_dir`, `daemon_heartbeat_file` and `approval_mode` from
    the file (the container deployment sets them).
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
    overrides = (
        (BASE_URL_ENV, "base_url"),
        (APPROVE_BASE_URL_ENV, "approve_base_url"),
        (WORK_DIR_ENV, "work_dir"),
        (DAEMON_HEARTBEAT_ENV, "daemon_heartbeat_file"),
        (APPROVAL_MODE_ENV, "approval_mode"),
    )
    for env_name, key in overrides:
        if os.environ.get(env_name):
            data[key] = os.environ[env_name]
    return Settings.model_validate(data)
