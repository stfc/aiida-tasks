"""Bearer-token authentication for the agent and approver principals.

The agent token is read from a 0600 file. The approver token is never stored: the config holds
its SHA-256 and the presented bearer token is hashed and compared. The approver token also
satisfies agent operations; the agent token never satisfies approver ones.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from aiida_tasks.config import Settings

Principal = Literal["agent", "approver"]
REQUIRED_MODE = 0o600
TOKEN_LENGTH = 43  # characters of `generate_token()`: token_urlsafe(32)


@dataclass(frozen=True)
class Tokens:
    agent: str = field(repr=False)
    approver_sha256: str = field(repr=False)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def load_tokens(settings: Settings) -> Tokens:
    """Read the agent token file (refused unless mode 0600 and non-empty) and take the approver
    hash from the settings. Refuses an agent token that is the approver's."""
    agent = _read_token(settings.agent_token_file)
    if hmac.compare_digest(hash_token(agent).encode(), settings.approver_token_sha256.encode()):
        raise ValueError("agent and approver tokens must differ")
    return Tokens(agent=agent, approver_sha256=settings.approver_token_sha256)


def authenticate(authorization_header: str | None, tokens: Tokens) -> Principal | None:
    """Return the principal for a `Bearer <token>` header, or None if the token matches neither."""
    if not authorization_header:
        return None
    scheme, _, presented = authorization_header.partition(" ")
    presented = presented.strip()
    if scheme.lower() != "bearer" or not presented:
        return None
    is_approver = hmac.compare_digest(
        hash_token(presented).encode(), tokens.approver_sha256.encode()
    )
    is_agent = hmac.compare_digest(presented.encode(), tokens.agent.encode())
    if is_approver:
        return "approver"
    if is_agent:
        return "agent"
    return None


def permits(principal: Principal | None, required: Principal) -> bool:
    """True if `principal` may perform an operation that needs `required`."""
    if principal is None:
        return False
    return required == "agent" or principal == "approver"


def generate_token() -> str:
    return secrets.token_urlsafe(32)


def _read_token(path: Path) -> str:
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode != REQUIRED_MODE:
        raise PermissionError(
            f"{path} must be mode 0600, found {mode:04o} (fix with: chmod 600 {path})"
        )
    token = path.read_text().strip()
    if not token:
        raise ValueError(f"{path} is empty")
    return token
