"""Bearer-token authentication for the agent and approver principals (handoff section 4.1).

The approver token also satisfies agent operations; the agent token never satisfies approver ones.
"""

from __future__ import annotations

import hmac
import secrets
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from aiida_tasks.config import Settings

Principal = Literal["agent", "approver"]
REQUIRED_MODE = 0o600


@dataclass(frozen=True)
class Tokens:
    agent: str = field(repr=False)
    approver: str = field(repr=False)


def load_tokens(settings: Settings) -> Tokens:
    """Read both token files. Refuses files that are not mode 0600 or are empty."""
    agent = _read_token(settings.agent_token_file)
    approver = _read_token(settings.approver_token_file)
    if hmac.compare_digest(agent.encode(), approver.encode()):
        raise ValueError("agent and approver tokens must differ")
    return Tokens(agent=agent, approver=approver)


def authenticate(authorization_header: str | None, tokens: Tokens) -> Principal | None:
    """Return the principal for a `Bearer <token>` header, or None if the token matches neither."""
    if not authorization_header:
        return None
    scheme, _, presented = authorization_header.partition(" ")
    presented = presented.strip()
    if scheme.lower() != "bearer" or not presented:
        return None
    presented_bytes = presented.encode()
    is_approver = hmac.compare_digest(presented_bytes, tokens.approver.encode())
    is_agent = hmac.compare_digest(presented_bytes, tokens.agent.encode())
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
