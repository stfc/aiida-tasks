"""Bearer-token authentication for the agent and approver principals.

The agent token is read from a 0600 file. The approver token is never stored: the config holds
its SHA-256 and the presented bearer token is hashed and compared. The approver token also
satisfies agent operations; the agent token never satisfies approver ones.

`OAuthVerifier` adds the OAuth 2.1 resource-server side: it accepts a JWT bearer token from the
configured authorization server (signature, `iss`, `aud` and `exp` checked) and maps its scopes to
the same two principals. A verified approver also carries its subject, which transports record as
the approver instead of any name the client sends. The static tokens keep working beside it when
`allow_static_tokens` is set. Verification is pure Python and runs off the AiiDA worker.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import stat
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import anyio.to_thread
import jwt
from mcp.server.auth.provider import AccessToken

from aiida_tasks.config import OAuthSettings, Settings

Principal = Literal["agent", "approver"]
REQUIRED_MODE = 0o600
TOKEN_LENGTH = 43  # characters of `generate_token()`: token_urlsafe(32)
ASYMMETRIC_ALGORITHMS = ["RS256", "ES256"]
HS256_MIN_SECRET_BYTES = 32
JWKS_CACHE_SECONDS = 300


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


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    """Who a request is: the role, how it was proven, and (for OAuth) the verified subject."""

    role: Principal
    subject: str | None = None
    via: Literal["static", "oauth"] = "static"
    scopes: tuple[str, ...] = ()


def bearer_token(authorization_header: str | None) -> str | None:
    """The token of a `Bearer <token>` header, or None for any other or empty header."""
    if not authorization_header:
        return None
    scheme, _, presented = authorization_header.partition(" ")
    presented = presented.strip()
    if scheme.lower() != "bearer" or not presented:
        return None
    return presented


def authenticate(authorization_header: str | None, tokens: Tokens) -> Principal | None:
    """Return the principal for a `Bearer <token>` header, or None if the token matches neither."""
    presented = bearer_token(authorization_header)
    if presented is None:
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


def identify(authorization_header: str | None, tokens: Tokens) -> AuthenticatedPrincipal | None:
    """`authenticate`, as an `AuthenticatedPrincipal` (static, no subject)."""
    role = authenticate(authorization_header, tokens)
    return None if role is None else AuthenticatedPrincipal(role)


def permits(principal: Principal | None, required: Principal) -> bool:
    """True if `principal` may perform an operation that needs `required`."""
    if principal is None:
        return False
    return required == "agent" or principal == "approver"


class OAuthVerifier:
    """Verifies bearer tokens for the protected resource; satisfies `mcp`'s `TokenVerifier`.

    `audience` is the `aud` a JWT must carry (the caller passes `OAuthSettings.audience` or the MCP
    resource URL). `key_resolver(token)` overrides key lookup, for tests and custom key stores; it
    is used with the asymmetric algorithms. Otherwise the key is the shared HS256 secret named by
    `hs256_secret_env` (read from `environ` once, at least 32 bytes) or a cached JWKS fetch.
    A token with neither the agent nor the approver scope, or an approver token without a subject,
    is refused.
    """

    def __init__(
        self,
        oauth: OAuthSettings,
        tokens: Tokens,
        *,
        audience: str,
        key_resolver: Callable[[str], Any] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self._oauth = oauth
        self._tokens = tokens
        self._audience = audience
        self._algorithms = ASYMMETRIC_ALGORITHMS
        if key_resolver is not None:
            self._resolve_key = key_resolver
        elif oauth.hs256_secret_env is not None:
            secret = (os.environ if environ is None else environ).get(oauth.hs256_secret_env, "")
            if len(secret.encode()) < HS256_MIN_SECRET_BYTES:
                raise ValueError(
                    f"{oauth.hs256_secret_env} must hold an HS256 secret of at least "
                    f"{HS256_MIN_SECRET_BYTES} bytes"
                )
            self._algorithms = ["HS256"]
            self._resolve_key = lambda _token: secret
        else:
            assert oauth.jwks_url is not None
            client = jwt.PyJWKClient(oauth.jwks_url, cache_keys=True, lifespan=JWKS_CACHE_SECONDS)
            self._resolve_key = lambda token: client.get_signing_key_from_jwt(token).key

    def authenticate_header(self, authorization: str | None) -> AuthenticatedPrincipal | None:
        """The principal for a `Bearer <token>` header, or None. Blocks when a JWKS fetch is due."""
        found = self._authenticate(authorization)
        return None if found is None else found[0]

    async def verify_token(self, token: str) -> AccessToken | None:
        found = await anyio.to_thread.run_sync(self._authenticate, f"Bearer {token}")
        if found is None:
            return None
        principal, claims = found
        subject = principal.subject
        client_id = claims.get("client_id") or claims.get("azp") or subject or principal.role
        audience = claims.get("aud")
        return AccessToken(
            token=token,
            client_id=str(client_id),
            scopes=list(principal.scopes),
            expires_at=int(claims["exp"]) if "exp" in claims else None,
            resource=self._audience if audience is not None else None,
            subject=subject,
            claims={k: v for k, v in claims.items() if k in ("iss", "act")} or None,
        )

    def _authenticate(
        self, authorization: str | None
    ) -> tuple[AuthenticatedPrincipal, dict[str, Any]] | None:
        if self._oauth.allow_static_tokens:
            static = identify(authorization, self._tokens)
            if static is not None:
                return static, {}
        token = bearer_token(authorization)
        if token is None:
            return None
        claims = self._claims(token)
        if claims is None:
            return None
        principal = self._principal(claims)
        return None if principal is None else (principal, claims)

    def _claims(self, token: str) -> dict[str, Any] | None:
        try:
            return jwt.decode(
                token,
                self._resolve_key(token),
                algorithms=self._algorithms,
                audience=self._audience,
                issuer=self._oauth.issuer_url,
                options={"require": ["exp", "iss", "aud"]},
            )
        except jwt.PyJWTError:
            return None

    def _principal(self, claims: dict[str, Any]) -> AuthenticatedPrincipal | None:
        scopes = _scopes(claims)
        subject = claims.get(self._oauth.subject_claim) or claims.get("preferred_username")
        subject = subject.strip() if isinstance(subject, str) and subject.strip() else None
        if self._oauth.approver_scope in scopes:
            role: Principal = "approver"
        elif self._oauth.agent_scope in scopes:
            role = "agent"
        else:
            return None
        if role == "approver" and subject is None:
            return None
        return AuthenticatedPrincipal(role, subject, "oauth", tuple(scopes))


def _scopes(claims: Mapping[str, Any]) -> list[str]:
    """The scopes of a token: `scope` (space-separated, RFC 9068) or `scp` (string or list)."""
    raw = claims.get("scope", claims.get("scp", ""))
    if isinstance(raw, str):
        return raw.split()
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, str)]
    return []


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
