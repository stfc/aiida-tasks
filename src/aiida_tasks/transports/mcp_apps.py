"""MCP Apps (`io.modelcontextprotocol/ui`) resources of the MCP transport.

Serves the `ui://aiida-tasks/*` pages that hosts render for tool results: the plot viewer
(`get_view`), the workflow viewer (`propose_run`, `check`, `get_proposal`), the structure viewer
(`get_result`) and the notebook viewer (bound by the notebook tools). Each page is one offline
document: package data read from disk, with the shared style and bridge script inlined, served
under a default-deny CSP. The plot and structure viewers are Vite builds (`viewers/`, rebuilt
with `make viewers`) that already inline both, and stay under LibreChat's 4 MiB
`maxPersistedAppBytes`. Serving a page never touches the AiiDA worker.

The same pages are served standalone by the HTTP transport (`/ui/*`) behind signed, expiring
URLs: `sign_view_url` builds one, `verify_view_sig` checks it and `inject_standalone_data` embeds
the tool result the page would otherwise receive from an MCP host.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from collections.abc import Mapping
from functools import lru_cache
from importlib import resources
from typing import Any
from urllib.parse import urlencode

from mcp.server.apps import Apps, ResourceCsp

PLOT_VIEWER_URI = "ui://aiida-tasks/plot-viewer"
WORKFLOW_VIEWER_URI = "ui://aiida-tasks/workflow-viewer"
STRUCTURE_VIEWER_URI = "ui://aiida-tasks/structure-viewer"
NOTEBOOK_VIEWER_URI = "ui://aiida-tasks/notebook-viewer"

PLOT_VIEWER_DESCRIPTION = (
    "Interactive plot of a result view (get_view): chi(k), chi(R), per-site and per-frame "
    "series, or any Vega-Lite spec. Display only, never citable; a chi(R) can be stored through "
    "a proposed exafs.chir.v1 step."
)
WORKFLOW_VIEWER_DESCRIPTION = (
    "A plan or workflow as a graph of steps with their states, trust levels, headline values and "
    "[[aiida:<uuid>]] citations, for propose_run, check and get_proposal. A plan awaiting approval "
    "shows an inline form where a person confirms it (approve_from_app), with the approval page "
    "as a fallback."
)
STRUCTURE_VIEWER_DESCRIPTION = (
    "A result node (get_result): an interactive 3D view of a structure or trajectory, or a card "
    "of the node's headline values, outputs and views."
)
NOTEBOOK_VIEWER_DESCRIPTION = (
    "An investigation notebook: its Markdown with clickable [[aiida:<uuid>]] citations, lint "
    "warnings, snapshot history and diffs."
)

VIEW_URL_TTL_S = 3600
VIEW_SECRET_LABEL = b"aiida-tasks-view-url-v1:"
VIEW_SIG_LENGTH = 32
VIEWER_CSP = (
    "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; media-src 'self' data:; connect-src 'none'; frame-src 'none'; "
    "object-src 'none'; base-uri 'self'"
)
STANDALONE_DATA_ID = "aiida-standalone-data"

_STYLE_MARK = "/*@@APP_STYLE@@*/"
_BRIDGE_MARK = "/*@@APP_BRIDGE@@*/"


def _package_text(name: str) -> str:
    try:
        return resources.files("aiida_tasks.transports").joinpath(name).read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"{name} is missing; build the viewer bundles with `make viewers` from the repo root"
        ) from exc


def _compose(page: str) -> str:
    html = _package_text(page)
    return html.replace(_STYLE_MARK, _package_text("app_common.css")).replace(
        _BRIDGE_MARK, _package_text("app_bridge.js")
    )


@lru_cache(maxsize=1)
def load_plot_viewer_html() -> str:
    return _package_text("plot_viewer.html")


@lru_cache(maxsize=1)
def load_workflow_viewer_html() -> str:
    return _compose("workflow_viewer.html")


@lru_cache(maxsize=1)
def load_structure_viewer_html() -> str:
    return _package_text("structure_viewer.html")


@lru_cache(maxsize=1)
def load_notebook_viewer_html() -> str:
    return _compose("notebook_viewer.html")


def build_apps() -> Apps:
    """The Apps extension holding the four viewers, each with a default-deny CSP (no domains)."""
    apps = Apps()
    pages = (
        (
            PLOT_VIEWER_URI,
            load_plot_viewer_html(),
            "plot-viewer",
            "aiida-tasks plot viewer",
            PLOT_VIEWER_DESCRIPTION,
        ),
        (
            WORKFLOW_VIEWER_URI,
            load_workflow_viewer_html(),
            "workflow-viewer",
            "aiida-tasks workflow viewer",
            WORKFLOW_VIEWER_DESCRIPTION,
        ),
        (
            STRUCTURE_VIEWER_URI,
            load_structure_viewer_html(),
            "structure-viewer",
            "aiida-tasks structure viewer",
            STRUCTURE_VIEWER_DESCRIPTION,
        ),
        (
            NOTEBOOK_VIEWER_URI,
            load_notebook_viewer_html(),
            "notebook-viewer",
            "aiida-tasks notebook viewer",
            NOTEBOOK_VIEWER_DESCRIPTION,
        ),
    )
    for uri, html, name, title, description in pages:
        apps.add_html_resource(
            uri,
            html,
            name=name,
            title=title,
            description=description,
            csp=ResourceCsp(),
            prefers_border=True,
        )
    return apps


def derive_view_secret(seed: bytes | str | None) -> bytes:
    """The HMAC key of signed viewer URLs: derived from `seed`, random per process without one."""
    if seed is None:
        seed = secrets.token_bytes(32)
    if isinstance(seed, str):
        seed = seed.encode()
    return hashlib.sha256(VIEW_SECRET_LABEL + seed).digest()


def _canonical_query(query: Mapping[str, str] | None) -> str:
    pairs = sorted((k, v) for k, v in (query or {}).items() if v and k not in ("exp", "sig"))
    return urlencode(pairs)


def _signature(path: str, canonical: str, exp: int, secret: bytes) -> str:
    message = f"{path}?{canonical}:{exp}" if canonical else f"{path}:{exp}"
    return hmac.new(secret, message.encode(), hashlib.sha256).hexdigest()[:VIEW_SIG_LENGTH]


def sign_view_url(
    base_url: str,
    path: str,
    secret: bytes,
    *,
    query: Mapping[str, str] | None = None,
    ttl_s: int = VIEW_URL_TTL_S,
    now: int | None = None,
) -> str:
    """A URL for `path` that `verify_view_sig` accepts until `ttl_s` seconds from `now`. The
    signature covers the path, the expiry and every non-empty query parameter."""
    exp = (int(time.time()) if now is None else now) + ttl_s
    signed = {k: v for k, v in (query or {}).items() if v and k not in ("exp", "sig")}
    sig = _signature(path, _canonical_query(signed), exp, secret)
    params = urlencode({**signed, "exp": str(exp), "sig": sig})
    return f"{base_url.rstrip('/')}{path}?{params}"


def verify_view_sig(
    path: str,
    secret: bytes,
    *,
    exp: str | None,
    sig: str | None,
    query: Mapping[str, str] | None = None,
    now: int | None = None,
) -> bool:
    """True when `sig` is the signature of `path`, `query` and `exp`, and `exp` is not past."""
    if not exp or not sig:
        return False
    try:
        expiry = int(exp)
    except ValueError:
        return False
    if expiry < (int(time.time()) if now is None else now):
        return False
    expected = _signature(path, _canonical_query(query), expiry, secret)
    return hmac.compare_digest(expected, sig)


def inject_standalone_data(html: str, payload: Any) -> str:
    """Embed `payload` as the page's tool result, which the bridge reads when no host is present.

    The JSON is escaped so that it cannot end the script element or open an HTML comment."""
    safe = (
        json.dumps(payload, separators=(",", ":"))
        .replace("</", "<\\/")
        .replace("<!--", "<\\u0021--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    block = f'<script id="{STANDALONE_DATA_ID}" type="application/json">{safe}</script>'
    at = html.lower().rfind("</body>")
    if at < 0:
        return html + block
    return html[:at] + block + html[at:]
