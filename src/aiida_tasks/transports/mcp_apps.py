"""MCP Apps (`io.modelcontextprotocol/ui`) resources of the MCP transport.

Serves the `ui://aiida-tasks/*` pages that hosts render for tool results: the plot viewer
(`get_view`), the workflow viewer (`check`, `get_proposal`), the structure viewer (`get_result`)
and the notebook viewer (bound by the notebook tools). Each page is one offline document: package
data read from disk, with the shared style and bridge script inlined, served under a default-deny
CSP. Serving a page never touches the AiiDA worker.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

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
    "[[aiida:<uuid>]] citations, for check and get_proposal."
)
STRUCTURE_VIEWER_DESCRIPTION = (
    "A result node (get_result): an interactive 3D view of a structure or trajectory, or a card "
    "of the node's headline values, outputs and views."
)
NOTEBOOK_VIEWER_DESCRIPTION = (
    "An investigation notebook: its Markdown with clickable [[aiida:<uuid>]] citations, lint "
    "warnings, snapshot history and diffs."
)

_STYLE_MARK = "/*@@APP_STYLE@@*/"
_BRIDGE_MARK = "/*@@APP_BRIDGE@@*/"


def _package_text(name: str) -> str:
    return resources.files("aiida_tasks.transports").joinpath(name).read_text(encoding="utf-8")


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
    return _compose("structure_viewer.html")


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
