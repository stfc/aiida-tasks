"""MCP Apps (`io.modelcontextprotocol/ui`) resources of the MCP transport.

Serves the `ui://aiida-tasks/plot-viewer` page that hosts render for the `get_view` tool. The page
is package data read straight from disk, so serving it never touches the AiiDA worker.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

from mcp.server.apps import Apps, ResourceCsp

PLOT_VIEWER_URI = "ui://aiida-tasks/plot-viewer"
PLOT_VIEWER_DESCRIPTION = (
    "Interactive plot of a result view (get_view): chi(k), chi(R), per-site and per-frame "
    "series, or any Vega-Lite spec. Display only, never citable."
)


@lru_cache(maxsize=1)
def load_plot_viewer_html() -> str:
    return (
        resources.files("aiida_tasks.transports")
        .joinpath("plot_viewer.html")
        .read_text(encoding="utf-8")
    )


def build_apps() -> Apps:
    """The Apps extension holding the plot viewer, with a default-deny CSP (no external domains)."""
    apps = Apps()
    apps.add_html_resource(
        PLOT_VIEWER_URI,
        load_plot_viewer_html(),
        name="plot-viewer",
        title="aiida-tasks plot viewer",
        description=PLOT_VIEWER_DESCRIPTION,
        csp=ResourceCsp(),
        prefers_border=True,
    )
    return apps
