from __future__ import annotations

import re

import anyio
import pytest
from mcp import Client
from test_mcp import PLAN_ID, SESSION_ID, TOOL_NAMES, ApprovingBackend, FakeBackend

from aiida_tasks.transports.mcp import build_mcp
from aiida_tasks.transports.mcp_apps import (
    NOTEBOOK_VIEWER_URI,
    PLOT_VIEWER_URI,
    STRUCTURE_VIEWER_URI,
    WORKFLOW_VIEWER_URI,
    load_notebook_viewer_html,
    load_plot_viewer_html,
    load_structure_viewer_html,
    load_workflow_viewer_html,
)

APP_MIME = "text/html;profile=mcp-app"
PAGES = {
    PLOT_VIEWER_URI: load_plot_viewer_html,
    WORKFLOW_VIEWER_URI: load_workflow_viewer_html,
    STRUCTURE_VIEWER_URI: load_structure_viewer_html,
    NOTEBOOK_VIEWER_URI: load_notebook_viewer_html,
}
BINDINGS = {
    "get_view": PLOT_VIEWER_URI,
    "propose_run": WORKFLOW_VIEWER_URI,
    "check": WORKFLOW_VIEWER_URI,
    "get_proposal": WORKFLOW_VIEWER_URI,
    "get_result": STRUCTURE_VIEWER_URI,
}
APP_ONLY_BINDINGS = {"approve_from_app": WORKFLOW_VIEWER_URI}
BUNDLED = {PLOT_VIEWER_URI, STRUCTURE_VIEWER_URI}
MAX_PERSISTED_APP_BYTES = 4 * 1024 * 1024


def _run(body, backend: FakeBackend | None = None):
    async def main():
        async with Client(build_mcp(backend or FakeBackend())) as client:
            return await body(client)

    return anyio.run(main)


def test_only_the_viewed_tools_are_bound_to_a_viewer():
    async def body(client):
        return (await client.list_tools()).tools

    tools = _run(body)
    assert {tool.name for tool in tools} == TOOL_NAMES
    bound = {
        tool.name: tool.meta["ui"]["resourceUri"]
        for tool in tools
        if tool.meta and "ui" in tool.meta
    }
    assert bound == BINDINGS


def test_the_approval_tool_is_bound_to_the_workflow_viewer_for_the_app_only():
    async def body(client):
        return (await client.list_tools()).tools

    tools = _run(body, ApprovingBackend())
    app_only = {
        tool.name: tool.meta["ui"]["resourceUri"]
        for tool in tools
        if tool.meta and tool.meta["ui"].get("visibility") == ["app"]
    }
    assert app_only == APP_ONLY_BINDINGS
    assert {tool.name for tool in tools} == TOOL_NAMES | set(APP_ONLY_BINDINGS)


def test_the_workflow_viewer_has_an_inline_approval_form():
    html = load_workflow_viewer_html()
    assert "approve_from_app" in html
    assert "Approve & Run" in html
    assert "Open approval page" in html
    assert 'Type "approve" or' in html


def test_every_viewer_is_a_default_deny_app_resource():
    async def body(client):
        listed = await client.list_resources()
        reads = {uri: await client.read_resource(uri) for uri in PAGES}
        return listed.resources, reads

    resources, reads = _run(body)
    assert {str(r.uri) for r in resources} == set(PAGES)
    for resource in resources:
        assert resource.mime_type == APP_MIME
        assert resource.meta["ui"]["prefersBorder"] is True
        assert not resource.meta["ui"]["csp"]
    for uri, read in reads.items():
        content = read.contents[0]
        assert content.mime_type == APP_MIME
        assert content.text == PAGES[uri]()


@pytest.mark.parametrize("uri", PAGES)
def test_each_page_is_self_contained_and_speaks_the_apps_protocol(uri):
    html = PAGES[uri]()
    for method in (
        "ui/initialize",
        "2026-01-26",
        "ui/notifications/initialized",
        "ui/notifications/tool-input",
        "ui/notifications/tool-result",
        "ui/notifications/size-changed",
        "tools/call",
    ):
        assert method in html
    assert "@@APP_" not in html
    assert not re.search(r"<(script|link|img|iframe)\b[^>]*\b(src|href)=[\"']?(https?:)?//", html)
    assert "@import" not in html
    assert "url(http" not in html
    if uri not in BUNDLED:
        assert not re.search(r"(fetch|XMLHttpRequest|WebSocket|importScripts)\(", html)
    assert len(re.findall(r"<script\b", html)) == len(re.findall(r"</script>", html))


def test_the_pages_call_the_tools_they_are_built_around():
    plot, flow, struct, note = (
        load_plot_viewer_html(),
        load_workflow_viewer_html(),
        load_structure_viewer_html(),
        load_notebook_viewer_html(),
    )
    assert "check" in flow and "get_proposal" in flow and "get_result" in flow
    assert "get_result" in struct and "get_view" in struct
    assert "get_result" in note and "notebook_diff" in note
    for html in (plot, flow, struct, note):
        assert "[[aiida:" in html


@pytest.mark.parametrize("uri", sorted(BUNDLED))
def test_the_bundled_viewers_stay_under_the_persisted_app_cap(uri):
    assert len(PAGES[uri]().encode("utf-8")) < MAX_PERSISTED_APP_BYTES


def test_the_plot_viewer_bundles_vega_embed_and_marks_series_as_not_citable():
    html = load_plot_viewer_html()
    assert "vega-embed" in html
    assert "AppKit" in html
    assert "Display only, not citable" in html
    assert "display_only" in html
    assert "[[aiida:<uuid>]]" in html
    assert "matterviz" not in html


def test_the_structure_viewer_bundles_matterviz_and_the_node_card_fallback():
    html = load_structure_viewer_html()
    assert "matterviz" in html
    assert "nodeCard" in html and "AppKit" in html
    assert "ui/open-link" in html
    assert "Trajectory too large" in html
    assert "vega-embed" not in html
    assert "PhononModeExplorer" not in html


def test_the_notebook_viewer_is_registered_with_no_bound_tool():
    async def body(client):
        return await client.read_resource(NOTEBOOK_VIEWER_URI)

    assert _run(body).contents[0].text == load_notebook_viewer_html()
    assert NOTEBOOK_VIEWER_URI not in BINDINGS.values()


def test_viewed_tools_still_return_the_plain_structured_payload():
    backend = FakeBackend()

    async def body(client):
        return (
            await client.call_tool("check", {"plan_id": PLAN_ID}),
            await client.call_tool("get_proposal", {"plan_id": PLAN_ID}),
            await client.call_tool("get_result", {"uuid": "abc-123"}),
        )

    checked, proposal, result = _run(body, backend)
    for reply in (checked, proposal, result):
        assert not reply.is_error
    assert checked.structured_content["plan_id"] == PLAN_ID
    assert checked.structured_content["state"] == "awaiting_approval"
    assert proposal.structured_content["plan_id"] == PLAN_ID
    assert proposal.structured_content["approve_url"].endswith(PLAN_ID)
    assert result.structured_content["uuid"] == "abc-123"
    assert result.structured_content["task_id"] == "mlip.md.v1"
    assert [name for name, _ in backend.calls] == ["check", "get_proposal", "get_result"]


def test_get_view_still_returns_the_plain_structured_payload():
    backend = FakeBackend()

    async def body(client):
        return await client.call_tool(
            "get_view", {"uuid": "abc-123", "name": "series", "params": {"view": "chi_r"}}
        )

    result = _run(body, backend)
    assert not result.is_error
    assert result.structured_content == {"view": "series", "data": {"k": [1.0]}}
    assert backend.calls == [("get_view", ("abc-123", "series", {"view": "chi_r"}))]


@pytest.mark.parametrize(
    "transcript",
    [
        '{"role": "user", "content": "hi"}\n',
        '{"role": "user", "content": "hi"}',
        "[1, 2]",
        "42",
        "plain text",
        '{"role": "user"}\n{"role": "assistant", "content": "ok"}\n',
    ],
)
def test_session_end_passes_a_transcript_through_unchanged(transcript):
    backend = FakeBackend()

    async def body(client):
        return await client.call_tool(
            "session_end", {"session_id": SESSION_ID, "transcript": transcript}
        )

    result = _run(body, backend)
    assert not result.is_error, result.content
    assert dict(backend.calls)["session_end"] == (SESSION_ID, transcript)
