from __future__ import annotations

import re

import anyio
import pytest
from mcp import Client
from test_mcp import SESSION_ID, TOOL_NAMES, FakeBackend

from aiida_tasks.transports.mcp import build_mcp
from aiida_tasks.transports.mcp_apps import PLOT_VIEWER_URI, load_plot_viewer_html

APP_MIME = "text/html;profile=mcp-app"


def _run(body, backend: FakeBackend | None = None):
    async def main():
        async with Client(build_mcp(backend or FakeBackend())) as client:
            return await body(client)

    return anyio.run(main)


def test_only_get_view_is_bound_to_the_plot_viewer():
    async def body(client):
        return (await client.list_tools()).tools

    tools = _run(body)
    assert {tool.name for tool in tools} == TOOL_NAMES
    bound = {
        tool.name: tool.meta["ui"]["resourceUri"]
        for tool in tools
        if tool.meta and "ui" in tool.meta
    }
    assert bound == {"get_view": PLOT_VIEWER_URI}


def test_the_plot_viewer_is_a_default_deny_app_resource():
    async def body(client):
        listed = await client.list_resources()
        read = await client.read_resource(PLOT_VIEWER_URI)
        return listed.resources, read

    resources, read = _run(body)
    listed = next(r for r in resources if str(r.uri) == PLOT_VIEWER_URI)
    assert listed.mime_type == APP_MIME
    assert listed.meta["ui"]["prefersBorder"] is True
    assert not listed.meta["ui"]["csp"]
    content = read.contents[0]
    assert content.mime_type == APP_MIME
    assert content.text == load_plot_viewer_html()


def test_the_page_is_self_contained_and_speaks_the_apps_protocol():
    html = load_plot_viewer_html()
    for method in (
        "ui/initialize",
        "ui/notifications/initialized",
        "ui/notifications/tool-input",
        "ui/notifications/tool-result",
        "ui/notifications/size-changed",
        "tools/call",
        "get_view",
    ):
        assert method in html
    assert not re.search(r"<(script|link|img|iframe)\b[^>]*\b(src|href)=[\"']?(https?:)?//", html)
    assert "@import" not in html
    assert "url(http" not in html


def test_the_page_marks_displayed_series_as_not_citable():
    html = load_plot_viewer_html()
    assert "Display-only preview" in html
    assert "Not citable" in html
    assert "[[aiida:&lt;uuid&gt;]]" in html
    assert "display_only" in html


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
