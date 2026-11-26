"""A real HTTP server on a loopback port, for tests that need a streamed response.

`httpx2.ASGITransport` buffers a response until the app finishes it, so a server-to-client
request (legacy elicitation) or a push stream cannot be tested through it.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from typing import Any

import anyio
import httpx2
import uvicorn
from mcp import Client
from mcp.client.streamable_http import streamable_http_client


@contextlib.asynccontextmanager
async def serving(app: Any) -> AsyncIterator[str]:
    """Serve `app` on 127.0.0.1 and yield its base URL; stops the server on exit."""
    config = uvicorn.Config(
        app, host="127.0.0.1", port=0, log_level="warning", timeout_graceful_shutdown=1
    )
    server = uvicorn.Server(config)
    async with anyio.create_task_group() as tg:
        tg.start_soon(server.serve)
        with anyio.fail_after(10):
            while not server.started:
                await anyio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        try:
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True


@contextlib.asynccontextmanager
async def live_client(
    app: Any, token: str = "agent-secret", path: str = "/mcp", **client_kwargs: Any
) -> AsyncIterator[Client]:
    """A `Client` talking Streamable HTTP to `app` served on a loopback port."""
    async with serving(app) as base_url:
        http = httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"})
        async with http:
            transport = streamable_http_client(f"{base_url}{path}", http_client=http)
            async with Client(transport, **client_kwargs) as client:
                yield client
