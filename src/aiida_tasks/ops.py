"""The operation table: every API operation, its scope, HTTP route, MCP tool and CLI command.

This module is data only. It is the single place that says which operations are approver-only.
Transports and clients derive their routes, tools and commands from it, and the parity tests
check them against it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Scope = Literal["agent", "approver"]


@dataclass(frozen=True)
class Operation:
    """`name` is the API method name (the client mirrors it). `path` is an HTTP route template.
    `mcp_name` and `cli_name` are None when the operation has no tool or command."""

    name: str
    scope: Scope
    method: str
    path: str
    mcp_name: str | None = None
    cli_name: str | None = None

    def __post_init__(self) -> None:
        if self.scope == "approver" and self.mcp_name is not None:
            raise ValueError(f"approver operation {self.name!r} must not be an MCP tool")


OPERATIONS: tuple[Operation, ...] = (
    Operation("search_tasks", "agent", "POST", "/search_tasks", "search_tasks", "search"),
    Operation("propose_run", "agent", "POST", "/propose_run", "propose_run", "propose"),
    Operation("check", "agent", "GET", "/plans/{plan_id}", "check", "check"),
    Operation("get_proposal", "agent", "GET", "/plans/{plan_id}/proposal", "get_proposal"),
    Operation("advance", "agent", "POST", "/plans/{plan_id}/advance", cli_name="advance"),
    Operation("plan_events", "agent", "GET", "/plans/{plan_id}/events", "plan_events"),
    Operation("events", "agent", "GET", "/events", "events", "events"),
    Operation("list_chains", "agent", "GET", "/plans", "list_chains", "list"),
    Operation("get_result", "agent", "GET", "/results/{uuid}", "get_result", "result"),
    Operation("get_view", "agent", "GET", "/results/{uuid}/views/{name}", "get_view", "view"),
    Operation("capabilities", "agent", "GET", "/capabilities", "capabilities", "capabilities"),
    Operation(
        "create_investigation",
        "agent",
        "POST",
        "/investigations",
        "create_investigation",
        "create-investigation",
    ),
    Operation(
        "list_investigations",
        "agent",
        "GET",
        "/investigations",
        "list_investigations",
        "list-investigations",
    ),
    Operation(
        "get_investigation",
        "agent",
        "GET",
        "/investigations/{slug}",
        "get_investigation",
        "get-investigation",
    ),
    Operation(
        "update_investigation",
        "agent",
        "PATCH",
        "/investigations/{slug}",
        "update_investigation",
        "update-investigation",
    ),
    Operation("session_start", "agent", "POST", "/sessions", "session_start", "session-start"),
    Operation(
        "session_end",
        "agent",
        "POST",
        "/sessions/{session_id}/end",
        "session_end",
        "session-end",
    ),
    Operation(
        "what_changed",
        "agent",
        "GET",
        "/investigations/{slug}/changes",
        "what_changed",
        "what-changed",
    ),
    Operation("approve", "approver", "POST", "/plans/{plan_id}/approve", cli_name="approve"),
    Operation("continue_", "approver", "POST", "/plans/{plan_id}/continue", cli_name="continue"),
    Operation("stop", "approver", "POST", "/plans/{plan_id}/stop", cli_name="stop"),
    Operation("reload", "approver", "POST", "/reload", cli_name="reload"),
)

# Routes served without a bearer token and outside the operation table.
PAGE_ROUTES: tuple[tuple[str, str], ...] = (
    ("GET", "/health"),
    ("GET", "/approve/{plan_id}"),
)


def by_name(name: str) -> Operation:
    for operation in OPERATIONS:
        if operation.name == name:
            return operation
    raise KeyError(name)


def agent_ops() -> tuple[Operation, ...]:
    return tuple(op for op in OPERATIONS if op.scope == "agent")


def approver_ops() -> tuple[Operation, ...]:
    return tuple(op for op in OPERATIONS if op.scope == "approver")
