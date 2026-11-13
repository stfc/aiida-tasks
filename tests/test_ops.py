import pytest

from aiida_tasks.ops import (
    OPERATIONS,
    PAGE_ROUTES,
    Operation,
    agent_ops,
    approver_ops,
    by_name,
)


def test_approver_operations_are_exactly_approve_continue_and_stop():
    assert {op.name for op in approver_ops()} == {"approve", "continue_", "stop"}


def test_every_operation_is_in_exactly_one_scope():
    assert set(agent_ops()) | set(approver_ops()) == set(OPERATIONS)
    assert not set(agent_ops()) & set(approver_ops())


def test_approver_operations_are_never_mcp_tools():
    assert all(op.mcp_name is None for op in approver_ops())


def test_an_approver_operation_cannot_name_an_mcp_tool():
    with pytest.raises(ValueError, match="must not be an MCP tool"):
        Operation("approve", "approver", "POST", "/plans/{plan_id}/approve", mcp_name="approve")


@pytest.mark.parametrize("attribute", ["name", "mcp_name", "cli_name"])
def test_names_are_unique(attribute):
    names = [getattr(op, attribute) for op in OPERATIONS if getattr(op, attribute) is not None]
    assert len(names) == len(set(names))


def test_method_and_path_pairs_are_unique():
    pairs = [(op.method, op.path) for op in OPERATIONS]
    assert len(pairs) == len(set(pairs))


def test_page_routes_do_not_collide_with_operations():
    assert not {(op.method, op.path) for op in OPERATIONS} & set(PAGE_ROUTES)


def test_views_are_read_through_the_generic_route():
    view = by_name("get_view")
    assert (view.method, view.path) == ("GET", "/results/{uuid}/views/{name}")
    assert view.scope == "agent"
    assert not any("series" in op.path for op in OPERATIONS)


def test_advance_is_an_agent_operation_with_a_command_but_no_tool():
    advance = by_name("advance")
    assert (advance.scope, advance.method, advance.path) == (
        "agent",
        "POST",
        "/plans/{plan_id}/advance",
    )
    assert advance.mcp_name is None
    assert advance.cli_name == "advance"


def test_events_are_agent_reads_with_tools_and_one_command():
    assert by_name("plan_events").path == "/plans/{plan_id}/events"
    assert by_name("events").path == "/events"
    for name in ("plan_events", "events"):
        op = by_name(name)
        assert (op.scope, op.method, op.mcp_name) == ("agent", "GET", name)
    assert by_name("events").cli_name == "events"
    assert by_name("plan_events").cli_name is None


def test_by_name_rejects_unknown_operations():
    with pytest.raises(KeyError):
        by_name("get_series")
