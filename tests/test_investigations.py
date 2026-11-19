"""Investigations, `what_changed` and `capabilities` through the AiidaTasks facade (no broker)."""

from __future__ import annotations

import pytest
from aiida import orm
from stubs import INVESTIGATION, NoopTask, build_harness, close_harness, make_settings

from aiida_tasks import investigations
from aiida_tasks.models import (
    EVENTS_MAX_LIMIT,
    InvestigationSpec,
    InvestigationUpdate,
    PlanSpec,
    SessionStart,
    StepSpec,
    TaskError,
)

NOOP = StepSpec(task_id="stub.noop.v1", version=1)


@pytest.fixture
def harness(aiida_profile_clean, tmp_path):
    made = build_harness(tmp_path, [NoopTask])
    yield made
    close_harness(made)


def _codes(error: TaskError) -> set[str]:
    return {issue.code for issue in error.issues}


def _group_extras(harness, slug: str) -> dict:
    return harness.run(lambda: orm.load_group(label=f"investigation/{slug}").base.extras.all)


def _propose(harness, investigation: str):
    return harness.api.propose_run(PlanSpec(steps=[NOOP], investigation=investigation))


def test_create_makes_a_group_with_the_extras(harness):
    created = harness.api.create_investigation(InvestigationSpec(slug="alpha", goal="find x"))
    assert (created.slug, created.goal, created.status) == ("alpha", "find x", "active")
    assert created.workspace == "test-workspace"
    assert created.created_by_session is None
    extras = _group_extras(harness, "alpha")
    assert extras["goal"] == "find x"
    assert extras["status"] == "active"
    assert extras["workspace"] == "test-workspace"
    assert extras["created_by_session"] is None
    assert extras["created"] == created.created
    group = harness.run(lambda: orm.load_group(label="investigation/alpha"))
    assert (group.uuid, group.pk) == (created.uuid, created.pk)


def test_add_members_adds_only_the_nodes_that_are_not_members_yet(harness, monkeypatch):
    harness.api.create_investigation(InvestigationSpec(slug="beta"))
    calls = []
    real = orm.Group.add_nodes

    def spy(self, nodes, *args, **kwargs):
        calls.append(len(nodes))
        return real(self, nodes, *args, **kwargs)

    def go():
        group = orm.load_group(label="investigation/beta")
        first, second = orm.Int(1).store(), orm.Int(2).store()
        monkeypatch.setattr(orm.Group, "add_nodes", spy)
        investigations.add_members(group, [first])
        investigations.add_members(group, [first])
        investigations.add_members(group, [first, second])
        return {n.pk for n in group.nodes} == {first.pk, second.pk}

    assert harness.run(go)
    assert calls == [1, 1]


def test_creating_an_existing_slug_is_a_409(harness):
    harness.api.create_investigation(InvestigationSpec(slug="alpha"))
    with pytest.raises(TaskError) as caught:
        harness.api.create_investigation(InvestigationSpec(slug="alpha", goal="again"))
    assert caught.value.status == 409
    assert _codes(caught.value) == {"investigation_exists"}
    assert harness.api.get_investigation("alpha").goal == ""


def test_create_with_a_session_records_it_and_checks_it_first(harness):
    session = harness.api.session_start(SessionStart(investigation=INVESTIGATION, harness="h"))
    created = harness.api.create_investigation(
        InvestigationSpec(slug="beta", session_id=session.session_id)
    )
    assert created.created_by_session == session.session_id
    with pytest.raises(TaskError) as caught:
        harness.api.create_investigation(InvestigationSpec(slug="gamma", session_id="nope"))
    assert caught.value.status == 404
    assert [i.slug for i in harness.api.list_investigations()].count("gamma") == 0


def test_list_and_get(harness):
    harness.api.create_investigation(InvestigationSpec(slug="alpha"))
    harness.api.create_investigation(InvestigationSpec(slug="beta", goal="b"))
    slugs = [item.slug for item in harness.api.list_investigations()]
    assert slugs == [INVESTIGATION, "alpha", "beta"]
    assert harness.api.get_investigation("beta").goal == "b"


def test_an_unknown_investigation_is_a_404(harness):
    for call in (
        lambda: harness.api.get_investigation("missing"),
        lambda: harness.api.update_investigation("missing", InvestigationUpdate(goal="x")),
        lambda: harness.api.what_changed("missing"),
    ):
        with pytest.raises(TaskError) as caught:
            call()
        assert caught.value.status == 404
        assert _codes(caught.value) == {"unknown_investigation"}


def test_update_changes_goal_and_status_and_records_what_changed(harness):
    harness.api.create_investigation(InvestigationSpec(slug="alpha", goal="old"))
    updated = harness.api.update_investigation(
        "alpha", InvestigationUpdate(goal="new", status="paused")
    )
    assert (updated.goal, updated.status) == ("new", "paused")
    assert _group_extras(harness, "alpha")["status"] == "paused"
    events = harness.api.what_changed("alpha").events
    assert [e.kind for e in events] == ["investigation_created", "investigation_updated"]
    assert events[1].detail["changes"] == {
        "goal": {"from": "old", "to": "new"},
        "status": {"from": "active", "to": "paused"},
    }
    assert events[0].detail["slug"] == "alpha"
    assert events[0].detail["goal"] == "old"
    assert all(e.plan_id is None and e.investigation == "alpha" for e in events)


def test_an_update_that_changes_nothing_records_no_event(harness):
    harness.api.create_investigation(InvestigationSpec(slug="alpha", goal="same"))
    harness.api.update_investigation("alpha", InvestigationUpdate(goal="same", status="active"))
    harness.api.update_investigation("alpha", InvestigationUpdate())
    assert [e.kind for e in harness.api.what_changed("alpha").events] == ["investigation_created"]


def test_update_by_a_session_of_another_investigation_is_a_409(harness):
    harness.api.create_investigation(InvestigationSpec(slug="alpha"))
    session = harness.api.session_start(SessionStart(investigation=INVESTIGATION, harness="h"))
    with pytest.raises(TaskError) as caught:
        harness.api.update_investigation(
            "alpha", InvestigationUpdate(status="done", session_id=session.session_id)
        )
    assert caught.value.status == 409
    assert harness.api.get_investigation("alpha").status == "active"


def test_what_changed_returns_plan_and_investigation_events_in_order(harness):
    harness.api.create_investigation(InvestigationSpec(slug="alpha"))
    plan = _propose(harness, "alpha")
    harness.api.update_investigation("alpha", InvestigationUpdate(status="done"))
    page = harness.api.what_changed("alpha")
    assert page.investigation == "alpha"
    assert [e.kind for e in page.events] == [
        "investigation_created",
        "proposed",
        "investigation_updated",
    ]
    assert [e.seq for e in page.events] == sorted(e.seq for e in page.events)
    assert page.events[1].plan_id == plan.plan_id
    assert page.next_after == page.events[-1].seq


def test_what_changed_is_isolated_between_investigations(harness):
    harness.api.create_investigation(InvestigationSpec(slug="alpha"))
    harness.api.create_investigation(InvestigationSpec(slug="beta"))
    mine = _propose(harness, "alpha")
    theirs = _propose(harness, "beta")
    alpha = harness.api.what_changed("alpha").events
    beta = harness.api.what_changed("beta").events
    assert {e.plan_id for e in alpha if e.plan_id} == {mine.plan_id}
    assert {e.plan_id for e in beta if e.plan_id} == {theirs.plan_id}
    assert all(e.investigation == "alpha" for e in alpha)
    assert {e.seq for e in alpha}.isdisjoint({e.seq for e in beta})
    default = harness.api.what_changed(INVESTIGATION).events
    assert not any(e.investigation == "alpha" for e in default)


def test_what_changed_pages_with_the_cursor_and_ends_empty(harness):
    harness.api.create_investigation(InvestigationSpec(slug="alpha"))
    for _ in range(3):
        _propose(harness, "alpha")
    everything = harness.api.what_changed("alpha").events
    assert len(everything) == 4

    seen, cursor = [], 0
    while True:
        page = harness.api.what_changed("alpha", after_seq=cursor, limit=3)
        if not page.events:
            assert page.next_after == cursor
            break
        assert len(page.events) <= 3
        seen.extend(page.events)
        cursor = page.next_after
    assert [e.seq for e in seen] == [e.seq for e in everything]

    later = harness.api.what_changed("alpha", after_seq=everything[1].seq)
    assert [e.seq for e in later.events] == [e.seq for e in everything[2:]]
    _propose(harness, "alpha")
    fresh = harness.api.what_changed("alpha", after_seq=everything[-1].seq)
    assert [e.kind for e in fresh.events] == ["proposed"]


@pytest.mark.parametrize(
    ("after_seq", "limit", "code"),
    [
        (-1, 10, "invalid_cursor"),
        (0, 0, "invalid_limit"),
        (0, EVENTS_MAX_LIMIT + 1, "invalid_limit"),
    ],
)
def test_what_changed_validates_cursor_and_limit(harness, after_seq, limit, code):
    with pytest.raises(TaskError) as caught:
        harness.api.what_changed(INVESTIGATION, after_seq=after_seq, limit=limit)
    assert caught.value.status == 422
    assert _codes(caught.value) == {code}


def test_propose_needs_an_existing_investigation(harness):
    with pytest.raises(TaskError) as caught:
        _propose(harness, "missing")
    assert caught.value.status == 422
    issue = caught.value.issues[0]
    assert (issue.code, issue.field) == ("unknown_investigation", "investigation")
    assert harness.plans.list() == []


def test_capabilities_in_locked_mode_lists_every_transport_as_plan(
    aiida_profile_clean, aiida_localhost, tmp_path
):
    targets = {
        "local": {"computer": aiida_localhost.label},
        "gone": {"computer": "no-such-computer"},
    }
    harness = build_harness(tmp_path, [NoopTask], settings_overrides={"targets": targets})
    try:
        caps = harness.api.capabilities()
    finally:
        close_harness(harness)
    assert caps.workspace == "test-workspace"
    assert caps.policy_mode == "locked"
    assert caps.actions == ["propose_registered_tasks"]
    assert caps.approval == {"*": "plan", "core.local": "plan"}
    assert caps.limits == harness.policy.describe()


def test_capabilities_reports_the_enforced_plan_rule_for_every_transport(
    aiida_profile_clean, aiida_localhost, tmp_path
):
    harness = build_harness(
        tmp_path,
        [NoopTask],
        settings_overrides={
            "targets": {
                "local": {"computer": aiida_localhost.label},
                "remote": {"computer": "scarf"},
            },
        },
    )
    try:
        caps = harness.api.capabilities()
    finally:
        close_harness(harness)
    assert caps.approval == {"*": "plan", "core.local": "plan", "core.ssh": "plan"}


def test_open_mode_cannot_be_configured_yet(tmp_path):
    with pytest.raises(ValueError, match="later phase"):
        make_settings(tmp_path, policy_mode="open")
