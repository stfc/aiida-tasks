"""Wire models for investigations, sessions and the provenance fields on plans."""

import pytest
from pydantic import ValidationError

from aiida_tasks.models import (
    EVENT_KINDS,
    PAUSE_CODES,
    Investigation,
    InvestigationSpec,
    PlanEvent,
    PlanSpec,
    SessionStart,
    StepSpec,
)

STEP = StepSpec(task_id="mlip.md.v1", version=1)


@pytest.mark.parametrize("slug", ["a", "si-study", "run_1.2", "0abc", "a" * 64])
def test_valid_slugs(slug):
    assert PlanSpec(steps=[STEP], investigation=slug).investigation == slug
    assert InvestigationSpec(slug=slug).goal == ""


@pytest.mark.parametrize("slug", ["", "-a", ".a", "_a", "A", "has space", "a/b", "a" * 65])
def test_invalid_slugs(slug):
    with pytest.raises(ValidationError):
        PlanSpec(steps=[STEP], investigation=slug)
    with pytest.raises(ValidationError):
        InvestigationSpec(slug=slug)


def test_a_plan_needs_an_investigation():
    with pytest.raises(ValidationError, match="investigation"):
        PlanSpec(steps=[STEP])


def test_step_note_is_optional():
    assert StepSpec(task_id="t", version=1).note is None
    assert StepSpec(task_id="t", version=1, note="why").note == "why"


def test_new_event_kinds_and_pause_code():
    for kind in (
        "investigation_created",
        "investigation_updated",
        "session_started",
        "session_ended",
    ):
        assert kind in EVENT_KINDS
    assert "differs" in PAUSE_CODES


def test_an_event_may_have_no_plan():
    event = PlanEvent(
        seq=1, kind="session_started", at="2026-11-19T00:00:00+00:00", investigation="inv-a"
    )
    assert event.plan_id is None


def test_session_start_defaults_and_investigation_status_values():
    start = SessionStart(investigation="inv-a", harness="opencode")
    assert (start.harness_version, start.model, start.skills, start.mcp) == ("", "", {}, {})
    base = dict(slug="s", uuid="u", pk=1, goal="", workspace="w", created="t")
    assert Investigation(status="paused", **base).created_by_session is None
    with pytest.raises(ValidationError):
        Investigation(status="archived", **base)
