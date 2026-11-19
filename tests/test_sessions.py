"""Sessions: start and end, `last_seen`, stored transcripts, and the idle timeout in reconcile."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
from aiida import orm
from stubs import INVESTIGATION, NoopTask, build_harness, close_harness

from aiida_tasks import sessions, transcripts
from aiida_tasks.auth import generate_token, hash_token
from aiida_tasks.models import (
    TRANSCRIPT_MAX_LENGTH,
    InvestigationSpec,
    InvestigationUpdate,
    PlanSpec,
    SessionStart,
    StepSpec,
    TaskError,
)

NOOP = StepSpec(task_id="stub.noop.v1", version=1)
START = SessionStart(
    investigation=INVESTIGATION,
    harness="opencode",
    harness_version="1.2",
    model="some-model",
    skills={"aiida-tasks": "0.3"},
    mcp={"aiida-tasks": "0.1"},
    goal="relax things",
)


@pytest.fixture
def harness(aiida_profile_clean, tmp_path):
    made = build_harness(
        tmp_path, [NoopTask], settings_overrides={"session_idle_timeout": 3600}
    )
    yield made
    close_harness(made)


def _codes(error: TaskError) -> set[str]:
    return {issue.code for issue in error.issues}


def _node(harness, session_id: str):
    return harness.run(lambda: orm.load_node(session_id))


def _read(harness, uuid: str, read):
    """Read a node on the worker thread; AiiDA nodes are not usable on another one."""
    return harness.run(lambda: read(orm.load_node(uuid)))


def _extras(harness, session_id: str) -> dict:
    return harness.run(lambda: orm.load_node(session_id).base.extras.all)


def _set_extras(harness, session_id: str, **values) -> None:
    harness.run(lambda: orm.load_node(session_id).base.extras.set_many(values))


def _members(harness, slug: str = INVESTIGATION) -> set[str]:
    group = f"investigation/{slug}"
    return harness.run(lambda: {n.uuid for n in orm.load_group(label=group).nodes})


def _propose(harness, session_id: str | None, investigation: str = INVESTIGATION):
    spec = PlanSpec(steps=[NOOP], investigation=investigation, session_id=session_id)
    return harness.api.propose_run(spec)


def _start(harness, **overrides):
    return harness.api.session_start(START.model_copy(update=overrides))


def test_start_stores_an_immutable_dict_in_the_investigation_group(harness):
    session = harness.api.session_start(START)
    kind, stored, facts, uuid = _read(
        harness,
        session.session_id,
        lambda n: (type(n), n.is_stored, n.get_dict(), n.uuid),
    )
    assert kind is orm.Dict
    assert stored
    assert facts["harness"] == "opencode"
    assert facts["harness_version"] == "1.2"
    assert facts["model"] == "some-model"
    assert facts["skills"] == {"aiida-tasks": "0.3"}
    assert facts["mcp"] == {"aiida-tasks": "0.1"}
    assert facts["goal"] == "relax things"
    assert facts["workspace"] == "test-workspace"
    assert facts["investigation"] == INVESTIGATION
    assert facts["started_at"] == session.started_at
    assert session.session_id == uuid
    assert session.session_id in _members(harness)
    assert (session.state, session.last_seen) == ("open", session.started_at)


def test_start_sets_the_marker_and_state_extras(harness):
    session = harness.api.session_start(START)
    extras = _extras(harness, session.session_id)
    assert extras["aiida_tasks_kind"] == "session"
    assert extras["investigation"] == INVESTIGATION
    assert extras["state"] == "open"
    assert extras["last_seen"] == session.started_at
    assert "ended_at" not in extras


def test_the_stored_facts_cannot_be_modified(harness):
    session = harness.api.session_start(START)

    def modify() -> None:
        orm.load_node(session.session_id).set_dict({"harness": "other"})

    with pytest.raises(Exception, match="stored"):
        harness.run(modify)


def test_start_needs_an_existing_investigation(harness):
    with pytest.raises(TaskError) as caught:
        _start(harness, investigation="missing")
    assert caught.value.status == 404
    assert _codes(caught.value) == {"unknown_investigation"}


def test_start_refuses_names_with_a_dot(harness):
    with pytest.raises(TaskError) as caught:
        _start(harness, skills={"a.b": "1"})
    assert caught.value.status == 422
    assert caught.value.issues[0].field == "skills"


def test_start_records_an_event(harness):
    session = harness.api.session_start(START)
    event = harness.api.what_changed(INVESTIGATION).events[-1]
    assert event.kind == "session_started"
    assert event.plan_id is None
    assert event.detail["session_id"] == session.session_id


def _wait_for_later_timestamp() -> None:
    time.sleep(0.002)


def test_every_call_with_a_session_id_updates_last_seen(harness):
    session = harness.api.session_start(START)
    sid = session.session_id
    seen = [_extras(harness, sid)["last_seen"]]

    def advanced() -> bool:
        seen.append(_extras(harness, sid)["last_seen"])
        return seen[-1] > seen[-2]

    _wait_for_later_timestamp()
    _propose(harness, sid)
    assert advanced()
    _wait_for_later_timestamp()
    harness.api.create_investigation(InvestigationSpec(slug="other", session_id=sid))
    assert advanced()
    _wait_for_later_timestamp()
    harness.api.update_investigation(
        INVESTIGATION, InvestigationUpdate(goal="g", session_id=sid)
    )
    assert advanced()
    _wait_for_later_timestamp()
    harness.api.session_end(sid)
    assert advanced()


def test_a_call_without_a_session_id_leaves_last_seen_alone(harness):
    session = harness.api.session_start(START)
    _propose(harness, None)
    harness.api.update_investigation(INVESTIGATION, InvestigationUpdate(goal="g"))
    assert _extras(harness, session.session_id)["last_seen"] == session.started_at


def test_end_marks_the_session_ended_and_records_an_event(harness):
    session = harness.api.session_start(START)
    ended = harness.api.session_end(session.session_id)
    assert (ended.state, ended.ended_by) == ("ended", "client")
    assert ended.ended_at is not None
    assert ended.transcript_uuid is None
    extras = _extras(harness, session.session_id)
    assert (extras["state"], extras["ended_by"]) == ("ended", "client")
    event = harness.api.what_changed(INVESTIGATION).events[-1]
    assert event.kind == "session_ended"
    assert event.detail == {
        "session_id": session.session_id,
        "ended_by": "client",
        "transcript": None,
    }


def test_end_with_a_jsonl_transcript_stores_a_redacted_file_in_the_group(harness):
    harness.settings.agent_token_file.write_text("agent-token-value-xyz\n")
    session = harness.api.session_start(START)
    transcript = (
        json.dumps({"role": "user", "content": "use token agent-token-value-xyz"})
        + "\n"
        + json.dumps({"role": "tool", "tool": "bash", "content": "l\n" * 50_000})
        + "\n"
    )
    ended = harness.api.session_end(session.session_id, transcript)

    kind, filename, text, extras = _read(
        harness,
        ended.transcript_uuid,
        lambda n: (type(n), n.filename, n.get_content(), n.base.extras.all),
    )
    assert kind is orm.SinglefileData
    assert filename == "transcript.jsonl"
    assert "agent-token-value-xyz" not in text
    assert "[REDACTED:AGENT_TOKEN]" in text
    assert "[truncated, 100000 bytes]" in text
    assert extras["session"] == session.session_id
    assert extras["investigation"] == INVESTIGATION
    assert extras["aiida_tasks_kind"] == "transcript"
    assert ended.transcript_uuid in _members(harness)
    assert _extras(harness, session.session_id)["transcript"] == ended.transcript_uuid
    event = harness.api.what_changed(INVESTIGATION).events[-1]
    assert event.detail["transcript"] == ended.transcript_uuid


def test_the_approver_token_is_redacted_from_a_stored_transcript(aiida_profile_clean, tmp_path):
    token = generate_token()
    made = build_harness(
        tmp_path,
        [NoopTask],
        settings_overrides={"approver_token_sha256": hash_token(token)},
    )
    try:
        session = made.api.session_start(START)
        text = json.dumps({"role": "user", "content": f"the approver token is {token}"}) + "\n"
        ended = made.api.session_end(session.session_id, text)
        stored = _read(made, ended.transcript_uuid, lambda n: n.get_content())
    finally:
        close_harness(made)
    assert token not in stored
    assert "[REDACTED:APPROVER_TOKEN]" in stored


def test_redaction_runs_off_the_worker_and_storage_on_it(harness, monkeypatch):
    threads = {}
    for name in ("check_size", "known_secrets", "redact", "store"):
        original = getattr(transcripts, name)

        def spy(*args, _name=name, _original=original, **kwargs):
            threads[_name] = threading.current_thread().name
            return _original(*args, **kwargs)

        monkeypatch.setattr(transcripts, name, spy)
    session = harness.api.session_start(START)
    harness.api.session_end(session.session_id, '{"role": "user", "content": "hi"}\n')
    assert threads["store"] == "aiida-worker"
    for name in ("check_size", "known_secrets", "redact"):
        assert threads[name] != "aiida-worker"


def test_a_transcript_with_invalid_surrogates_is_stored(harness):
    session = harness.api.session_start(START)
    text = '{"role": "user", "content": "bad \\ud800 pair"}\nraw \ud800 line\n'
    ended = harness.api.session_end(session.session_id, text)
    stored = _read(harness, ended.transcript_uuid, lambda n: n.get_content())
    assert "bad ? pair" in stored and "raw ? line" in stored


def test_an_oversized_transcript_is_refused_and_the_session_stays_open(harness):
    session = harness.api.session_start(START)
    with pytest.raises(TaskError) as caught:
        harness.api.session_end(session.session_id, "x" * (TRANSCRIPT_MAX_LENGTH + 1))
    assert (caught.value.status, _codes(caught.value)) == (422, {"transcript_too_large"})
    assert _extras(harness, session.session_id)["state"] == "open"


def test_end_with_a_plain_text_transcript_stores_a_txt_file(harness):
    session = harness.api.session_start(START)
    ended = harness.api.session_end(session.session_id, "just some notes\n")
    filename, text = _read(
        harness, ended.transcript_uuid, lambda n: (n.filename, n.get_content())
    )
    assert filename == "transcript.txt"
    assert text == "just some notes\n"


def test_ending_an_ended_session_is_a_409(harness):
    session = harness.api.session_start(START)
    harness.api.session_end(session.session_id)
    with pytest.raises(TaskError) as caught:
        harness.api.session_end(session.session_id, "late transcript")
    assert caught.value.status == 409
    assert _codes(caught.value) == {"session_ended"}
    assert "transcript" not in _extras(harness, session.session_id)


@pytest.mark.parametrize("bad", ["nope", "1", "00000000-0000-0000-0000-000000000000"])
def test_ending_an_unknown_session_is_a_404(harness, bad):
    with pytest.raises(TaskError) as caught:
        harness.api.session_end(bad)
    assert caught.value.status == 404
    assert _codes(caught.value) == {"unknown_session"}


def test_a_node_that_is_not_a_session_is_not_one(harness):
    other = harness.run(lambda: orm.Dict({"a": 1}).store().uuid)
    with pytest.raises(TaskError) as caught:
        harness.api.session_end(other)
    assert _codes(caught.value) == {"unknown_session"}


def test_propose_with_an_open_session_records_it_on_the_plan(harness):
    session = harness.api.session_start(START)
    proposal = _propose(harness, session.session_id)
    assert proposal.session_id == session.session_id
    assert harness.plans.get(proposal.plan_id).session_id == session.session_id


def test_propose_refuses_unknown_ended_and_foreign_sessions_as_422(harness):
    harness.api.create_investigation(InvestigationSpec(slug="other"))
    foreign = harness.api.session_start(START.model_copy(update={"investigation": "other"}))
    ended = harness.api.session_start(START)
    harness.api.session_end(ended.session_id)
    cases = {
        "unknown": ("unknown_session", "00000000-0000-0000-0000-000000000000"),
        "ended": ("session_ended", ended.session_id),
        "foreign": ("session_wrong_investigation", foreign.session_id),
    }
    for code, session_id in cases.values():
        with pytest.raises(TaskError) as caught:
            _propose(harness, session_id)
        assert caught.value.status == 422
        assert code in _codes(caught.value)
        assert caught.value.issues[0].field == "session_id" or len(caught.value.issues) > 1
    assert harness.plans.list() == []
    assert _extras(harness, foreign.session_id)["last_seen"] == foreign.started_at


def test_a_refused_propose_does_not_touch_last_seen(harness):
    session = harness.api.session_start(START)
    with pytest.raises(TaskError):
        _propose(harness, session.session_id, investigation="missing")
    assert _extras(harness, session.session_id)["last_seen"] == session.started_at


def _ago(seconds: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()


def test_reconcile_closes_sessions_idle_longer_than_the_timeout(harness):
    idle = harness.api.session_start(START)
    busy = harness.api.session_start(START)
    _set_extras(harness, idle.session_id, last_seen=_ago(7200))
    _set_extras(harness, busy.session_id, last_seen=_ago(60))

    summary = harness.api.reconcile()

    assert summary["sessions_closed"] == [idle.session_id]
    extras = _extras(harness, idle.session_id)
    assert (extras["state"], extras["ended_by"]) == ("ended", "timeout")
    assert extras["ended_at"]
    assert _extras(harness, busy.session_id)["state"] == "open"
    event = harness.api.what_changed(INVESTIGATION).events[-1]
    assert event.kind == "session_ended"
    assert event.detail["ended_by"] == "timeout"
    assert event.detail["session_id"] == idle.session_id
    assert event.investigation == INVESTIGATION

    assert harness.api.reconcile()["sessions_closed"] == []
    with pytest.raises(TaskError):
        _propose(harness, idle.session_id)


def test_the_idle_clock_falls_back_to_started_at(harness):
    session = harness.api.session_start(START)
    harness.run(lambda: _node(harness, session.session_id).base.extras.delete("last_seen"))
    started = datetime.fromisoformat(session.started_at)

    def idle_at(at: datetime) -> list[str]:
        return harness.run(lambda: [n.uuid for n in sessions.idle(3600, at)])

    assert idle_at(started + timedelta(seconds=3000)) == []
    assert idle_at(started + timedelta(seconds=4000)) == [session.session_id]


def test_an_ended_session_is_not_closed_again_by_the_sweep(harness):
    session = harness.api.session_start(START)
    harness.api.session_end(session.session_id)
    _set_extras(harness, session.session_id, last_seen=_ago(7200))
    assert harness.api.reconcile()["sessions_closed"] == []
    assert _extras(harness, session.session_id)["ended_by"] == "client"


def _time_out(harness, session_id: str) -> None:
    _set_extras(harness, session_id, last_seen=_ago(7200))
    assert harness.api.reconcile()["sessions_closed"] == [session_id]


def test_a_timed_out_session_can_still_receive_its_transcript_once(harness):
    session = harness.api.session_start(START)
    _time_out(harness, session.session_id)
    before = _extras(harness, session.session_id)

    ended = harness.api.session_end(session.session_id, "notes after the timeout\n")

    assert ended.transcript_uuid is not None
    assert (ended.state, ended.ended_by) == ("ended", "timeout")
    extras = _extras(harness, session.session_id)
    assert extras["transcript"] == ended.transcript_uuid
    assert (extras["ended_at"], extras["last_seen"]) == (before["ended_at"], before["last_seen"])
    assert ended.transcript_uuid in _members(harness)
    event = harness.api.what_changed(INVESTIGATION).events[-1]
    assert event.kind == "session_ended"
    assert event.detail == {
        "session_id": session.session_id,
        "ended_by": "timeout",
        "transcript": ended.transcript_uuid,
    }

    with pytest.raises(TaskError) as again:
        harness.api.session_end(session.session_id, "a second transcript")
    assert (again.value.status, _codes(again.value)) == (409, {"session_ended"})
    assert _extras(harness, session.session_id)["transcript"] == ended.transcript_uuid


def test_a_timed_out_session_without_a_transcript_stays_a_409(harness):
    session = harness.api.session_start(START)
    _time_out(harness, session.session_id)
    with pytest.raises(TaskError) as caught:
        harness.api.session_end(session.session_id)
    assert (caught.value.status, _codes(caught.value)) == (409, {"session_ended"})
    assert "transcript" not in _extras(harness, session.session_id)


def test_a_client_ended_session_cannot_receive_a_late_transcript(harness):
    session = harness.api.session_start(START)
    harness.api.session_end(session.session_id)
    with pytest.raises(TaskError) as caught:
        harness.api.session_end(session.session_id, "late")
    assert caught.value.status == 409


def test_what_changed_with_a_session_id_keeps_the_session_alive(harness):
    session = harness.api.session_start(START)
    _set_extras(harness, session.session_id, last_seen=_ago(7200))
    old = _extras(harness, session.session_id)["last_seen"]

    harness.api.what_changed(INVESTIGATION, session_id=session.session_id)

    assert _extras(harness, session.session_id)["last_seen"] > old
    assert harness.api.reconcile()["sessions_closed"] == []
    assert _extras(harness, session.session_id)["state"] == "open"


def test_what_changed_without_a_session_id_leaves_last_seen_alone(harness):
    session = harness.api.session_start(START)
    harness.api.what_changed(INVESTIGATION)
    assert _extras(harness, session.session_id)["last_seen"] == session.started_at


def test_what_changed_refuses_a_session_of_another_investigation_or_an_unknown_one(harness):
    harness.api.create_investigation(InvestigationSpec(slug="other"))
    foreign = harness.api.session_start(START.model_copy(update={"investigation": "other"}))
    ended_foreign = harness.api.session_start(START.model_copy(update={"investigation": "other"}))
    harness.api.session_end(ended_foreign.session_id)
    for session_id, code in (
        (foreign.session_id, "session_wrong_investigation"),
        (ended_foreign.session_id, "session_wrong_investigation"),
        ("00000000-0000-0000-0000-000000000000", "unknown_session"),
    ):
        with pytest.raises(TaskError) as caught:
            harness.api.what_changed(INVESTIGATION, session_id=session_id)
        assert _codes(caught.value) == {code}
    assert _extras(harness, foreign.session_id)["last_seen"] == foreign.started_at


def test_what_changed_for_a_timed_out_session_returns_the_events_and_touches_nothing(harness):
    session = harness.api.session_start(START)
    _set_extras(harness, session.session_id, last_seen=_ago(7200))
    harness.api.reconcile()
    before = _extras(harness, session.session_id)
    assert before["state"] == "ended" and before["ended_by"] == "timeout"

    changes = harness.api.what_changed(INVESTIGATION, session_id=session.session_id)

    kinds = [e.kind for e in changes.events]
    assert "session_started" in kinds and kinds[-1] == "session_ended"
    assert _extras(harness, session.session_id) == before


def test_what_changed_for_a_client_ended_session_also_returns_the_events(harness):
    session = harness.api.session_start(START)
    harness.api.session_end(session.session_id)
    before = _extras(harness, session.session_id)
    changes = harness.api.what_changed(INVESTIGATION, session_id=session.session_id)
    assert changes.events
    assert _extras(harness, session.session_id) == before
