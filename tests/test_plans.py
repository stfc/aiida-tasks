import threading
from dataclasses import fields

import pytest

from aiida_tasks.plans import PlanRecord, PlanStore, new_plan_id


@pytest.fixture
def store(tmp_path):
    return PlanStore(tmp_path / "plans.sqlite")


def _full_record(plan_id: str = "plan_000000000001") -> PlanRecord:
    return PlanRecord(
        plan_id=plan_id,
        state="paused",
        created="2026-11-05T10:00:00.000001+00:00",
        correlation_id="corr-1",
        spec={
            "steps": [
                {"task_id": "mlip.md.v1", "version": 1, "inputs": {"n": 3}, "target": "local"},
                {"task_id": "exafs.ensemble.v1", "version": 2, "inputs": {"k": [1.5, None]}},
            ],
            "correlation_id": "corr-1",
            "supersedes": "plan_0000000000ff",
        },
        resolved=[{"index": 0, "task_id": "mlip.md.v1", "version": 1, "fingerprint": "f0"}],
        structures={
            "0": {
                "source": {"mp_id": "mp-13"},
                "summary": {"natoms": 8, "cell": None, "derivation": None},
                "node_uuid": "node-1",
            }
        },
        taskset_hash="abc123",
        step_refs=["uuid-1", None],
        approved_at="2026-11-05T10:01:00.000000+00:00",
        approved_flags_overridden=[{"step": 0, "flag": "n_frames_ok"}],
        stop_requested=True,
        pause_reason="flag n_frames_ok is false",
        pause_code="flags",
        superseded_by="plan_0000000000aa",
        supersedes="plan_0000000000ff",
        observed={"state": "paused", "steps": ["finished", "created"], "delayed": False},
    )


def test_new_plan_id_format():
    plan_id = new_plan_id()
    assert plan_id.startswith("plan_")
    assert len(plan_id) == len("plan_") + 12
    int(plan_id[len("plan_") :], 16)


def test_create_get_update(store):
    plan = PlanRecord(spec={"steps": []}, taskset_hash="h")
    store.create(plan)
    got = store.get(plan.plan_id)
    assert got == plan
    assert got.state == "awaiting_approval"

    store.update(plan.plan_id, state="running", approved_at="2026-11-05T10:00:00+00:00")
    got = store.get(plan.plan_id)
    assert got.state == "running"
    assert got.approved_at == "2026-11-05T10:00:00+00:00"
    assert got.spec == {"steps": []}


def test_get_missing_returns_none(store):
    assert store.get("plan_missing00") is None


def test_duplicate_create_rejected(store):
    plan = PlanRecord()
    store.create(plan)
    with pytest.raises(ValueError):
        store.create(plan)


def test_unknown_state_rejected(store):
    with pytest.raises(ValueError):
        store.create(PlanRecord(state="bogus"))
    store.create(PlanRecord(plan_id="plan_aaaaaaaaaaaa"))
    with pytest.raises(ValueError):
        store.update("plan_aaaaaaaaaaaa", state="bogus")


def test_update_rejects_unknown_field_and_plan_id(store):
    store.create(PlanRecord(plan_id="plan_aaaaaaaaaaaa"))
    with pytest.raises(ValueError):
        store.update("plan_aaaaaaaaaaaa", nonsense=1)
    with pytest.raises(ValueError):
        store.update("plan_aaaaaaaaaaaa", plan_id="plan_bbbbbbbbbbbb")


def test_update_missing_plan_raises(store):
    with pytest.raises(KeyError):
        store.update("plan_missing00", state="stopped")


def test_json_round_trip_every_field(store):
    original = _full_record()
    store.create(original)
    got = store.get(original.plan_id)
    for f in fields(PlanRecord):
        assert getattr(got, f.name) == getattr(original, f.name), f.name
    assert got == original


def test_store_persists_across_instances(tmp_path):
    path = tmp_path / "plans.sqlite"
    PlanStore(path).create(_full_record())
    assert PlanStore(path).get("plan_000000000001") == _full_record()


def test_list_filters(store):
    store.create(
        PlanRecord(
            plan_id="plan_000000000001",
            state="running",
            created="2026-01-01T00:00:00+00:00",
            spec={"steps": [{"task_id": "mlip.md.v1"}]},
        )
    )
    store.create(
        PlanRecord(
            plan_id="plan_000000000002",
            state="finished",
            created="2026-02-01T00:00:00+00:00",
            spec={"steps": [{"task_id": "mlip.md.v1"}, {"task_id": "exafs.ensemble.v1"}]},
        )
    )
    store.create(
        PlanRecord(
            plan_id="plan_000000000003",
            state="paused",
            created="2026-03-01T00:00:00+00:00",
            spec={"steps": [{"task_id": "exafs.ensemble.v1"}]},
        )
    )

    def ids(plans):
        return [p.plan_id for p in plans]

    assert ids(store.list()) == [
        "plan_000000000001",
        "plan_000000000002",
        "plan_000000000003",
    ]
    assert ids(store.list(states=["running", "paused"])) == [
        "plan_000000000001",
        "plan_000000000003",
    ]
    assert ids(store.list(states=[])) == []
    assert ids(store.list(task_id="exafs.ensemble.v1")) == [
        "plan_000000000002",
        "plan_000000000003",
    ]
    assert ids(store.list(task_id="mlip.md.v1", states=["finished"])) == ["plan_000000000002"]
    assert ids(store.list(since="2026-02-01T00:00:00+00:00")) == [
        "plan_000000000002",
        "plan_000000000003",
    ]
    assert ids(store.list(newest_first=True)) == [
        "plan_000000000003",
        "plan_000000000002",
        "plan_000000000001",
    ]


def test_list_filters_by_investigation(store):
    store.create(
        PlanRecord(
            plan_id="plan_000000000001",
            investigation="inv-a",
            created="2026-01-01T00:00:00+00:00",
        )
    )
    store.create(
        PlanRecord(
            plan_id="plan_000000000002",
            investigation="inv-b",
            created="2026-02-01T00:00:00+00:00",
        )
    )
    assert [p.plan_id for p in store.list(investigation="inv-a")] == ["plan_000000000001"]
    assert [p.plan_id for p in store.list(investigation="inv-none")] == []


def test_events_in_order_and_per_plan(store):
    store.create(PlanRecord(plan_id="plan_aaaaaaaaaaaa"))
    store.create(PlanRecord(plan_id="plan_bbbbbbbbbbbb"))
    store.add_event("plan_aaaaaaaaaaaa", "approved", {"by": "approver"})
    store.add_event("plan_bbbbbbbbbbbb", "proposed", {})
    store.add_event("plan_aaaaaaaaaaaa", "submitted", {"step": 0, "pk": 12})

    events = store.events("plan_aaaaaaaaaaaa")
    assert [e["kind"] for e in events] == ["approved", "submitted"]
    assert events[1]["detail"] == {"step": 0, "pk": 12}
    assert events[0]["at"] <= events[1]["at"]
    assert store.events("plan_missing00") == []


def test_event_for_missing_plan_rejected(store):
    with pytest.raises(KeyError):
        store.add_event("plan_missing00", "approved", {})


def test_event_of_unknown_kind_rejected(store):
    store.create(PlanRecord(plan_id="plan_aaaaaaaaaaaa"))
    with pytest.raises(ValueError, match="unknown event kind"):
        store.add_event("plan_aaaaaaaaaaaa", "step_submitted", {})


def test_event_seq_is_global_and_increasing(store):
    store.create(PlanRecord(plan_id="plan_aaaaaaaaaaaa"))
    store.create(PlanRecord(plan_id="plan_bbbbbbbbbbbb"))
    store.add_event("plan_aaaaaaaaaaaa", "approved", {})
    store.add_event("plan_bbbbbbbbbbbb", "proposed", {})
    store.add_event("plan_aaaaaaaaaaaa", "submitted", {})

    seqs = [e["seq"] for e in store.events_after()]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == 3


def test_events_after_pages_by_cursor_across_plans(store):
    store.create(PlanRecord(plan_id="plan_aaaaaaaaaaaa"))
    store.create(PlanRecord(plan_id="plan_bbbbbbbbbbbb"))
    for plan_id in ("plan_aaaaaaaaaaaa", "plan_bbbbbbbbbbbb", "plan_aaaaaaaaaaaa"):
        store.add_event(plan_id, "queued", {})

    first = store.events_after(after=0, limit=2)
    assert [e["plan_id"] for e in first] == ["plan_aaaaaaaaaaaa", "plan_bbbbbbbbbbbb"]
    assert set(first[0]) == {"seq", "plan_id", "investigation", "kind", "at", "detail"}

    rest = store.events_after(after=first[-1]["seq"], limit=2)
    assert [e["seq"] for e in rest] == [first[-1]["seq"] + 1]
    assert store.events_after(after=rest[-1]["seq"]) == []


def test_events_after_filters_to_one_plan_with_the_same_cursor(store):
    store.create(PlanRecord(plan_id="plan_aaaaaaaaaaaa"))
    store.create(PlanRecord(plan_id="plan_bbbbbbbbbbbb"))
    store.add_event("plan_aaaaaaaaaaaa", "queued", {})
    store.add_event("plan_bbbbbbbbbbbb", "queued", {})
    store.add_event("plan_aaaaaaaaaaaa", "paused", {})

    mine = store.events_after(plan_id="plan_aaaaaaaaaaaa")
    assert [e["kind"] for e in mine] == ["queued", "paused"]
    assert store.events_after(after=mine[0]["seq"], plan_id="plan_aaaaaaaaaaaa") == mine[1:]


def _plan(store, plan_id: str, investigation: str) -> None:
    store.create(PlanRecord(plan_id=plan_id, investigation=investigation))


def test_plan_columns_for_provenance_are_stored_and_updatable(store):
    store.create(PlanRecord(plan_id="plan_aaaaaaaaaaaa", investigation="inv-a"))
    got = store.get("plan_aaaaaaaaaaaa")
    assert (got.investigation, got.session_id, got.approval_uuid, got.approved_by) == (
        "inv-a",
        None,
        None,
        None,
    )
    store.update("plan_aaaaaaaaaaaa", session_id="s-1", approval_uuid="ap-1", approved_by="kane")
    got = store.get("plan_aaaaaaaaaaaa")
    assert (got.session_id, got.approval_uuid, got.approved_by) == ("s-1", "ap-1", "kane")


def test_a_plan_event_records_the_plans_investigation(store):
    _plan(store, "plan_aaaaaaaaaaaa", "inv-a")
    store.add_event("plan_aaaaaaaaaaaa", "queued", {})
    (event,) = store.events("plan_aaaaaaaaaaaa")
    assert event["investigation"] == "inv-a"
    assert event["plan_id"] == "plan_aaaaaaaaaaaa"


def test_an_explicit_investigation_overrides_the_plans(store):
    _plan(store, "plan_aaaaaaaaaaaa", "inv-a")
    store.add_event("plan_aaaaaaaaaaaa", "queued", {}, investigation="inv-b")
    assert store.events("plan_aaaaaaaaaaaa")[0]["investigation"] == "inv-b"


def test_an_event_without_a_plan_needs_an_investigation(store):
    store.add_event(None, "investigation_created", {"slug": "inv-a"}, investigation="inv-a")
    (event,) = store.events_after()
    assert event["plan_id"] is None
    assert event["investigation"] == "inv-a"
    assert event["detail"] == {"slug": "inv-a"}
    with pytest.raises(ValueError, match="investigation"):
        store.add_event(None, "session_started", {})
    assert len(store.events_after()) == 1


def test_a_new_event_kind_is_accepted_and_an_unknown_plan_still_raises(store):
    for kind in ("investigation_created", "investigation_updated", "session_started"):
        store.add_event(None, kind, {}, investigation="inv-a")
    store.add_event(None, "session_ended", {}, investigation="inv-a")
    with pytest.raises(KeyError):
        store.add_event("plan_missing00", "queued", {})
    assert len(store.events_after()) == 4


def test_events_after_filters_by_investigation_including_plan_less_events(store):
    _plan(store, "plan_aaaaaaaaaaaa", "inv-a")
    _plan(store, "plan_bbbbbbbbbbbb", "inv-b")
    store.add_event(None, "investigation_created", {}, investigation="inv-a")
    store.add_event("plan_aaaaaaaaaaaa", "queued", {})
    store.add_event("plan_bbbbbbbbbbbb", "queued", {})
    store.add_event(None, "session_started", {}, investigation="inv-b")
    store.add_event("plan_aaaaaaaaaaaa", "paused", {})

    mine = store.events_after(investigation="inv-a")
    assert [e["kind"] for e in mine] == ["investigation_created", "queued", "paused"]
    assert [e["kind"] for e in store.events_after(investigation="inv-b")] == [
        "queued",
        "session_started",
    ]
    assert store.events_after(after=mine[0]["seq"], limit=1, investigation="inv-a") == [mine[1]]
    both = store.events_after(plan_id="plan_aaaaaaaaaaaa", investigation="inv-a")
    assert [e["kind"] for e in both] == ["queued", "paused"]
    assert store.events_after(investigation="inv-none") == []


def test_the_schema_has_the_investigation_index_and_a_nullable_event_plan(store):
    with store._connect() as conn:
        indexes = {r["name"] for r in conn.execute("PRAGMA index_list(events)")}
        plan_indexes = {r["name"] for r in conn.execute("PRAGMA index_list(plans)")}
        columns = {r["name"]: r["notnull"] for r in conn.execute("PRAGMA table_info(events)")}
    assert "events_by_investigation" in indexes
    assert "plans_by_investigation" in plan_indexes
    assert columns["plan_id"] == 0
    assert "investigation" in columns


def test_concurrent_updates_from_two_threads(store):
    store.create(PlanRecord(plan_id="plan_aaaaaaaaaaaa"))
    errors: list[BaseException] = []
    rounds = 200

    def writer_pids():
        try:
            for i in range(rounds):
                store.update("plan_aaaaaaaaaaaa", step_refs=[f"uuid-{i}", None])
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertion below
            errors.append(exc)

    def writer_stop_and_events():
        try:
            for i in range(rounds):
                store.update("plan_aaaaaaaaaaaa", pause_reason=f"reason-{i}")
                store.add_event("plan_aaaaaaaaaaaa", "queued", {"i": i})
            store.update("plan_aaaaaaaaaaaa", stop_requested=True)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=writer_pids),
        threading.Thread(target=writer_stop_and_events),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    got = store.get("plan_aaaaaaaaaaaa")
    assert got.step_refs == [f"uuid-{rounds - 1}", None]
    assert got.pause_reason == f"reason-{rounds - 1}"
    assert got.stop_requested is True
    assert len(store.events("plan_aaaaaaaaaaaa")) == rounds
