"""SQLite plan store (WAL, single file). Holds plan records and an append-only event log."""

from __future__ import annotations

import json
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aiida_tasks.models import EVENT_KINDS, PLAN_STATES

JSON_COLUMNS = frozenset(
    {"spec", "resolved", "structures", "step_refs", "approved_flags_overridden", "observed"}
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS plans (
    plan_id TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    created TEXT NOT NULL,
    correlation_id TEXT,
    investigation TEXT NOT NULL,
    session_id TEXT,
    spec TEXT NOT NULL,
    resolved TEXT NOT NULL,
    structures TEXT NOT NULL,
    taskset_hash TEXT NOT NULL,
    step_refs TEXT NOT NULL,
    approved_at TEXT,
    approval_uuid TEXT,
    approved_by TEXT,
    approved_flags_overridden TEXT NOT NULL,
    stop_requested INTEGER NOT NULL,
    pause_reason TEXT,
    pause_code TEXT,
    superseded_by TEXT,
    supersedes TEXT,
    observed TEXT
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id TEXT REFERENCES plans(plan_id),
    investigation TEXT,
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS plans_by_investigation ON plans(investigation, created);
CREATE INDEX IF NOT EXISTS events_by_plan ON events(plan_id, seq);
CREATE INDEX IF NOT EXISTS events_by_investigation ON events(investigation, seq);
"""


def new_plan_id() -> str:
    return "plan_" + secrets.token_hex(6)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


@dataclass
class PlanRecord:
    """One plan as stored. JSON fields hold plain JSON-compatible values.

    `spec` is the PlanSpec as proposed, with versions and targets pinned. `resolved` holds one
    ResolvedStep per step, including its fingerprint. `structures` maps a step index (as a
    string) to a structure-bearing step's `{source, summary, node_uuid}`: `source` is the structure
    input (or the StepRef), `summary` (which names the derivation, if any) is None for a StepRef,
    and `node_uuid` is the
    stored structure the step runs on, set at approval or, for a StepRef, at advance.
    `step_refs` holds the backend reference of each submitted step (an AiiDA process uuid today),
    None until the step is submitted. `supersedes` and `superseded_by`
    link plans; `pause_code` is the machine-readable reason behind `pause_reason`.
    `investigation` is the slug the plan belongs to and `session_id` the agent session that
    proposed it, if any. `approval_uuid` and `approved_by` are set at approval.
    `observed` is the last derived state the service recorded for the plan (see
    `lifecycle.observation`); None only for rows written before it existed.
    """

    plan_id: str = field(default_factory=new_plan_id)
    state: str = "awaiting_approval"
    created: str = field(default_factory=_now)  # ISO-8601 UTC, sorts lexicographically
    correlation_id: str | None = None
    investigation: str = ""
    session_id: str | None = None
    spec: dict[str, Any] = field(default_factory=dict)
    resolved: list[dict[str, Any]] = field(default_factory=list)
    structures: dict[str, dict[str, Any]] = field(default_factory=dict)
    taskset_hash: str = ""
    step_refs: list[str | None] = field(default_factory=list)
    approved_at: str | None = None
    approval_uuid: str | None = None
    approved_by: str | None = None
    approved_flags_overridden: list[dict[str, Any]] = field(default_factory=list)  # [{step, flag}]
    stop_requested: bool = False
    pause_reason: str | None = None
    pause_code: str | None = None
    superseded_by: str | None = None
    supersedes: str | None = None
    observed: dict[str, Any] | None = None


COLUMNS = tuple(f.name for f in fields(PlanRecord))


class PlanStore:
    """Plan records and events in one sqlite file.

    Each call opens its own connection and runs one statement or one insert, so calls from
    different threads are safe. WAL plus a busy timeout lets concurrent writers wait instead
    of failing.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
        finally:
            conn.close()

    def create(self, plan: PlanRecord) -> None:
        """Insert a new plan. Raises ValueError for an unknown state or a duplicate plan_id."""
        _check_state(plan.state)
        row = _to_row(plan)
        columns = ", ".join(COLUMNS)
        placeholders = ", ".join("?" for _ in COLUMNS)
        with self._connect() as conn:
            try:
                conn.execute(
                    f"INSERT INTO plans ({columns}) VALUES ({placeholders})",
                    [row[c] for c in COLUMNS],
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"plan {plan.plan_id} already exists") from exc

    def get(self, plan_id: str) -> PlanRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM plans WHERE plan_id = ?", (plan_id,)).fetchone()
        return None if row is None else _from_row(row)

    def update(self, plan_id: str, /, **changes: Any) -> None:
        """Set the given fields on one plan. Raises KeyError if the plan does not exist."""
        if not changes:
            return
        bad = set(changes) - (set(COLUMNS) - {"plan_id"})
        if bad:
            raise ValueError(f"cannot update fields {sorted(bad)}")
        if "state" in changes:
            _check_state(changes["state"])
        assignments = ", ".join(f"{c} = ?" for c in changes)
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE plans SET {assignments} WHERE plan_id = ?",
                [_encode(c, v) for c, v in changes.items()] + [plan_id],
            )
            if cursor.rowcount == 0:
                raise KeyError(plan_id)

    def list(
        self,
        states: list[str] | None = None,
        task_id: str | None = None,
        since: str | None = None,
        investigation: str | None = None,
        *,
        newest_first: bool = False,
    ) -> list[PlanRecord]:
        """Plans ordered by creation time (oldest first unless `newest_first=True`). `states`
        filters on state, `since` keeps plans created at or after that ISO timestamp,
        `investigation` keeps plans of that investigation, and `task_id` keeps plans with a step
        of that task."""
        clauses: list[str] = []
        params: list[Any] = []
        if states is not None:
            if not states:
                return []
            clauses.append(f"state IN ({', '.join('?' for _ in states)})")
            params.extend(states)
        if since is not None:
            clauses.append("created >= ?")
            params.append(since)
        if investigation is not None:
            clauses.append("investigation = ?")
            params.append(investigation)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order = "created DESC, plan_id DESC" if newest_first else "created, plan_id"
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM plans {where} ORDER BY {order}", params
            ).fetchall()
        records = [_from_row(row) for row in rows]
        if task_id is not None:
            records = [
                r
                for r in records
                if any(s.get("task_id") == task_id for s in r.spec.get("steps", []))
            ]
        return records

    def add_event(
        self,
        plan_id: str | None,
        kind: str,
        detail: dict[str, Any],
        *,
        investigation: str | None = None,
    ) -> None:
        """Append an event. With a `plan_id` and no `investigation`, the plan's investigation is
        recorded. An event without a plan needs an `investigation`. Raises KeyError if the plan
        does not exist, ValueError for an unknown kind or an event with neither."""
        if kind not in EVENT_KINDS:
            raise ValueError(f"unknown event kind {kind!r}")
        if plan_id is None:
            if investigation is None:
                raise ValueError("an event without a plan needs an investigation")
            statement = "INSERT INTO events (plan_id, investigation, at, kind, detail) "
            statement += "VALUES (NULL, ?, ?, ?, ?)"
            params: tuple[Any, ...] = (investigation, _now(), kind, json.dumps(detail))
        else:
            statement = (
                "INSERT INTO events (plan_id, investigation, at, kind, detail) "
                "SELECT plan_id, COALESCE(?, investigation), ?, ?, ? FROM plans WHERE plan_id = ?"
            )
            params = (investigation, _now(), kind, json.dumps(detail), plan_id)
        with self._connect() as conn:
            cursor = conn.execute(statement, params)
            if cursor.rowcount == 0:
                raise KeyError(plan_id)

    def events(self, plan_id: str) -> list[dict[str, Any]]:
        """Events for one plan in insertion order."""
        return self.events_after(after=0, limit=None, plan_id=plan_id)

    def events_after(
        self,
        after: int = 0,
        limit: int | None = None,
        plan_id: str | None = None,
        investigation: str | None = None,
    ) -> list[dict[str, Any]]:
        """Events with `seq` above `after`, in seq order, across everything or filtered to one
        plan and/or one investigation. Each is `{seq, plan_id, investigation, kind, at, detail}`."""
        clauses = ["seq > ?"]
        params: list[Any] = [after]
        if plan_id is not None:
            clauses.append("plan_id = ?")
            params.append(plan_id)
        if investigation is not None:
            clauses.append("investigation = ?")
            params.append(investigation)
        sql = "SELECT seq, plan_id, investigation, kind, at, detail FROM events "
        sql += f"WHERE {' AND '.join(clauses)}"
        sql += " ORDER BY seq"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "seq": r["seq"],
                "plan_id": r["plan_id"],
                "investigation": r["investigation"],
                "kind": r["kind"],
                "at": r["at"],
                "detail": json.loads(r["detail"]),
            }
            for r in rows
        ]


def _check_state(state: str) -> None:
    if state not in PLAN_STATES:
        raise ValueError(f"unknown plan state {state!r}")


def _encode(name: str, value: Any) -> Any:
    if name == "stop_requested":
        return int(bool(value))
    if name in JSON_COLUMNS and value is not None:
        return json.dumps(value)
    return value


def _to_row(plan: PlanRecord) -> dict[str, Any]:
    return {name: _encode(name, getattr(plan, name)) for name in COLUMNS}


def _from_row(row: sqlite3.Row) -> PlanRecord:
    values: dict[str, Any] = {}
    for name in COLUMNS:
        value = row[name]
        if name == "stop_requested":
            value = bool(value)
        elif name in JSON_COLUMNS and value is not None:
            value = json.loads(value)
        values[name] = value
    return PlanRecord(**values)
