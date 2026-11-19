"""Agent sessions: a stored, immutable `orm.Dict` of the start facts, plus mutable extras.

Runs on the worker thread. The Dict holds what the client declared (harness, model, skills, MCP
tools, goal) with `started_at`, `workspace` and `investigation`, and is a member of the
investigation Group. The extras hold the state that changes: `state` (`open` or `ended`),
`last_seen`, `ended_at`, `ended_by` (`client` or `timeout`) and `transcript` (a node uuid; a
session closed by the timeout can still receive its transcript, once). The
extras `aiida_tasks_kind: "session"` and `investigation` find session nodes by query. The
`session_id` handed to clients is the node uuid.
"""

from __future__ import annotations

import uuid as uuid_module
from datetime import datetime, timedelta

from aiida import orm
from aiida.common.exceptions import MultipleObjectsError, NotExistent

from aiida_tasks import investigations
from aiida_tasks.investigations import KIND_EXTRA
from aiida_tasks.lifecycle import now
from aiida_tasks.models import Issue, Session, SessionStart, TaskError

SESSION_KIND = "session"

# HTTP status for each problem `check` reports. `propose_run` reports the same issues as 422.
PROBLEM_STATUS = {
    "unknown_session": 404,
    "session_ended": 409,
    "session_wrong_investigation": 409,
}


def start(request: SessionStart, *, workspace: str) -> Session:
    """Store a session in an existing investigation. Raises TaskError 404 for an unknown
    investigation and 422 for a skill or MCP name with a dot (AiiDA does not allow one in a key)."""
    group = investigations.get_group(request.investigation)
    for field, names in (("skills", request.skills), ("mcp", request.mcp)):
        bad = [name for name in names if not name or "." in name]
        if bad:
            raise TaskError(
                [
                    Issue(
                        code="invalid_name",
                        message=f"{field} names must be non-empty and contain no '.': {bad}",
                        field=field,
                        hint="use the name without a dot, and put the version in the value",
                    )
                ],
                status=422,
            )
    started_at = now()
    node = orm.Dict(
        {
            "investigation": request.investigation,
            "harness": request.harness,
            "harness_version": request.harness_version,
            "model": request.model,
            "skills": request.skills,
            "mcp": request.mcp,
            "goal": request.goal,
            "started_at": started_at,
            "workspace": workspace,
        }
    )
    node.label = f"session in {request.investigation}"
    node.store()
    node.base.extras.set_many(
        {
            KIND_EXTRA: SESSION_KIND,
            "investigation": request.investigation,
            "state": "open",
            "last_seen": started_at,
        }
    )
    group.add_nodes(node)
    return describe(node)


def check(
    session_id: str, investigation: str | None = None
) -> tuple[orm.Dict | None, Issue | None]:
    """The session node, or the problem with `session_id`: unknown, ended, or (when
    `investigation` is given) a session of another investigation."""
    node = _find(session_id)
    if node is None:
        return None, _unknown_issue(session_id)
    extras = node.base.extras.all
    if extras.get("state") != "open":
        return None, Issue(
            code="session_ended",
            message=f"session {session_id} has ended",
            field="session_id",
            hint="call session_start to begin a new session",
        )
    if investigation is not None and extras.get("investigation") != investigation:
        return None, _wrong_investigation_issue(node, investigation)
    return node, None


def require(session_id: str, investigation: str | None = None) -> orm.Dict:
    """The open session node, else TaskError: 404 if unknown, 409 if ended or in another one."""
    node, issue = check(session_id, investigation)
    if issue is not None:
        raise TaskError([issue], status=PROBLEM_STATUS[issue.code])
    assert node is not None
    return node


def require_for_poll(session_id: str, investigation: str) -> orm.Dict:
    """The session node of `investigation`, open or ended, for a read that keeps an open session
    alive. TaskError 404 if unknown, 409 if it belongs to another investigation."""
    node = _find(session_id)
    if node is None:
        issue = _unknown_issue(session_id)
    elif node.base.extras.get("investigation", None) != investigation:
        issue = _wrong_investigation_issue(node, investigation)
    else:
        return node
    raise TaskError([issue], status=PROBLEM_STATUS[issue.code])


def require_for_end(session_id: str, with_transcript: bool) -> tuple[orm.Dict, bool]:
    """The session node to end, and whether this is a late transcript for a session that already
    timed out. An open session may end. An ended session may still receive its transcript once
    when it was closed by the timeout and has none yet, and only if `with_transcript`. Anything
    else is `require`'s TaskError: 404 if unknown, 409 if ended."""
    node, issue = check(session_id)
    if issue is None:
        assert node is not None
        return node, False
    if issue.code == "session_ended" and with_transcript:
        ended = _find(session_id)
        extras = ended.base.extras.all if ended is not None else {}
        if ended is not None and extras.get("ended_by") == "timeout" and "transcript" not in extras:
            return ended, True
    raise TaskError([issue], status=PROBLEM_STATUS[issue.code])


def touch(node: orm.Dict) -> None:
    node.base.extras.set("last_seen", now())


def end(node: orm.Dict, ended_by: str, transcript_uuid: str | None = None) -> None:
    node.base.extras.set_many({"state": "ended", "ended_at": now(), "ended_by": ended_by})
    if transcript_uuid is not None:
        node.base.extras.set("transcript", transcript_uuid)


def attach_transcript(node: orm.Dict, transcript_uuid: str) -> None:
    """Record the transcript of an ended session. Nothing else about the session changes."""
    node.base.extras.set("transcript", transcript_uuid)


def idle(timeout_seconds: int, at: datetime) -> list[orm.Dict]:
    """Open sessions whose `last_seen` (else `started_at`) is more than the timeout before `at`."""
    query = orm.QueryBuilder()
    query.append(
        orm.Dict,
        filters={f"extras.{KIND_EXTRA}": SESSION_KIND, "extras.state": "open"},
    )
    limit = at - timedelta(seconds=timeout_seconds)
    stale = []
    for node in query.all(flat=True):
        seen = node.base.extras.get("last_seen", None) or node.get_dict()["started_at"]
        if datetime.fromisoformat(seen) < limit:
            stale.append(node)
    return stale


def describe(node: orm.Dict) -> Session:
    facts = node.get_dict()
    extras = node.base.extras.all
    return Session(
        session_id=node.uuid,
        investigation=facts["investigation"],
        harness=facts["harness"],
        harness_version=facts["harness_version"],
        model=facts["model"],
        skills=facts["skills"],
        mcp=facts["mcp"],
        goal=facts["goal"],
        started_at=facts["started_at"],
        state=extras["state"],
        ended_at=extras.get("ended_at"),
        ended_by=extras.get("ended_by"),
        last_seen=extras.get("last_seen"),
        transcript_uuid=extras.get("transcript"),
    )


def _unknown_issue(session_id: str) -> Issue:
    return Issue(
        code="unknown_session",
        message=f"no session {session_id!r}",
        field="session_id",
        hint="call session_start to get a session_id",
    )


def _wrong_investigation_issue(node: orm.Dict, investigation: str) -> Issue:
    return Issue(
        code="session_wrong_investigation",
        message=(
            f"session {node.uuid} belongs to investigation "
            f"{node.base.extras.get('investigation', None)!r}, not {investigation!r}"
        ),
        field="session_id",
        hint="start a session in this investigation with session_start",
    )


def _find(session_id: str) -> orm.Dict | None:
    try:
        node = orm.load_node(uuid=str(uuid_module.UUID(session_id)))
    except (ValueError, NotExistent, MultipleObjectsError):
        return None
    if not isinstance(node, orm.Dict) or node.base.extras.get(KIND_EXTRA, None) != SESSION_KIND:
        return None
    return node
