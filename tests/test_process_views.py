"""The `logs` view: a process's AiiDA log entries, oldest first, optionally with its children."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from aiida import orm
from aiida.common.links import LinkType

from aiida_tasks.models import TaskError
from aiida_tasks.registry import Registry, ViewRegistry
from aiida_tasks.results import Results
from aiida_tasks.tasks.process_views import MAX_MESSAGE_CHARS, LogsParams, LogsView

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
VIEW = LogsView()


class _EntryPoint:
    def __init__(self, name: str, target: Any):
        self.name = name
        self.dist = None
        self._target = target

    def load(self):
        return self._target


@pytest.fixture
def results(aiida_profile):
    return Results(
        Registry(entries=[]),
        ViewRegistry(entries=[_EntryPoint("logs", LogsView)]),
    )


def _log(node, message: str, *, minute: int = 0, level: str = "INFO") -> None:
    orm.Log(
        time=T0 + timedelta(minutes=minute),
        loggername="aiida_tasks.test",
        levelname=level,
        dbnode_id=node.pk,
        message=message,
    )


def _workchain() -> orm.WorkChainNode:
    return orm.WorkChainNode().store()


def _child(parent, cls, link_type, label: str, process_label: str):
    """A child process called from `parent`. Links are added before the child is stored."""
    child = cls()
    child.base.attributes.set("process_label", process_label)
    child.base.links.add_incoming(parent, link_type=link_type, link_label=label)
    return child.store()


def test_applies_to_processes_only(aiida_profile):
    assert VIEW.applies(_workchain())
    assert VIEW.applies(orm.CalcJobNode().store())
    assert not VIEW.applies(orm.StructureData())
    assert not VIEW.applies(orm.Dict(dict={}))


def test_logs_are_oldest_first_with_a_summary(aiida_profile):
    wc = _workchain()
    _log(wc, "c", minute=2)
    _log(wc, "a", minute=0)
    _log(wc, "b", minute=1, level="WARNING")

    report = VIEW.render(wc, None)

    assert report["pk"] == wc.pk
    assert report["uuid"] == wc.uuid
    assert report["total_logs"] == 3
    assert report["returned"] == 3
    assert [row["message"] for row in report["logs"]] == ["a", "b", "c"]
    assert report["logs"][1] == {
        "time": (T0 + timedelta(minutes=1)).isoformat(),
        "level": "WARNING",
        "logger": "aiida_tasks.test",
        "message": "b",
    }
    assert report["summary"] == {
        "pk": wc.pk,
        "uuid": wc.uuid,
        "process_label": wc.process_label,
        "total_logs": 3,
        "returned": 3,
        "truncated": False,
        "levels": {"INFO": 2, "WARNING": 1},
    }


def test_limit_keeps_the_most_recent_entries_oldest_first(aiida_profile):
    wc = _workchain()
    for minute in range(5):
        _log(wc, f"m{minute}", minute=minute)

    report = VIEW.render(wc, LogsParams(limit=2))

    assert [row["message"] for row in report["logs"]] == ["m3", "m4"]
    assert report["total_logs"] == 5
    assert report["returned"] == 2
    assert report["summary"]["truncated"] is True


def test_children_are_excluded_unless_requested(aiida_profile):
    wc = _workchain()
    _log(wc, "parent", minute=0)
    calc = _child(wc, orm.CalcJobNode, LinkType.CALL_CALC, "calc", "ChildCalc")
    _log(calc, "calc", minute=1)
    sub = _child(wc, orm.WorkChainNode, LinkType.CALL_WORK, "sub", "SubWorkChain")
    _log(sub, "sub", minute=2)
    grandchild = _child(sub, orm.CalcJobNode, LinkType.CALL_CALC, "inner", "Inner")
    _log(grandchild, "grandchild", minute=3)
    other = orm.CalcJobNode().store()
    _log(other, "unrelated", minute=4)

    own = VIEW.render(wc, LogsParams())
    everything = VIEW.render(wc, LogsParams(include_children=True))

    assert [row["message"] for row in own["logs"]] == ["parent"]
    assert "process_pk" not in own["logs"][0]
    assert [row["message"] for row in everything["logs"]] == [
        "parent",
        "calc",
        "sub",
        "grandchild",
    ]
    assert everything["total_logs"] == 4
    tags = {row["message"]: (row["process_pk"], row["process_label"]) for row in everything["logs"]}
    assert tags == {
        "parent": (wc.pk, None),
        "calc": (calc.pk, "ChildCalc"),
        "sub": (sub.pk, "SubWorkChain"),
        "grandchild": (grandchild.pk, "Inner"),
    }


def test_long_messages_are_truncated(aiida_profile):
    wc = _workchain()
    _log(wc, "x" * (MAX_MESSAGE_CHARS + 500))

    report = VIEW.render(wc, None)

    assert report["logs"][0]["message"] == "x" * MAX_MESSAGE_CHARS + "..."


def test_get_view_renders_and_rejects_bad_limits(results, aiida_profile):
    wc = _workchain()
    for minute in range(3):
        _log(wc, f"m{minute}", minute=minute)

    report = results.get_view(wc.uuid, "logs", {"limit": 2})

    assert report["returned"] == 2
    assert [row["message"] for row in report["logs"]] == ["m1", "m2"]
    for limit in (0, 1001):
        with pytest.raises(TaskError) as excinfo:
            results.get_view(wc.uuid, "logs", {"limit": limit})
        assert excinfo.value.status == 422
        assert excinfo.value.issues[0].field == "limit"
