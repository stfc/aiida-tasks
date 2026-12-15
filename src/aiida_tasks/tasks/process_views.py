"""The `logs` view: the AiiDA log report of a process, optionally with its called children.

Log entries are read from the database and nothing is stored. Entries are ordered oldest-first, and
the view returns the most recent `limit` of them.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, ClassVar

from aiida import orm
from aiida.common.links import LinkType
from pydantic import BaseModel, Field

from aiida_tasks.models import Model
from aiida_tasks.task import View

MAX_MESSAGE_CHARS = 2000


class LogsParams(Model):
    limit: int = Field(
        100,
        ge=1,
        le=1000,
        description="Maximum number of most-recent log entries to return, ordered oldest-first.",
    )
    include_children: bool = Field(
        False,
        description="Include logs from called child processes (CalcJobs and sub-WorkChains).",
    )


def _clip(message: str) -> str:
    if len(message) <= MAX_MESSAGE_CHARS:
        return message
    return message[:MAX_MESSAGE_CHARS] + "..."


def _children(proc: orm.ProcessNode) -> list[orm.ProcessNode]:
    links = proc.base.links.get_outgoing(link_type=(LinkType.CALL_CALC, LinkType.CALL_WORK))
    return [node for node in links.all_nodes() if isinstance(node, orm.ProcessNode)]


def _processes(node: orm.ProcessNode, include_children: bool) -> list[orm.ProcessNode]:
    found = [node]
    if not include_children:
        return found
    seen = {node.pk}
    pending = [node]
    while pending:
        for child in _children(pending.pop()):
            if child.pk not in seen:
                seen.add(child.pk)
                found.append(child)
                pending.append(child)
    return found


def _format(proc: orm.ProcessNode, entry: orm.Log, include_children: bool) -> dict[str, Any]:
    row = {
        "time": entry.time.isoformat() if entry.time is not None else None,
        "level": entry.levelname,
        "logger": entry.loggername,
        "message": _clip(entry.message),
    }
    if include_children:
        row["process_pk"] = proc.pk
        row["process_label"] = proc.process_label
    return row


class LogsView(View):
    name: ClassVar[str] = "logs"
    description: ClassVar[str] = (
        "Read-only AiiDA process log report (orm.Log entries, oldest first) for "
        "diagnosing a process."
    )
    params_model: ClassVar[type[BaseModel] | None] = LogsParams

    def applies(self, node: Any) -> bool:
        return isinstance(node, orm.ProcessNode)

    def render(self, node: Any, params: BaseModel | None) -> dict[str, Any]:
        params = params or LogsParams()
        pairs = [
            (proc, entry)
            for proc in _processes(node, params.include_children)
            for entry in orm.Log.collection.get_logs_for(proc)
        ]
        all_entries = sorted(pairs, key=lambda pair: (pair[1].time, pair[1].pk))
        total = len(all_entries)
        tail = all_entries[-params.limit :]
        logs = [_format(proc, entry, params.include_children) for proc, entry in tail]
        return {
            "pk": node.pk,
            "uuid": node.uuid,
            "total_logs": total,
            "returned": len(tail),
            "logs": logs,
            "summary": {
                "pk": node.pk,
                "uuid": node.uuid,
                "process_label": node.process_label,
                "total_logs": total,
                "returned": len(tail),
                "truncated": total > len(tail),
                "levels": dict(Counter(entry.levelname for _, entry in all_entries)),
            },
        }
