"""Read-only results of stored nodes: task envelopes, node descriptors and view dispatch.

A node that a task process produced is summarised by that task (`Task.summarise`). Any other
node gets a generic descriptor from its AiiDA type. Views add renderings on top, found through
`ViewRegistry`. Nothing here stores or submits anything. Results is synchronous: the facade
runs it on the AiiDA worker thread.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

import numpy as np
from aiida import orm
from aiida.common.exceptions import MultipleObjectsError, NotExistent
from aiida.common.links import LinkType
from pydantic import BaseModel, ValidationError

from aiida_tasks.models import Envelope, Issue, NodeDescriptor, TaskError, ViewRef
from aiida_tasks.registry import Registry, ViewRegistry
from aiida_tasks.task import Task, View

log = logging.getLogger(__name__)

MAX_TEXT_CHARS = 200
RECENT_LOG_LIMIT = 20
RECENT_LOG_MAX_CHARS = 500
DIAGNOSTIC_STATES = frozenset({"failed", "excepted", "killed", "needs_attention"})


class Results:
    def __init__(self, registry: Registry, views: ViewRegistry) -> None:
        self.registry = registry
        self.views = views

    def get_result(self, uuid: str) -> Envelope | NodeDescriptor:
        node = _load_node(uuid)
        task = self._task_for(node)
        if task is None:
            return self.describe_node(node)
        return self.envelope(task, node)

    def envelope(self, task: Task, node: Any) -> Envelope:
        envelope = task.summarise(node)
        refs = [_view_ref(view, node.uuid) for view in self.views.for_node(node)]
        updates: dict[str, Any] = {"views": refs}
        if envelope.status in DIAGNOSTIC_STATES:
            recent = _recent_logs(node)
            if recent:
                updates["extra"] = {**envelope.extra, "recent_logs": recent}
        return envelope.model_copy(update=updates)

    def describe_node(self, node: Any) -> NodeDescriptor:
        """Identity, producer and a generic summary. Applicable views add their own facts to
        the summary. Views of the producer are listed too, because `get_view` walks up to it."""
        producer = _producer(node)
        own = self.views.for_node(node)
        summary = _generic_summary(node)
        for view in own:
            summary.update(view.describe(node))
        inherited = [] if producer is None else self.views.for_node(producer)
        inherited = [view for view in inherited if view not in own]
        return NodeDescriptor(
            uuid=node.uuid,
            pk=node.pk,
            type=node.node_type.rstrip("."),
            label=node.label,
            producer=None if producer is None else _producer_context(producer),
            summary=summary,
            views=[_view_ref(view, node.uuid) for view in own + inherited],
        )

    def get_view(
        self, uuid: str, name: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        node = _load_node(uuid)
        view = self.views.get(name)
        return view.render(self._render_target(view, node), _view_params(view, params))

    def _task_for(self, node: Any) -> Task | None:
        task_id = node.base.extras.get("task_id", None)
        if task_id is None:
            return None
        loaded = [task for task in self.registry.list() if task.id == task_id]
        version = node.base.extras.get(
            "task_version", loaded[0].version if len(loaded) == 1 else None
        )
        try:
            return self.registry.get(task_id, version)
        except TaskError:
            log.warning("result %s is from task %s, which is not loaded", node.uuid, task_id)
            return None

    def _render_target(self, view: View, node: Any) -> Any:
        if view in self.views.for_node(node):
            return node
        producer = _producer(node)
        if producer is not None and producer.uuid != node.uuid:
            if view in self.views.for_node(producer):
                return producer
        raise TaskError(
            [
                Issue(
                    code="view_not_applicable",
                    message=f"view {view.name!r} does not apply to node {node.uuid}",
                    field="name",
                    hint="list the views of this node with get_result and use one of them",
                )
            ],
            status=409,
        )


def _load_node(uuid: str) -> Any:
    try:
        UUID(uuid)
    except ValueError as exc:
        raise TaskError(
            [Issue(code="invalid_uuid", message=f"{uuid!r} is not a UUID", field="uuid")],
            status=422,
        ) from exc
    try:
        return orm.load_node(uuid=uuid)
    except (NotExistent, MultipleObjectsError, ValueError) as exc:
        raise TaskError(
            [Issue(code="unknown_node", message=f"no node with UUID {uuid}", field="uuid")],
            status=404,
        ) from exc


def _producer(node: Any) -> Any | None:
    """The task process that made `node`: the process itself, or the creator or returner of a
    data node, walked up through callers to the nearest process with a `task_id` extra."""
    if isinstance(node, orm.ProcessNode):
        proc = node
    else:
        links = node.base.links.get_incoming(link_type=(LinkType.CREATE, LinkType.RETURN))
        proc = next((n for n in links.all_nodes() if isinstance(n, orm.ProcessNode)), None)
    while proc is not None and "task_id" not in proc.base.extras:
        proc = proc.caller
    return proc


def format_log_entry(entry: Any, *, max_chars: int) -> dict[str, Any]:
    """One `orm.Log` entry as a plain dict, with `message` clipped to `max_chars`."""
    message = entry.message
    if len(message) > max_chars:
        message = message[:max_chars] + "..."
    return {
        "time": entry.time.isoformat() if entry.time is not None else None,
        "level": entry.levelname,
        "logger": entry.loggername,
        "message": message,
    }


def _recent_logs(node: Any) -> list[dict[str, Any]]:
    if not isinstance(node, orm.ProcessNode):
        return []
    entries = sorted(orm.Log.collection.get_logs_for(node), key=lambda e: (e.time, e.pk))
    return [
        format_log_entry(entry, max_chars=RECENT_LOG_MAX_CHARS)
        for entry in entries[-RECENT_LOG_LIMIT:]
    ]


def _producer_context(process: Any) -> dict[str, Any]:
    extras = process.base.extras
    return {
        "uuid": process.uuid,
        "pk": process.pk,
        "task_id": extras.get("task_id"),
        "task_version": extras.get("task_version", None),
        "plan_id": extras.get("plan_id"),
        "step": extras.get("step"),
    }


def _generic_summary(node: Any) -> dict[str, Any]:
    if isinstance(node, orm.TrajectoryData):
        return {**_array_summary(node), "trajectory": _trajectory_summary(node)}
    if isinstance(node, orm.ArrayData):
        return _array_summary(node)
    if isinstance(node, orm.StructureData):
        return _structure_summary(node)
    if isinstance(node, orm.Dict):
        return {"keys": sorted(node.get_dict())}
    if isinstance(node, orm.Bool | orm.Int | orm.Float | orm.Str):
        return _scalar_summary(node.value)
    return {}


def _array_summary(node: Any) -> dict[str, Any]:
    """Array names and shapes, plus the short scalar attributes. Array values are not included."""
    attributes = {
        key: value
        for key, value in node.base.attributes.all.items()
        if isinstance(value, bool | int | float | str) and len(str(value)) <= MAX_TEXT_CHARS
    }
    arrays = {name: list(node.get_shape(name)) for name in node.get_arraynames()}
    return {"arrays": arrays, "attributes": attributes}


def _trajectory_summary(node: orm.TrajectoryData) -> dict[str, Any]:
    symbols = list(node.base.attributes.get("symbols", []))
    names = node.get_arraynames()
    return {
        "n_frames": int(node.get_shape("positions")[0]) if "positions" in names else None,
        "symbols": symbols,
        "natoms": len(symbols),
        "periodic": bool(np.any(node.get_array("cells"))) if "cells" in names else None,
    }


def _structure_summary(node: orm.StructureData) -> dict[str, Any]:
    return {
        "formula": node.get_formula(),
        "natoms": len(node.sites),
        "cell": [[float(x) for x in row] for row in node.cell],
        "pbc": [bool(p) for p in node.pbc],
    }


def _scalar_summary(value: Any) -> dict[str, Any]:
    if isinstance(value, str) and len(value) > MAX_TEXT_CHARS:
        return {}
    return {"value": value}


def _view_ref(view: View, uuid: str) -> ViewRef:
    schema = view.params_model.model_json_schema() if view.params_model is not None else {}
    return ViewRef(
        name=view.name,
        description=view.description,
        url=f"/results/{uuid}/views/{view.name}",
        params_schema=schema,
    )


def _view_params(view: View, params: dict[str, Any] | None) -> BaseModel | None:
    given = dict(params or {})
    model = view.params_model
    accepted = set(model.model_fields) if model is not None else set()
    unknown = [key for key in given if key not in accepted]
    if unknown:
        takes = f"takes {sorted(accepted)}" if accepted else "takes no parameters"
        raise TaskError(
            [
                Issue(
                    code="unknown_param",
                    message=f"unknown parameter {key!r}",
                    field=key,
                    hint=f"view {view.name!r} {takes}",
                )
                for key in unknown
            ],
            status=422,
        )
    if model is None:
        return None
    try:
        return model.model_validate(given)
    except ValidationError as exc:
        raise TaskError(_validation_issues(exc), status=422) from exc


def _validation_issues(exc: ValidationError) -> list[Issue]:
    issues = []
    for err in exc.errors():
        field = ".".join(str(part) for part in err["loc"]) or None
        issues.append(
            Issue(
                code="invalid_param",
                message=f"{field or 'parameters'}: {err['msg']}",
                field=field,
                hint="Check the parameters against the params_schema of the view.",
            )
        )
    return issues
