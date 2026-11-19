"""Investigations: one AiiDA Group per investigation, labelled `investigation/<slug>`.

Runs on the worker thread. The Group's extras hold `goal`, `status`, `workspace`,
`created_by_session` and `created`. The status is a convenience cache for clients: it is not
provenance, and nothing the service does depends on it. What happened is in the events, the
session records and the stamped processes. Sessions, transcripts, approval and environment
records, and the processes of the investigation are members of the Group.
"""

from __future__ import annotations

from typing import Any

from aiida import orm
from aiida.common.exceptions import NotExistent

from aiida_tasks.lifecycle import now
from aiida_tasks.models import (
    Investigation,
    InvestigationSpec,
    InvestigationUpdate,
    Issue,
    TaskError,
)

GROUP_PREFIX = "investigation/"
KIND_EXTRA = "aiida_tasks_kind"


def group_label(slug: str) -> str:
    return f"{GROUP_PREFIX}{slug}"


def get_group(slug: str) -> orm.Group:
    """The existing investigation Group. Raises TaskError 404 `unknown_investigation`."""
    try:
        return orm.load_group(label=group_label(slug))
    except NotExistent:
        raise TaskError(
            [
                Issue(
                    code="unknown_investigation",
                    message=f"no investigation {slug!r}",
                    field="investigation",
                    hint="call list_investigations, or create_investigation to start one",
                )
            ],
            status=404,
        ) from None


def add_members(group: orm.Group, nodes: list[Any]) -> None:
    """Add the nodes that are not yet members of `group`; one query when all already are."""
    pks = [node.pk for node in nodes]
    query = orm.QueryBuilder()
    query.append(orm.Group, filters={"id": group.pk}, tag="group")
    query.append(orm.Node, with_group="group", filters={"id": {"in": pks}}, project="id")
    present = set(query.all(flat=True))
    new = [node for node in nodes if node.pk not in present]
    if new:
        group.add_nodes(new)


def create(spec: InvestigationSpec, *, workspace: str) -> Investigation:
    """Create the Group. Raises TaskError 409 `investigation_exists` for an existing slug."""
    label = group_label(spec.slug)
    if orm.Group.collection.find(filters={"label": label}):
        raise TaskError(
            [
                Issue(
                    code="investigation_exists",
                    message=f"investigation {spec.slug!r} already exists",
                    field="slug",
                    hint="choose another slug, or get_investigation to use the existing one",
                )
            ],
            status=409,
        )
    group = orm.Group(label=label).store()
    group.base.extras.set_many(
        {
            "goal": spec.goal,
            "status": "active",
            "workspace": workspace,
            "created_by_session": spec.session_id,
            "created": now(),
        }
    )
    return describe(group)


def get(slug: str) -> Investigation:
    return describe(get_group(slug))


def list_all() -> list[Investigation]:
    """Every investigation, oldest first."""
    groups = orm.Group.collection.find(filters={"label": {"like": f"{GROUP_PREFIX}%"}})
    found = [describe(group) for group in groups]
    return sorted(found, key=lambda item: (item.created, item.slug))


Changes = dict[str, dict[str, Any]]


def update(slug: str, change: InvestigationUpdate) -> tuple[Investigation, Changes]:
    """Set the goal and/or status. Returns the investigation and `{field: {from, to}}` for each
    value that actually changed."""
    group = get_group(slug)
    changes: Changes = {}
    for name, value in (("goal", change.goal), ("status", change.status)):
        before = group.base.extras.get(name, None)
        if value is not None and value != before:
            group.base.extras.set(name, value)
            changes[name] = {"from": before, "to": value}
    return describe(group), changes


def describe(group: orm.Group) -> Investigation:
    extras = group.base.extras.all
    return Investigation(
        slug=group.label.removeprefix(GROUP_PREFIX),
        uuid=group.uuid,
        pk=group.pk,
        goal=extras.get("goal", ""),
        status=extras.get("status", "active"),
        workspace=extras.get("workspace", ""),
        created_by_session=extras.get("created_by_session"),
        created=extras.get("created", ""),
    )
