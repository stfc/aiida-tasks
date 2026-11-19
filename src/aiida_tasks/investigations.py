"""Investigations: one AiiDA Group per investigation, labelled `investigation/<slug>`.

Runs on the worker thread. This module holds the group naming and lookup; creating, listing and
updating investigations is added here.
"""

from __future__ import annotations

from aiida import orm
from aiida.common.exceptions import NotExistent

from aiida_tasks.models import Issue, TaskError

GROUP_PREFIX = "investigation/"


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
