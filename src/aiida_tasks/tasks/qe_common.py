"""Quantum ESPRESSO helpers shared by the tasks that run aiida-quantumespresso workchains: the
pseudopotential family, its recommended cutoffs and the checks of a structure against it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from aiida import orm
from aiida_pseudo.groups.family import SsspFamily
from ase import Atoms

from aiida_tasks.models import Issue, TaskError

PSEUDO_FAMILY = "SSSP/1.3/PBEsol/efficiency"
INSTALL_HINT = "install it with: aiida-pseudo install sssp -v 1.3 -x PBEsol -p efficiency"


def family() -> SsspFamily | None:
    return orm.QueryBuilder().append(SsspFamily, filters={"label": PSEUDO_FAMILY}).first(flat=True)


def family_missing() -> Issue:
    return Issue(
        code="pseudo_family_missing",
        message=f"the pseudo family {PSEUDO_FAMILY!r} is not installed",
        field="structure",
        hint=INSTALL_HINT,
    )


def preflight_issues() -> list[Issue]:
    """The task is unavailable until the family is installed in the profile."""
    return [family_missing()] if family() is None else []


def pseudo_inputs(structure: orm.StructureData) -> tuple[dict[str, Any], float, float]:
    """Pseudos per kind and the family's recommended cutoffs (Ry) for `structure`.

    Raises:
        TaskError: The family is not installed, or it has no pseudo for an element.
    """
    found = family()
    if found is None:
        raise TaskError([family_missing()])
    try:
        pseudos = found.get_pseudos(structure=structure)
        ecutwfc, ecutrho = found.get_recommended_cutoffs(structure=structure, unit="Ry")
    except ValueError as exc:
        raise TaskError(
            [Issue(code="pseudo_missing", message=str(exc), field="structure", hint=INSTALL_HINT)]
        ) from exc
    return pseudos, ecutwfc, ecutrho


def structure_issues(structure: orm.StructureData) -> list[Issue]:
    """Errors when the family is missing or lacks a pseudo for an element of `structure`."""
    try:
        pseudo_inputs(structure)
    except TaskError as exc:
        return exc.issues
    return []


def symbol_issues(symbols: Sequence[str]) -> list[Issue]:
    """`structure_issues` for chemical symbols alone, as a predicted structure carries them."""
    return structure_issues(orm.StructureData(ase=Atoms(symbols=list(symbols))))
