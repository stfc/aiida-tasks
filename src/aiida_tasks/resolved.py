"""A structure input after resolution: ase.Atoms with its source, summary and derivation. Pure ASE,
no AiiDA.

Tasks and the planner pass this value around (`StepContext.structure`), so it lives apart from
`structure.py`, which talks to AiiDA. Pure modules import it from here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ase import Atoms

from aiida_tasks.models import Issue, TaskError


@dataclass
class Derivation:
    """A structure derived from its parent by a pure, deterministic function of the parent's
    atoms. `label` is a short name for provenance (e.g. "supercell"); `parameters` is the
    JSON-able input the derivation was computed from, recorded with the stored node."""

    atoms: Atoms
    label: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def record(self) -> dict[str, Any]:
        return {"label": self.label, "parameters": dict(self.parameters)}


@dataclass
class ResolvedStructure:
    atoms: Atoms  # after the derivation, atom order preserved
    source: dict[str, Any]  # the original tagged-union source, kept for reproducibility
    summary: dict[str, Any] = field(default_factory=dict)  # formula, natoms, cell, pbc, derivation
    base_atoms: Atoms | None = None  # the parent, before the derivation; None means `atoms` is it
    derivation: Derivation | None = None


def supercell(atoms: Atoms, repeats: Sequence[int]) -> Derivation | None:
    """The `repeats` supercell of `atoms`, atom order kept. A (1, 1, 1) supercell is no
    derivation and returns None. Raises TaskError for counts that are not positive integers."""
    values = validate_repeats(repeats)
    if values == (1, 1, 1):
        return None
    return Derivation(atoms.repeat(list(values)), "supercell", {"repeats": list(values)})


def validate_repeats(supercell: Sequence[int]) -> tuple[int, int, int]:
    values = list(supercell)
    if len(values) != 3 or any(
        isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in values
    ):
        raise TaskError(
            [
                Issue(
                    code="invalid_supercell",
                    message="The supercell must be three positive integers.",
                    field="supercell",
                    hint="Use [a, b, c] with each value >= 1, for example [2, 2, 2].",
                )
            ]
        )
    return (values[0], values[1], values[2])
