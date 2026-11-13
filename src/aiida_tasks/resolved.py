"""A structure input after resolution: ase.Atoms with its source and summary. Pure ASE, no AiiDA.

Tasks and the planner pass this value around (`StepContext.structure`), so it lives apart from
`structure.py`, which talks to AiiDA. Pure modules import it from here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ase import Atoms


@dataclass
class ResolvedStructure:
    atoms: Atoms  # after the supercell, atom order preserved
    source: dict[str, Any]  # the original tagged-union source, kept for reproducibility
    summary: dict[str, Any] = field(default_factory=dict)  # formula, natoms, cell, pbc, supercell
    base_atoms: Atoms | None = None  # before the supercell; None means `atoms` is the base
    supercell: tuple[int, int, int] = (1, 1, 1)
