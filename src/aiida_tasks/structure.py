"""Structure sources (mp_id | cif | uuid) resolved to a supercelled ase.Atoms. Creates no AiiDA nodes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ase import Atoms


@dataclass
class ResolvedStructure:
    atoms: Atoms  # after the supercell, atom order preserved
    source: dict[str, Any]  # the original tagged-union source, kept for reproducibility
    summary: dict[str, Any] = field(default_factory=dict)  # formula, natoms, cell, pbc, supercell
