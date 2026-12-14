"""The `structure` and `trajectory` views: stored nodes as matterviz structure JSON.

`structure` renders a `StructureData`, `trajectory` a `TrajectoryData`, in the shape that
matterviz's `structure_from_json` and `trajectory_from_json` read (pymatgen-style `lattice` and
`sites`). The 3D viewer page takes the payload; each payload also carries a small `summary` for
clients that only read text. Rendering reads the node and nothing is stored.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, ClassVar

import numpy as np
from aiida import orm
from pydantic import BaseModel, Field

from aiida_tasks.models import Issue, Model, TaskError
from aiida_tasks.task import View

#: Coordinates are rounded to this many decimals in the payload (per-frame values and the
#: coordinates of trajectory frames to `FRAME_DECIMALS`).
DECIMALS = 6
FRAME_DECIMALS = 5
#: Most sites over all frames of one trajectory payload (about 75 bytes of JSON per site).
MAX_SITES = 300_000
MAX_FRAMES_LIMIT = 2000
DEFAULT_MAX_FRAMES = 200
_NOT_SERIES = frozenset({"positions", "cells", "steps", "times", "velocities"})
TOO_LARGE_NOTICE = "Trajectory too large to visualise here. Download it and view locally."
DISPLAY_ONLY = {
    "stored": True,
    "citable": False,
    "note": "This view is for display only. Cite the node itself by its [[aiida:<uuid>]] link.",
}


class TrajectoryParams(Model):
    max_frames: int = Field(
        DEFAULT_MAX_FRAMES,
        ge=1,
        le=MAX_FRAMES_LIMIT,
        description=(
            "Most frames to send. A longer trajectory is thinned at an even stride that keeps "
            "the first and the last frame."
        ),
    )


def _species(kind: orm.Kind) -> list[dict[str, Any]]:
    return [
        {"element": symbol, "occu": round(float(weight), 6)}
        for symbol, weight in zip(kind.symbols, kind.weights)
    ]


def _lattice(cell: np.ndarray, pbc: list[bool]) -> dict[str, Any] | None:
    """The lattice block, or None for a cell with no volume (a molecule given without a box)."""
    if abs(float(np.linalg.det(cell))) < 1e-8:
        return None
    return {"matrix": np.round(cell, DECIMALS).tolist(), "pbc": [bool(p) for p in pbc]}


def _sites(
    species: list[list[dict[str, Any]]],
    positions: np.ndarray,
    lattice: dict[str, Any] | None,
    decimals: int,
) -> list[dict[str, Any]]:
    """Sites at `positions` (Å): fractional `abc` with a lattice, Cartesian `xyz` without."""
    if lattice is None:
        coords = np.round(positions, decimals).tolist()
        return [{"species": sp, "xyz": xyz} for sp, xyz in zip(species, coords)]
    frac = np.linalg.solve(np.array(lattice["matrix"]).T, positions.T).T
    return [
        {"species": sp, "abc": abc} for sp, abc in zip(species, np.round(frac, decimals).tolist())
    ]


def _structure_json(
    species: list[list[dict[str, Any]]],
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: list[bool],
    decimals: int,
) -> dict[str, Any]:
    lattice = _lattice(cell, pbc)
    body: dict[str, Any] = {"sites": _sites(species, positions, lattice, decimals)}
    if lattice is not None:
        body["lattice"] = lattice
    return body


def _formula(symbols: list[str]) -> str:
    counts = Counter(symbols)
    return "".join(f"{name}{counts[name] if counts[name] > 1 else ''}" for name in sorted(counts))


def _cite(node: Any) -> str:
    return f"[[aiida:{node.uuid}]]"


class StructureView(View):
    name: ClassVar[str] = "structure"
    description: ClassVar[str] = (
        "A stored structure as matterviz structure JSON (lattice and sites) for the 3D viewer, "
        "with a small summary. Display only: cite the node, not the view."
    )
    params_model: ClassVar[type[BaseModel] | None] = None

    def applies(self, node: Any) -> bool:
        return isinstance(node, orm.StructureData)

    def render(self, node: Any, params: BaseModel | None) -> dict[str, Any]:
        species = [_species(node.get_kind(site.kind_name)) for site in node.sites]
        positions = np.array([site.position for site in node.sites], dtype=float).reshape(-1, 3)
        pbc = [bool(p) for p in node.pbc]
        cell = np.array(node.cell, dtype=float)
        structure = _structure_json(species, positions, cell, pbc, DECIMALS)
        return {
            "structure": structure,
            "summary": {
                "uuid": node.uuid,
                "cite": _cite(node),
                "formula": node.get_formula(),
                "natoms": len(node.sites),
                "cell": [[float(x) for x in row] for row in node.cell],
                "pbc": pbc,
                "periodic": "lattice" in structure,
                "display_only": DISPLAY_ONLY,
            },
        }


def _frame_indices(n_frames: int, max_frames: int) -> list[int]:
    if n_frames <= max_frames:
        return list(range(n_frames))
    if max_frames == 1:
        return [0]
    return sorted({round(i * (n_frames - 1) / (max_frames - 1)) for i in range(max_frames)})


def _series(node: orm.TrajectoryData, n_frames: int) -> dict[str, np.ndarray]:
    """Per-frame numeric arrays the node stores beyond its geometry, keyed by array name. The
    `times` array (ps) is included as `time_ps`."""
    found: dict[str, np.ndarray] = {}
    for name in sorted(node.get_arraynames()):
        if name in _NOT_SERIES:
            continue
        array = node.get_array(name)
        if array.shape == (n_frames,) and np.issubdtype(array.dtype, np.number):
            found[name] = array
    if "times" in node.get_arraynames():
        found["time_ps"] = node.get_array("times")
    return found


class TrajectoryView(View):
    name: ClassVar[str] = "trajectory"
    description: ClassVar[str] = (
        "A stored trajectory as matterviz trajectory JSON (frames of lattice and sites, with the "
        "per-frame series the node stores) for the 3D viewer, with a small summary. Display "
        "only: cite the node, not the view."
    )
    params_model: ClassVar[type[BaseModel] | None] = TrajectoryParams

    def applies(self, node: Any) -> bool:
        return isinstance(node, orm.TrajectoryData)

    def render(self, node: Any, params: BaseModel | None) -> dict[str, Any]:
        params = params or TrajectoryParams()
        names = node.get_arraynames()
        if "positions" not in names:
            raise TaskError(
                [Issue(code="no_positions", message=f"trajectory {node.uuid} has no positions")],
                status=409,
            )
        positions = node.get_array("positions")
        n_frames, natoms = positions.shape[0], positions.shape[1]
        shown = _frame_indices(n_frames, params.max_frames)
        symbols = list(node.base.attributes.get("symbols", []))
        cells = node.get_array("cells") if "cells" in names else None
        series = _series(node, n_frames)
        summary = {
            "uuid": node.uuid,
            "cite": _cite(node),
            "formula": _formula(symbols),
            "natoms": natoms,
            "n_frames": n_frames,
            "n_frames_shown": len(shown),
            "periodic": bool(cells is not None and np.any(cells)),
            "series": sorted(series),
            "display_only": DISPLAY_ONLY,
        }
        if len(shown) * natoms > MAX_SITES:
            return {
                "too_large": True,
                "notice": TOO_LARGE_NOTICE,
                # no route serves the raw node yet, so there is nothing to link to
                "download_url": None,
                "summary": {
                    **summary,
                    "n_frames_shown": 0,
                    "max_frames_that_fit": MAX_SITES // natoms if natoms else 0,
                },
            }
        species = [[{"element": symbol, "occu": 1}] for symbol in symbols]
        pbc = [bool(p) for p in node.base.attributes.get("pbc", (False, False, False))]
        steps = node.get_array("steps") if "steps" in names else np.arange(n_frames)
        frames = []
        for i in shown:
            cell = cells[i] if cells is not None else np.zeros((3, 3))
            metadata = {
                key: round(float(values[i]), FRAME_DECIMALS)
                for key, values in series.items()
                if math.isfinite(float(values[i]))
            }
            frames.append(
                {
                    "structure": _structure_json(species, positions[i], cell, pbc, FRAME_DECIMALS),
                    "step": int(steps[i]),
                    "metadata": metadata,
                }
            )
        return {
            "trajectory": {"frames": frames, "metadata": {"source": node.uuid}},
            "summary": summary,
        }
