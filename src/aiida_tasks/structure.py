"""Structure sources (mp_id | cif | uuid) resolved to a supercelled ase.Atoms. No nodes stored."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ase import Atoms

from aiida_tasks.models import Issue, TaskError

MP_SUMMARY_URL = "https://api.materialsproject.org/materials/summary/"
MP_API_KEY_ENV = "MP_API_KEY"
MP_ID_PATTERN = re.compile(r"^[A-Za-z]+-\d+$")
DISORDER_TAGS = ("_atom_site_disorder_group", "_atom_site_disorder_assembly")


@dataclass
class ResolvedStructure:
    atoms: Atoms  # after the supercell, atom order preserved
    source: dict[str, Any]  # the original tagged-union source, kept for reproducibility
    summary: dict[str, Any] = field(default_factory=dict)  # formula, natoms, cell, pbc, supercell


def resolve_structure(
    source: dict[str, Any],
    supercell: Sequence[int] = (1, 1, 1),
    *,
    mp_fetcher: Callable[[str], Any] | None = None,
    uuid_loader: Callable[[str], Any] | None = None,
) -> ResolvedStructure:
    """Resolve one tagged-union source into a supercelled structure.

    `mp_fetcher(mp_id)` and `uuid_loader(uuid)` return ase.Atoms or pymatgen Structure
    (MP only). Defaults: httpx against the MP API (key from `MP_API_KEY`) and the
    stored StructureData. Raises TaskError for invalid sources, partial occupancy or
    disorder, empty or non-3D structures, and invalid supercells.
    """
    kind = _source_kind(source)
    repeats = _validate_supercell(supercell)
    if kind == "mp_id":
        raw = (mp_fetcher or fetch_mp_structure)(source["mp_id"])
    elif kind == "cif":
        raw = parse_cif(source["cif"])
    else:
        raw = (uuid_loader or load_structure_node)(source["uuid"])
    atoms = _as_atoms(raw)
    if len(atoms) == 0:
        raise TaskError([Issue(code="empty_structure", message="The structure has no atoms.")])
    if atoms.cell.rank != 3:
        raise TaskError(
            [
                Issue(
                    code="non_3d_cell",
                    message="The structure does not have a 3D unit cell.",
                    field=kind,
                    hint="Provide a periodic crystal structure with three non-degenerate "
                    "lattice vectors.",
                )
            ]
        )
    atoms = atoms.repeat(repeats)
    summary = {
        "formula": atoms.get_chemical_formula(),
        "natoms": len(atoms),
        "cell": [[float(x) for x in row] for row in atoms.cell[:]],
        "pbc": [bool(p) for p in atoms.pbc],
        "supercell": list(repeats),
    }
    return ResolvedStructure(atoms=atoms, source=dict(source), summary=summary)


def to_structure_data(resolved: ResolvedStructure) -> Any:
    """Build an unstored aiida StructureData with the same symbols, order, cell and pbc."""
    from aiida import orm

    return orm.StructureData(ase=resolved.atoms)


def fetch_mp_structure(mp_id: str) -> Any:
    """Fetch the MP structure as a pymatgen Structure. Reads the API key from `MP_API_KEY`."""
    import httpx
    from pymatgen.core import Structure

    key = os.environ.get(MP_API_KEY_ENV)
    if not key:
        raise TaskError(
            [
                Issue(
                    code="mp_api_key_missing",
                    message="No Materials Project API key is configured.",
                    hint=f"Set the {MP_API_KEY_ENV} environment variable.",
                )
            ]
        )
    try:
        response = httpx.get(
            MP_SUMMARY_URL,
            params={"material_ids": mp_id, "_fields": "structure"},
            headers={"X-API-KEY": key},
            timeout=30.0,
        )
    except httpx.HTTPError as exc:
        raise TaskError(
            [Issue(code="mp_unreachable", message=f"Materials Project request failed: {exc}")]
        ) from exc
    if response.status_code != 200:
        raise TaskError(
            [
                Issue(
                    code="mp_error",
                    message=f"Materials Project returned HTTP {response.status_code} for {mp_id}.",
                )
            ]
        )
    data = response.json().get("data", [])
    if not data:
        raise TaskError(
            [
                Issue(
                    code="mp_not_found",
                    message=f"Materials Project has no material {mp_id}.",
                    field="mp_id",
                )
            ]
        )
    return Structure.from_dict(data[0]["structure"])


def load_structure_node(uuid: str) -> Atoms:
    """Load a stored StructureData by UUID on the calling thread and return its ase.Atoms."""
    from aiida import orm
    from aiida.common import exceptions

    try:
        node = orm.load_node(uuid=uuid)
    except (exceptions.NotExistent, exceptions.MultipleObjectsError, ValueError) as exc:
        raise TaskError(
            [Issue(code="uuid_not_found", message=f"No node with UUID {uuid}.", field="uuid")]
        ) from exc
    if not isinstance(node, orm.StructureData):
        raise TaskError(
            [
                Issue(
                    code="uuid_not_structure",
                    message=f"Node {uuid} is not a StructureData.",
                    field="uuid",
                )
            ]
        )
    return node.get_ase()


def parse_cif(text: str) -> Any:
    """Parse CIF text with pymatgen. Rejects occupancy < 1 and disorder tags."""
    from pymatgen.io.cif import CifParser

    try:
        parser = CifParser.from_str(text)
        _check_cif_disorder(parser.as_dict())
        structures = parser.parse_structures(primitive=False)
    except TaskError:
        raise
    except Exception as exc:  # pymatgen raises varied errors on malformed CIF text
        raise TaskError(
            [Issue(code="invalid_cif", message=f"Could not parse CIF: {exc}", field="cif")]
        ) from exc
    if len(structures) != 1:
        raise TaskError(
            [
                Issue(
                    code="invalid_cif",
                    message=f"Expected one structure in the CIF, found {len(structures)}.",
                    field="cif",
                    hint="Upload a CIF with a single data block.",
                )
            ]
        )
    return structures[0]


def _source_kind(source: Any) -> str:
    if not isinstance(source, dict) or len(source) != 1:
        raise TaskError(
            [
                Issue(
                    code="invalid_source",
                    message="A structure source must have exactly one of mp_id, cif, uuid.",
                    field="structure",
                )
            ]
        )
    (kind,) = source
    if kind not in ("mp_id", "cif", "uuid") or not isinstance(source[kind], str):
        raise TaskError(
            [
                Issue(
                    code="invalid_source",
                    message=f"Unknown or non-string structure source {kind!r}.",
                    field="structure",
                    hint="Use {'mp_id': 'mp-13'}, {'cif': '<text>'} or {'uuid': '<uuid>'}.",
                )
            ]
        )
    if kind == "mp_id" and not MP_ID_PATTERN.match(source["mp_id"]):
        raise TaskError(
            [
                Issue(
                    code="invalid_source",
                    message=f"Malformed Materials Project id {source['mp_id']!r}.",
                    field="mp_id",
                    hint="Use an id such as 'mp-13'.",
                )
            ]
        )
    return kind


def _validate_supercell(supercell: Sequence[int]) -> tuple[int, int, int]:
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


def _as_atoms(raw: Any) -> Atoms:
    from pymatgen.core import Structure

    if isinstance(raw, Structure):
        if not raw.is_ordered:
            raise _partial_occupancy_error()
        from pymatgen.io.ase import AseAtomsAdaptor

        return AseAtomsAdaptor.get_atoms(raw)
    if isinstance(raw, Atoms):
        return raw
    raise TaskError(
        [Issue(code="invalid_structure", message="The source did not yield a structure.")]
    )


def _check_cif_disorder(cif_dict: dict[str, Any]) -> None:
    for block in cif_dict.values():
        if not isinstance(block, dict):
            continue
        if any(_has_partial(v) for v in _as_list(block.get("_atom_site_occupancy"))):
            raise _partial_occupancy_error()
        for tag in DISORDER_TAGS:
            if any(str(v) not in (".", "?") for v in _as_list(block.get(tag))):
                raise _partial_occupancy_error()


def _has_partial(value: Any) -> bool:
    try:
        return float(re.sub(r"\(.*\)$", "", str(value))) < 1.0
    except ValueError:
        return False


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, list) else [value]


def _partial_occupancy_error() -> TaskError:
    return TaskError(
        [
            Issue(
                code="partial_occupancy",
                message="The structure has partial occupancy or disordered sites.",
                field="structure",
                hint="Provide an ordered structure: choose one species per site, for example "
                "from the most abundant component, and remove the other disorder entries.",
            )
        ]
    )
