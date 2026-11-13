"""Structure sources (mp_id | cif | uuid) resolved to ase.Atoms, and the kernel's derived nodes.

Resolution stores nothing. `materialise_structure` is the only path that stores a structure for
a step. A derived structure (a supercell, or any `Task.derive_structure` result) is recorded as a
finished calcfunction node built by hand, because AiiDA's own calcfunction runner needs the main
thread and the service runs on a worker thread (handoff D1).
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from aiida import orm
from aiida.common.links import LinkType
from ase import Atoms
from pydantic import BaseModel

from aiida_tasks.models import Issue, StepRef, StructureInput, TaskError
from aiida_tasks.resolved import Derivation, ResolvedStructure

if TYPE_CHECKING:
    from aiida_tasks.task import Task

MP_SUMMARY_URL = "https://api.materialsproject.org/materials/summary/"
MP_API_KEY_ENV = "MP_API_KEY"
MP_ID_PATTERN = re.compile(r"^[A-Za-z]+-\d+$")
DISORDER_TAGS = ("_atom_site_disorder_group", "_atom_site_disorder_assembly")
DERIVE_FUNCTION = "derive_structure"

Deriver = Callable[[Atoms], Derivation | None]


def resolve_structure(
    source: StructureInput | dict[str, Any],
    derive: Deriver | None = None,
    *,
    mp_fetcher: Callable[[str], Any] | None = None,
    uuid_loader: Callable[[str], Any] | None = None,
) -> ResolvedStructure:
    """Resolve one structure source, then apply `derive` to its atoms.

    `derive(atoms)` is the step's `derive_structure` (see `derive_for`); None keeps the source.
    `mp_fetcher(mp_id)` and `uuid_loader(uuid)` return ase.Atoms or pymatgen Structure
    (MP only). Defaults: httpx against the MP API (key from `MP_API_KEY`) and the
    stored StructureData. Raises TaskError for invalid sources, partial occupancy or
    disorder, empty or non-3D structures, and failing derivations. A StepRef is rejected:
    the kernel resolves it at advance time with `resolve_node_structure`.
    """
    source = _source_dict(source)
    kind = _source_kind(source)
    if kind == "mp_id":
        raw = (mp_fetcher or fetch_mp_structure)(source["mp_id"])
    elif kind == "cif":
        raw = parse_cif(source["cif"])
    else:
        raw = (uuid_loader or load_structure_node)(source["uuid"])
    base = _as_atoms(raw)
    if len(base) == 0:
        raise TaskError([Issue(code="empty_structure", message="The structure has no atoms.")])
    if base.cell.rank != 3:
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
    derivation = None if derive is None else derive(base)
    atoms = base if derivation is None else derivation.atoms
    summary = {
        "formula": atoms.get_chemical_formula(),
        "natoms": len(atoms),
        "cell": [[float(x) for x in row] for row in atoms.cell[:]],
        "pbc": [bool(p) for p in atoms.pbc],
        "derivation": None if derivation is None else derivation.record(),
    }
    return ResolvedStructure(
        atoms=atoms,
        source=dict(source),
        summary=summary,
        base_atoms=base,
        derivation=derivation,
    )


def resolve_node_structure(node: Any, derive: Deriver | None = None) -> ResolvedStructure:
    """Resolve a stored StructureData (a step output or a uuid), then apply `derive`.

    Used at advance time to re-check the limits against the real structure.
    """
    structure = structure_from_node(node)
    return resolve_structure(
        {"uuid": structure.uuid},
        derive,
        uuid_loader=lambda _: _stored_atoms(structure),
    )


def derive_for(task: Task, inputs: BaseModel, atoms: Atoms) -> Derivation | None:
    """The task's `derive_structure` on `atoms`. A plugin exception becomes a `derive_failed`
    TaskError, as a failing predict does, so one bad derivation cannot take the worker down."""
    try:
        return task.derive_structure(atoms, inputs)
    except TaskError:
        raise
    except Exception as exc:
        raise TaskError(
            [
                Issue(
                    code="derive_failed",
                    message=f"The structure derivation raised {type(exc).__name__}: {exc}",
                    field="structure",
                )
            ]
        ) from exc


def structure_from_node(node: Any) -> orm.StructureData:
    """Return `node` if it is a StructureData; otherwise TaskError `output_not_structure`."""
    if not isinstance(node, orm.StructureData):
        raise TaskError(
            [
                Issue(
                    code="output_not_structure",
                    message=f"The output is a {type(node).__name__}, not a StructureData.",
                    field="structure",
                    hint="Chain only outputs of type StructureData.",
                )
            ]
        )
    return node


def derived_node(parent: Any, derivation: Derivation | None) -> orm.StructureData:
    """The derived structure of a stored parent, as a node linked to it by provenance.

    The node is created by a finished calcfunction node named by `derivation.label`, whose inputs
    are `parent` (label `structure`) and the derivation's parameters as a Dict (label
    `parameters`). A None derivation returns `parent` itself and stores nothing.
    """
    structure = structure_from_node(parent)
    if derivation is None:
        return structure
    return _record_derivation(structure, derivation)


def materialise_structure(
    resolved: ResolvedStructure, *, extras: dict[str, Any] | None = None
) -> orm.StructureData:
    """Store what a step needs and return its StructureData, derived when it has a derivation.

    A uuid source reuses the stored node as the base. Other sources store their base atoms, with
    `extras` set on that base. The derivation is then recorded with `derived_node`.
    """
    if "uuid" in resolved.source:
        base = _load_structure(resolved.source["uuid"])
    else:
        base_atoms = resolved.base_atoms if resolved.base_atoms is not None else resolved.atoms
        base = orm.StructureData(ase=base_atoms)
        for key, value in (extras or {}).items():
            base.base.extras.set(key, value)
        base.store()
    return derived_node(base, resolved.derivation)


def _record_derivation(parent: orm.StructureData, derivation: Derivation) -> orm.StructureData:
    """Store the derived structure and the finished calcfunction node that produced it.

    Same graph as an AiiDA calcfunction run: INPUT_CALC links labelled by argument, a CREATE
    link labelled `result`, and a sealed node. Order matters: the calc must be stored before
    its CREATE link is added, and sealed last, because a sealed node takes no outgoing links.
    """
    parameters = orm.Dict(dict=dict(derivation.parameters)).store()
    calc = orm.CalcFunctionNode()
    calc.set_process_type(f"{__name__}.{DERIVE_FUNCTION}")
    calc.set_process_label(derivation.label)
    calc.set_process_state("finished")
    calc.set_exit_status(0)
    calc.base.attributes.set_many(
        {"function_name": DERIVE_FUNCTION, "function_namespace": __name__}
    )
    calc.base.links.add_incoming(parent, link_type=LinkType.INPUT_CALC, link_label="structure")
    calc.base.links.add_incoming(
        parameters, link_type=LinkType.INPUT_CALC, link_label="parameters"
    )
    calc.store()
    derived = orm.StructureData(ase=derivation.atoms)
    derived.base.links.add_incoming(calc, link_type=LinkType.CREATE, link_label="result")
    derived.store()
    calc.seal()
    return derived


def to_structure_data(resolved: ResolvedStructure) -> Any:
    """Build an unstored aiida StructureData with the same symbols, order, cell and pbc."""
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
    return _stored_atoms(_load_structure(uuid))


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


def _load_structure(uuid: str) -> orm.StructureData:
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
    return node


def _stored_atoms(node: orm.StructureData) -> Atoms:
    if any(kind.is_alloy or kind.has_vacancies for kind in node.kinds):
        raise _partial_occupancy_error()
    return node.get_ase()


def _source_dict(source: Any) -> dict[str, Any]:
    if isinstance(source, StepRef) or (
        isinstance(source, dict) and set(source) == {"step", "output"}
    ):
        raise TaskError(
            [
                Issue(
                    code="step_ref_unresolved",
                    message="A structure from an earlier step is resolved when the plan advances.",
                    field="structure",
                    hint="Give mp_id, cif or uuid here; chained structures resolve at advance.",
                )
            ]
        )
    if isinstance(source, BaseModel):
        return source.model_dump(mode="json")
    return source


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
