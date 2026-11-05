import httpx
import numpy as np
import pytest
from ase import Atoms
from pymatgen.core import Lattice, Structure

from aiida_tasks.models import TaskError
from aiida_tasks.structure import (
    ResolvedStructure,
    fetch_mp_structure,
    resolve_structure,
    to_structure_data,
)

SI_CIF = """data_si
_cell_length_a 5.43
_cell_length_b 5.43
_cell_length_c 5.43
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Si1 Si 0.0 0.0 0.0 1
Si2 Si 0.5 0.5 0.0 1
"""

PARTIAL_CIF = SI_CIF.replace("Si2 Si 0.5 0.5 0.0 1", "Si2 Si 0.5 0.5 0.0 0.5")

DISORDER_SITE_CIF = SI_CIF.replace(
    "Si2 Si 0.5 0.5 0.0 1",
    "Si2 Si 0.5 0.5 0.0 0.5\nGe2 Ge 0.5 0.5 0.0 0.5",
)

DISORDER_TAG_CIF = """data_si
_cell_length_a 5.43
_cell_length_b 5.43
_cell_length_c 5.43
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_disorder_group
Si1 Si 0.0 0.0 0.0 1 1
Si2 Si 0.5 0.5 0.0 1 2
"""


def _si_atoms() -> Atoms:
    return Atoms(
        "Si2",
        scaled_positions=[[0, 0, 0], [0.5, 0.5, 0]],
        cell=[5.43, 5.43, 5.43],
        pbc=True,
    )


def _issue_codes(exc: pytest.ExceptionInfo[TaskError]) -> list[str]:
    return [i.code for i in exc.value.issues]


def test_resolve_cif_ordered():
    resolved = resolve_structure({"cif": SI_CIF})
    assert isinstance(resolved, ResolvedStructure)
    assert resolved.atoms.get_chemical_formula() == "Si2"
    assert resolved.source == {"cif": SI_CIF}
    assert resolved.summary["natoms"] == 2
    assert resolved.summary["supercell"] == [1, 1, 1]


@pytest.mark.parametrize("cif", [PARTIAL_CIF, DISORDER_SITE_CIF, DISORDER_TAG_CIF])
def test_partial_occupancy_and_disorder_rejected_with_hint(cif):
    with pytest.raises(TaskError) as exc:
        resolve_structure({"cif": cif})
    issue = exc.value.issues[0]
    assert issue.code == "partial_occupancy"
    assert issue.hint


def test_partial_occupancy_from_fetcher_rejected():
    ordered = Structure(
        Lattice.cubic(5.43), ["Si", "Ge"], [[0, 0, 0], [0.5, 0.5, 0]], coords_are_cartesian=False
    )
    disordered = Structure(
        Lattice.cubic(5.43),
        [{"Si": 0.5, "Ge": 0.5}, "Si"],
        [[0, 0, 0], [0.5, 0.5, 0]],
    )
    assert resolve_structure({"mp_id": "mp-1"}, mp_fetcher=lambda _: ordered).summary["natoms"] == 2
    with pytest.raises(TaskError) as exc:
        resolve_structure({"mp_id": "mp-1"}, mp_fetcher=lambda _: disordered)
    assert _issue_codes(exc) == ["partial_occupancy"]


def test_malformed_cif_rejected():
    with pytest.raises(TaskError) as exc:
        resolve_structure({"cif": "this is not a cif"})
    assert _issue_codes(exc) == ["invalid_cif"]


def test_empty_structure_rejected():
    with pytest.raises(TaskError) as exc:
        resolve_structure({"uuid": "x"}, uuid_loader=lambda _: Atoms(cell=[5, 5, 5], pbc=True))
    assert _issue_codes(exc) == ["empty_structure"]


def test_non_3d_cell_rejected():
    molecule = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.7]])
    with pytest.raises(TaskError) as exc:
        resolve_structure({"uuid": "x"}, uuid_loader=lambda _: molecule)
    assert _issue_codes(exc) == ["non_3d_cell"]


def test_supercell_keeps_atom_order():
    original = _si_atoms()
    resolved = resolve_structure({"uuid": "x"}, (2, 1, 1), uuid_loader=lambda _: original)
    atoms = resolved.atoms
    assert len(atoms) == 4
    assert atoms.get_chemical_formula() == "Si4"
    assert np.allclose(atoms.cell[0], [10.86, 0, 0])
    assert np.allclose(atoms.positions[:2], original.positions)
    assert np.allclose(atoms.positions[2:], original.positions + [5.43, 0, 0])
    assert resolved.summary == {
        "formula": "Si4",
        "natoms": 4,
        "cell": [[10.86, 0, 0], [0, 5.43, 0], [0, 0, 5.43]],
        "pbc": [True, True, True],
        "supercell": [2, 1, 1],
    }


@pytest.mark.parametrize("supercell", [(1, 1), (0, 1, 1), (1, 1, 1.5), (True, 1, 1)])
def test_invalid_supercell_rejected(supercell):
    with pytest.raises(TaskError) as exc:
        resolve_structure({"uuid": "x"}, supercell, uuid_loader=lambda _: _si_atoms())
    assert _issue_codes(exc) == ["invalid_supercell"]


@pytest.mark.parametrize(
    "source",
    [{}, {"mp_id": "mp-13", "cif": SI_CIF}, {"formula": "Si"}, {"mp_id": "../etc"}],
)
def test_invalid_source_rejected(source):
    with pytest.raises(TaskError) as exc:
        resolve_structure(source, mp_fetcher=lambda _: _si_atoms())
    assert _issue_codes(exc) == ["invalid_source"]


def test_mp_fetcher_injection_no_network(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("network must not be used when a fetcher is injected")

    monkeypatch.setattr(httpx, "get", no_network)
    calls = []

    def fetcher(mp_id):
        calls.append(mp_id)
        return _si_atoms()

    resolved = resolve_structure({"mp_id": "mp-149"}, (1, 1, 2), mp_fetcher=fetcher)
    assert calls == ["mp-149"]
    assert resolved.source == {"mp_id": "mp-149"}
    assert resolved.summary["supercell"] == [1, 1, 2]


def test_default_mp_fetch_parses_api_response(monkeypatch):
    structure = Structure(Lattice.cubic(5.43), ["Si", "Si"], [[0, 0, 0], [0.5, 0.5, 0]])
    seen = {}

    def fake_get(url, params, headers, timeout):
        seen.update(url=url, params=params, headers=headers)
        request = httpx.Request("GET", url)
        return httpx.Response(
            200,
            json={"data": [{"structure": structure.as_dict()}]},
            request=request,
        )

    monkeypatch.setenv("MP_API_KEY", "secret-key")
    monkeypatch.setattr(httpx, "get", fake_get)
    fetched = fetch_mp_structure("mp-149")
    assert seen["url"] == "https://api.materialsproject.org/materials/summary/"
    assert seen["params"] == {"material_ids": "mp-149", "_fields": "structure"}
    assert seen["headers"] == {"X-API-KEY": "secret-key"}
    assert fetched.composition.reduced_formula == "Si"


def test_mp_missing_key_rejected(monkeypatch):
    monkeypatch.delenv("MP_API_KEY", raising=False)
    with pytest.raises(TaskError) as exc:
        fetch_mp_structure("mp-149")
    assert _issue_codes(exc) == ["mp_api_key_missing"]


def test_uuid_loader_injection():
    seen = []

    def loader(uuid):
        seen.append(uuid)
        return _si_atoms()

    resolved = resolve_structure({"uuid": "abc-123"}, uuid_loader=loader)
    assert seen == ["abc-123"]
    assert resolved.summary["formula"] == "Si2"


def test_uuid_default_loader_reads_stored_structure(aiida_profile):
    from aiida import orm

    node = orm.StructureData(ase=_si_atoms()).store()
    resolved = resolve_structure({"uuid": node.uuid}, (1, 2, 1))
    assert resolved.summary["natoms"] == 4
    assert resolved.summary["supercell"] == [1, 2, 1]


def test_uuid_default_loader_unknown_uuid(aiida_profile):
    with pytest.raises(TaskError) as exc:
        resolve_structure({"uuid": "00000000-0000-0000-0000-000000000000"})
    assert _issue_codes(exc) == ["uuid_not_found"]


def test_to_structure_data_fidelity(aiida_profile):
    resolved = resolve_structure({"cif": SI_CIF}, (1, 2, 1))
    data = to_structure_data(resolved)
    assert not data.is_stored
    back = data.get_ase()
    assert list(back.get_chemical_symbols()) == list(resolved.atoms.get_chemical_symbols())
    assert np.allclose(back.positions, resolved.atoms.positions)
    assert np.allclose(back.cell[:], resolved.atoms.cell[:])
    assert list(back.pbc) == list(resolved.atoms.pbc)
