import threading

import httpx
import numpy as np
import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import calcfunction
from aiida.orm import CalcFunctionNode
from ase import Atoms
from pymatgen.core import Lattice, Structure

from aiida_tasks.models import MpIdSource, StepRef, TaskError
from aiida_tasks.resolved import ResolvedStructure, supercell
from aiida_tasks.structure import (
    derived_node,
    fetch_mp_structure,
    materialise_structure,
    resolve_node_structure,
    resolve_structure,
    structure_from_node,
    to_structure_data,
)
from aiida_tasks.task import PredictedStructure, scaled_prediction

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


def _repeat(repeats):
    """The `derive` argument of resolve_structure: the `repeats` supercell."""
    return lambda atoms: supercell(atoms, repeats)


def _derived(parent, repeats):
    """The node the kernel stores for the `repeats` supercell of a stored `parent`."""
    return derived_node(parent, supercell(parent.get_ase(), repeats))


def test_resolve_cif_ordered():
    resolved = resolve_structure({"cif": SI_CIF})
    assert isinstance(resolved, ResolvedStructure)
    assert resolved.atoms.get_chemical_formula() == "Si2"
    assert resolved.source == {"cif": SI_CIF}
    assert resolved.summary["natoms"] == 2
    assert resolved.summary["derivation"] is None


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
    resolved = resolve_structure({"uuid": "x"}, _repeat((2, 1, 1)), uuid_loader=lambda _: original)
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
        "derivation": {"label": "supercell", "parameters": {"repeats": [2, 1, 1]}},
    }


@pytest.mark.parametrize("repeats", [(1, 1), (0, 1, 1), (1, 1, 1.5), (True, 1, 1)])
def test_invalid_supercell_rejected(repeats):
    with pytest.raises(TaskError) as exc:
        resolve_structure({"uuid": "x"}, _repeat(repeats), uuid_loader=lambda _: _si_atoms())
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

    resolved = resolve_structure({"mp_id": "mp-149"}, _repeat((1, 1, 2)), mp_fetcher=fetcher)
    assert calls == ["mp-149"]
    assert resolved.source == {"mp_id": "mp-149"}
    assert resolved.summary["derivation"]["parameters"] == {"repeats": [1, 1, 2]}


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
    resolved = resolve_structure({"uuid": node.uuid}, _repeat((1, 2, 1)))
    assert resolved.summary["natoms"] == 4
    assert resolved.summary["derivation"]["parameters"] == {"repeats": [1, 2, 1]}


def test_uuid_default_loader_unknown_uuid(aiida_profile):
    with pytest.raises(TaskError) as exc:
        resolve_structure({"uuid": "00000000-0000-0000-0000-000000000000"})
    assert _issue_codes(exc) == ["uuid_not_found"]


def test_to_structure_data_fidelity(aiida_profile):
    resolved = resolve_structure({"cif": SI_CIF}, _repeat((1, 2, 1)))
    data = to_structure_data(resolved)
    assert not data.is_stored
    back = data.get_ase()
    assert list(back.get_chemical_symbols()) == list(resolved.atoms.get_chemical_symbols())
    assert np.allclose(back.positions, resolved.atoms.positions)
    assert np.allclose(back.cell[:], resolved.atoms.cell[:])
    assert list(back.pbc) == list(resolved.atoms.pbc)


@calcfunction
def _stub_producer(structure: orm.StructureData) -> orm.StructureData:
    return orm.StructureData(ase=structure.get_ase())


def _structure_count() -> int:
    return orm.QueryBuilder().append(orm.StructureData).count()


def _creator_and_inputs(node):
    creator = node.base.links.get_incoming(link_type=LinkType.CREATE).one().node
    return creator, creator.base.links.get_incoming(link_type=LinkType.INPUT_CALC).all_nodes()


def _stored_si(atoms: Atoms | None = None) -> orm.StructureData:
    return orm.StructureData(ase=atoms if atoms is not None else _si_atoms()).store()


def test_step_ref_source_rejected():
    for source in (StepRef(step=0, output="structure"), {"step": 0, "output": "structure"}):
        with pytest.raises(TaskError) as exc:
            resolve_structure(source)
        assert _issue_codes(exc) == ["step_ref_unresolved"]


def test_structure_input_model_accepted():
    resolved = resolve_structure(MpIdSource(mp_id="mp-149"), mp_fetcher=lambda _: _si_atoms())
    assert resolved.source == {"mp_id": "mp-149"}
    assert resolved.summary["natoms"] == 2


def test_resolved_keeps_base_and_derivation():
    resolved = resolve_structure({"cif": SI_CIF}, _repeat((2, 1, 1)))
    assert len(resolved.base_atoms) == 2
    assert resolved.derivation.label == "supercell"
    assert resolved.derivation.parameters == {"repeats": [2, 1, 1]}
    assert len(resolved.atoms) == 4
    assert resolved.derivation.atoms is resolved.atoms


def test_derived_node_identity_stores_nothing(aiida_profile):
    parent = _stored_si()
    before = _structure_count()
    assert derived_node(parent, None).uuid == parent.uuid
    assert supercell(parent.get_ase(), (1, 1, 1)) is None
    assert _structure_count() == before


def test_derived_node_linked_to_parent_by_provenance(aiida_profile):
    parent = _stored_si()
    derived = _derived(parent, (2, 1, 1))
    assert derived.is_stored and derived.uuid != parent.uuid
    creator, inputs = _creator_and_inputs(derived)
    assert isinstance(creator, CalcFunctionNode)
    assert parent.uuid in {node.uuid for node in inputs}
    assert len(derived.get_ase()) == 4
    assert np.allclose(derived.get_ase().cell[0], [10.86, 0, 0])


def test_derived_node_records_label_and_parameters_as_provenance(aiida_profile):
    parent = _stored_si()
    derived = _derived(parent, (2, 1, 1))
    creator, inputs = _creator_and_inputs(derived)
    assert creator.process_label == "supercell"
    assert creator.base.attributes.get("function_name") == "derive_structure"
    assert creator.is_finished_ok and creator.is_sealed
    input_labels = {
        link.link_label: link.node
        for link in creator.base.links.get_incoming(link_type=LinkType.INPUT_CALC).all()
    }
    assert set(input_labels) == {"structure", "parameters"}
    assert input_labels["structure"].uuid == parent.uuid
    assert input_labels["parameters"].get_dict() == {"repeats": [2, 1, 1]}


def _in_thread(fn, *args):
    outcome = {}

    def target():
        try:
            outcome["value"] = fn(*args)
        except BaseException as exc:  # re-raised on the calling thread below
            outcome["error"] = exc

    thread = threading.Thread(target=target)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def test_derived_node_and_materialise_work_off_the_main_thread(aiida_profile):
    from aiida.manage import get_manager

    storage = get_manager().get_profile_storage()

    def on_worker():
        # The default user is cached on the storage and bound to the session that loaded it.
        # Clear it so this thread loads its own, and clear it again on exit for the main thread.
        storage.reset_default_user()
        try:
            parent = _stored_si()
            derived = _derived(parent, (2, 1, 1))
            _, inputs = _creator_and_inputs(derived)
            assert parent.uuid in {node.uuid for node in inputs}
            assert len(derived.get_ase()) == 4
            resolved = resolve_structure({"cif": SI_CIF}, _repeat((1, 2, 1)))
            return materialise_structure(resolved).get_ase()
        finally:
            storage.reset_default_user()

    assert len(_in_thread(on_worker)) == 4


def test_derivation_error_propagates_from_thread():
    with pytest.raises(TaskError) as exc:
        _in_thread(supercell, _si_atoms(), (0, 1, 1))
    assert _issue_codes(exc) == ["invalid_supercell"]


def test_derived_node_matches_resolve_structure(aiida_profile):
    resolved = resolve_structure({"cif": SI_CIF}, _repeat((2, 1, 2)))
    base = to_structure_data(resolve_structure({"cif": SI_CIF})).store()
    back = _derived(base, (2, 1, 2)).get_ase()
    assert list(back.get_chemical_symbols()) == list(resolved.atoms.get_chemical_symbols())
    assert np.allclose(back.positions, resolved.atoms.positions)
    assert np.allclose(back.cell[:], resolved.atoms.cell[:])


@pytest.mark.parametrize("repeats", [(1, 1, 1), (2, 1, 1), (2, 1, 2)])
def test_scaled_prediction_matches_resolved_structure(repeats):
    base = resolve_structure({"cif": SI_CIF})
    predicted = PredictedStructure(natoms=2, cell=base.summary["cell"])
    resolved = resolve_structure({"cif": SI_CIF}, _repeat(repeats))
    scaled = scaled_prediction(predicted, repeats)
    assert scaled.natoms == resolved.summary["natoms"]
    assert np.allclose(scaled.cell, resolved.summary["cell"])


@pytest.mark.parametrize("repeats", [(1, 1, 1), (2, 1, 1), (2, 1, 2)])
def test_scaled_prediction_symbols_match_derived_node(aiida_profile, repeats):
    base_atoms = Atoms(
        "SiGe", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0]], cell=[5.43] * 3, pbc=True
    )
    base = resolve_structure({"uuid": "x"}, uuid_loader=lambda _: base_atoms)
    predicted = PredictedStructure(
        natoms=2, cell=base.summary["cell"], symbols=list(base.atoms.get_chemical_symbols())
    )
    derived = _derived(to_structure_data(base).store(), repeats)
    scaled = scaled_prediction(predicted, repeats)
    assert scaled.symbols == list(derived.get_ase().get_chemical_symbols())
    assert len(scaled.symbols) == scaled.natoms


def test_scaled_prediction_without_cell_keeps_no_cell():
    scaled = scaled_prediction(PredictedStructure(natoms=3), (2, 2, 2))
    assert scaled == PredictedStructure(natoms=24, cell=None)


def test_scaled_prediction_rejects_invalid_supercell():
    with pytest.raises(TaskError) as exc:
        scaled_prediction(PredictedStructure(natoms=2), (0, 1, 1))
    assert _issue_codes(exc) == ["invalid_supercell"]


def test_structure_from_node_accepts_structure_and_rejects_others(aiida_profile):
    structure = _stored_si()
    assert structure_from_node(structure).uuid == structure.uuid
    with pytest.raises(TaskError) as exc:
        structure_from_node(orm.Int(3).store())
    assert _issue_codes(exc) == ["output_not_structure"]


def test_resolve_node_structure_applies_derivation(aiida_profile):
    node = _stored_si()
    resolved = resolve_node_structure(node, _repeat((1, 2, 1)))
    assert resolved.summary["natoms"] == 4
    assert resolved.summary["derivation"]["parameters"] == {"repeats": [1, 2, 1]}
    assert resolved.source == {"uuid": node.uuid}


def test_resolve_node_structure_rejects_partial_occupancy(aiida_profile):
    node = orm.StructureData(cell=[[5.43, 0, 0], [0, 5.43, 0], [0, 0, 5.43]])
    node.append_atom(position=(0, 0, 0), symbols=["Si"])
    node.append_atom(position=(2.715, 2.715, 0), symbols=["Si", "Ge"], weights=[0.5, 0.5])
    node.store()
    with pytest.raises(TaskError) as exc:
        resolve_node_structure(node)
    assert _issue_codes(exc) == ["partial_occupancy"]
    with pytest.raises(TaskError) as exc:
        resolve_structure({"uuid": node.uuid})
    assert _issue_codes(exc) == ["partial_occupancy"]


def test_materialise_cif_stores_base_and_derived(aiida_profile):
    resolved = resolve_structure({"cif": SI_CIF}, _repeat((1, 2, 1)))
    before = _structure_count()
    derived = materialise_structure(resolved, extras={"plan_id": "plan_abc"})
    assert _structure_count() == before + 2
    assert np.allclose(derived.get_ase().positions, resolved.atoms.positions)
    creator, inputs = _creator_and_inputs(derived)
    assert creator.process_label == "supercell"
    (base,) = [node for node in inputs if isinstance(node, orm.StructureData)]
    assert len(base.get_ase()) == 2
    assert base.base.extras.get("plan_id") == "plan_abc"


def test_materialise_underived_stores_only_base(aiida_profile):
    resolved = resolve_structure({"mp_id": "mp-149"}, mp_fetcher=lambda _: _si_atoms())
    before = _structure_count()
    stored = materialise_structure(resolved)
    assert _structure_count() == before + 1
    assert len(stored.get_ase()) == 2
    assert not stored.base.links.get_incoming(link_type=LinkType.CREATE).all()


def test_materialise_uuid_reuses_stored_base(aiida_profile):
    node = _stored_si()
    resolved = resolve_structure({"uuid": node.uuid}, _repeat((2, 1, 1)))
    before = _structure_count()
    derived = materialise_structure(resolved)
    assert _structure_count() == before + 1
    _, inputs = _creator_and_inputs(derived)
    assert node.uuid in {n.uuid for n in inputs}
    assert len(derived.get_ase()) == 4


def test_chained_structure_from_producer_output(aiida_profile):
    produced = _stub_producer(structure=_stored_si())
    node = structure_from_node(produced)
    assert resolve_node_structure(node, _repeat((2, 1, 1))).summary["natoms"] == 4
    derived = _derived(node, (2, 1, 1))
    _, inputs = _creator_and_inputs(derived)
    assert produced.uuid in {n.uuid for n in inputs}
