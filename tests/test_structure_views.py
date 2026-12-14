"""The `structure` and `trajectory` views: payload shape for matterviz, bounds and summaries."""

from __future__ import annotations

import json
import tomllib
from importlib import import_module
from pathlib import Path

import anyio
import numpy as np
import pytest
from aiida import orm
from ase.build import bulk
from mcp import Client
from pydantic import ValidationError
from test_mcp import FakeBackend

from aiida_tasks.registry import Registry, ViewRegistry
from aiida_tasks.results import Results
from aiida_tasks.task import View
from aiida_tasks.tasks import structure_views
from aiida_tasks.tasks.structure_views import (
    StructureView,
    TrajectoryParams,
    TrajectoryView,
)
from aiida_tasks.transports.mcp import TEXT_LIMIT_BYTES, build_mcp

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


class _EntryPoint:
    def __init__(self, name, target):
        self.name, self.dist, self._target = name, None, target

    def load(self):
        return self._target


def _size(payload) -> int:
    return len(json.dumps(payload, separators=(",", ":")))


def _silicon() -> orm.StructureData:
    return orm.StructureData(ase=bulk("Si", "diamond", a=5.43)).store()


def _trajectory(n_frames=100, natoms=64, extra=None, cells=True, times=False) -> orm.TrajectoryData:
    rng = np.random.default_rng(1)
    base = rng.uniform(0, 11.28, size=(natoms, 3))
    positions = base[None] + rng.normal(scale=0.05, size=(n_frames, natoms, 3))
    traj = orm.TrajectoryData()
    traj.set_trajectory(
        symbols=["Na", "Cl"] * (natoms // 2),
        positions=positions,
        stepids=np.arange(n_frames) * 10,
        cells=np.tile(np.eye(3) * 11.28, (n_frames, 1, 1)) if cells else None,
        times=np.arange(n_frames) * 0.01 if times else None,
        pbc=(cells, cells, cells),
    )
    for name, values in (extra or {}).items():
        traj.set_array(name, np.asarray(values))
    return traj.store()


def test_structure_payload_has_lattice_species_and_fractional_sites(aiida_profile):
    node = _silicon()

    payload = StructureView().render(node, None)

    structure = payload["structure"]
    assert structure["lattice"]["pbc"] == [True, True, True]
    assert np.allclose(structure["lattice"]["matrix"], np.array(node.cell), atol=1e-6)
    assert [site["species"] for site in structure["sites"]] == [
        [{"element": "Si", "occu": 1.0}]
    ] * 2
    frac = np.array([site["abc"] for site in structure["sites"]])
    cartesian = frac @ np.array(structure["lattice"]["matrix"])
    assert np.allclose(cartesian, [site.position for site in node.sites], atol=1e-5)
    assert all("xyz" not in site for site in structure["sites"])


def test_structure_summary_is_small_and_cites_the_node(aiida_profile):
    node = _silicon()

    summary = StructureView().render(node, None)["summary"]

    assert summary["uuid"] == node.uuid
    assert summary["cite"] == f"[[aiida:{node.uuid}]]"
    assert summary["formula"] == "Si2" and summary["natoms"] == 2
    assert summary["periodic"] is True
    assert summary["display_only"]["citable"] is False
    assert _size(summary) < 1024


def test_a_64_atom_structure_summary_is_small_while_the_payload_is_not(aiida_profile):
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 4))
    node = orm.StructureData(ase=atoms).store()

    payload = StructureView().render(node, None)

    assert len(payload["structure"]["sites"]) == 64
    assert _size(payload["summary"]) < 1024
    assert _size(payload["structure"]) > _size(payload["summary"]) * 5


def test_partial_occupation_becomes_a_species_list(aiida_profile):
    node = orm.StructureData(cell=np.eye(3) * 4.0)
    node.append_atom(position=(0, 0, 0), symbols=("Fe", "Ni"), weights=(0.75, 0.25), name="FeNi")
    node.store()

    sites = StructureView().render(node, None)["structure"]["sites"]

    assert sites[0]["species"] == [
        {"element": "Fe", "occu": 0.75},
        {"element": "Ni", "occu": 0.25},
    ]


def test_a_molecule_without_a_cell_has_cartesian_sites_and_no_lattice(aiida_profile):
    node = orm.StructureData(cell=np.zeros((3, 3)), pbc=(False, False, False))
    node.append_atom(position=(0.0, 0.0, 0.0), symbols="O")
    node.append_atom(position=(0.0, 0.76, 0.59), symbols="H")
    node.store()

    payload = StructureView().render(node, None)

    assert "lattice" not in payload["structure"]
    assert payload["structure"]["sites"][1]["xyz"] == [0.0, 0.76, 0.59]
    assert payload["summary"]["periodic"] is False


def test_trajectory_payload_has_frames_lattice_steps_and_series(aiida_profile):
    energy = -204.8 + np.arange(100) * 0.001
    node = _trajectory(extra={"energy": energy}, times=True)

    payload = TrajectoryView().render(node, None)

    frames = payload["trajectory"]["frames"]
    assert len(frames) == 100
    assert [f["step"] for f in frames[:3]] == [0, 10, 20]
    assert frames[5]["metadata"]["energy"] == pytest.approx(energy[5], abs=1e-5)
    assert frames[5]["metadata"]["time_ps"] == pytest.approx(0.05)
    first = frames[0]["structure"]
    assert len(first["sites"]) == 64
    assert first["lattice"]["pbc"] == [True, True, True]
    assert first["sites"][0]["species"] == [{"element": "Na", "occu": 1}]
    assert first["sites"][1]["species"] == [{"element": "Cl", "occu": 1}]
    position = np.array(first["sites"][0]["abc"]) @ np.array(first["lattice"]["matrix"])
    assert np.allclose(position, node.get_array("positions")[0][0], atol=1e-4)


def test_trajectory_summary_for_100_frames_of_64_atoms_is_small(aiida_profile):
    node = _trajectory(extra={"energy": np.zeros(100)})

    payload = TrajectoryView().render(node, None)

    summary = payload["summary"]
    assert summary["uuid"] == node.uuid and summary["cite"] == f"[[aiida:{node.uuid}]]"
    assert summary["n_frames"] == 100 and summary["n_frames_shown"] == 100
    assert summary["natoms"] == 64 and summary["formula"] == "Cl32Na32"
    assert summary["periodic"] is True
    assert summary["series"] == ["energy"]
    assert _size(summary) < 1024
    assert _size(payload["trajectory"]) > 100 * _size(summary)


def test_only_per_frame_numeric_arrays_become_series(aiida_profile):
    node = _trajectory(
        n_frames=4,
        natoms=4,
        extra={
            "energy": [1.0, 2.0, float("nan"), 4.0],
            "pressure": np.zeros(4),
            "per_atom": np.zeros((4, 4)),
        },
    )

    payload = TrajectoryView().render(node, None)

    series = payload["summary"]["series"]
    assert series == ["energy", "pressure"]
    assert "energy" not in payload["trajectory"]["frames"][2]["metadata"]
    assert payload["trajectory"]["frames"][3]["metadata"]["energy"] == 4.0
    assert "per_atom" not in payload["trajectory"]["frames"][0]["metadata"]


def test_a_trajectory_without_cells_has_no_lattice(aiida_profile):
    node = _trajectory(n_frames=3, natoms=4, cells=False)

    payload = TrajectoryView().render(node, None)

    first = payload["trajectory"]["frames"][0]["structure"]
    assert "lattice" not in first and "xyz" in first["sites"][0]
    assert payload["summary"]["periodic"] is False


def test_max_frames_thins_evenly_and_keeps_the_ends(aiida_profile):
    node = _trajectory(n_frames=101, natoms=4)

    payload = TrajectoryView().render(node, TrajectoryParams(max_frames=11))

    steps = [f["step"] for f in payload["trajectory"]["frames"]]
    assert steps == [i * 100 for i in range(11)]
    assert payload["summary"]["n_frames"] == 101
    assert payload["summary"]["n_frames_shown"] == 11


def test_max_frames_one_keeps_the_first_frame(aiida_profile):
    node = _trajectory(n_frames=5, natoms=4)
    frames = TrajectoryView().render(node, TrajectoryParams(max_frames=1))["trajectory"]["frames"]
    assert [f["step"] for f in frames] == [0]


def test_a_trajectory_over_the_site_limit_carries_a_too_large_flag_instead_of_frames(
    aiida_profile, monkeypatch
):
    monkeypatch.setattr(structure_views, "MAX_SITES", 100)
    node = _trajectory(n_frames=20, natoms=10)

    payload = TrajectoryView().render(node, TrajectoryParams(max_frames=20))

    assert payload["too_large"] is True
    assert payload["notice"] == (
        "Trajectory too large to visualise here. Download it and view locally."
    )
    assert payload["download_url"] is None
    assert "trajectory" not in payload
    summary = payload["summary"]
    assert summary["uuid"] == node.uuid and summary["cite"] == f"[[aiida:{node.uuid}]]"
    assert summary["n_frames"] == 20 and summary["natoms"] == 10
    assert summary["n_frames_shown"] == 0 and summary["max_frames_that_fit"] == 10
    assert _size(payload) < 1024


def test_the_site_limit_counts_the_frames_that_would_be_shown(aiida_profile, monkeypatch):
    monkeypatch.setattr(structure_views, "MAX_SITES", 100)
    node = _trajectory(n_frames=20, natoms=10)

    at_the_limit = TrajectoryView().render(node, TrajectoryParams(max_frames=10))
    over_the_limit = TrajectoryView().render(node, TrajectoryParams(max_frames=11))

    assert "too_large" not in at_the_limit and len(at_the_limit["trajectory"]["frames"]) == 10
    assert over_the_limit["too_large"] is True


def test_a_single_frame_over_the_site_limit_fits_no_frames(aiida_profile, monkeypatch):
    monkeypatch.setattr(structure_views, "MAX_SITES", 5)
    node = _trajectory(n_frames=3, natoms=10)

    payload = TrajectoryView().render(node, TrajectoryParams(max_frames=1))

    assert payload["too_large"] is True and payload["summary"]["max_frames_that_fit"] == 0


def test_trajectory_params_are_bounded():
    with pytest.raises(ValidationError):
        TrajectoryParams(max_frames=0)
    with pytest.raises(ValidationError):
        TrajectoryParams(max_frames=5000)
    with pytest.raises(ValidationError):
        TrajectoryParams(frames=3)
    assert TrajectoryParams().max_frames == structure_views.DEFAULT_MAX_FRAMES


def test_the_views_apply_to_their_node_types_only(aiida_profile):
    structure, trajectory = _silicon(), _trajectory(n_frames=2, natoms=2)
    other = orm.Dict({"a": 1}).store()

    assert StructureView().applies(structure) and not StructureView().applies(trajectory)
    assert TrajectoryView().applies(trajectory) and not TrajectoryView().applies(structure)
    assert not StructureView().applies(other) and not TrajectoryView().applies(other)


def test_results_lists_and_renders_the_views_of_a_node(aiida_profile):
    views = ViewRegistry(
        entries=[
            _EntryPoint("structure", StructureView),
            _EntryPoint("trajectory", TrajectoryView),
        ]
    )
    results = Results(Registry(entries=[]), views)
    structure, trajectory = _silicon(), _trajectory(n_frames=3, natoms=4)

    assert [v.name for v in results.get_result(structure.uuid).views] == ["structure"]
    assert [v.name for v in results.get_result(trajectory.uuid).views] == ["trajectory"]
    rendered = results.get_view(trajectory.uuid, "trajectory", {"max_frames": 2})
    assert len(rendered["trajectory"]["frames"]) == 2


def test_every_view_entry_point_loads_a_named_view():
    with PYPROJECT.open("rb") as handle:
        points = tomllib.load(handle)["project"]["entry-points"]["aiida_tasks.views"]

    assert {"structure", "trajectory", "exafs-series"} <= set(points)
    names = []
    for target in points.values():
        module, _, attribute = target.partition(":")
        cls = getattr(import_module(module), attribute)
        assert issubclass(cls, View)
        names.append(cls.name)
    assert len(names) == len(set(names))
    assert {"structure", "trajectory", "series"} <= set(names)


class _ResultsBackend(FakeBackend):
    """The MCP tools over real nodes: get_result and get_view go through `Results`."""

    def __init__(self, results: Results) -> None:
        super().__init__()
        self.results = results

    def get_result(self, uuid):
        return self.results.get_result(uuid)

    def get_view(self, uuid, name, params=None):
        return self.results.get_view(uuid, name, params)


def _call(backend, tool, arguments):
    async def main():
        async with Client(build_mcp(backend)) as client:
            return await client.call_tool(tool, arguments)

    return anyio.run(main)


@pytest.fixture
def backend(aiida_profile):
    views = ViewRegistry(
        entries=[_EntryPoint("structure", StructureView), _EntryPoint("trajectory", TrajectoryView)]
    )
    return _ResultsBackend(Results(Registry(entries=[]), views))


def test_get_view_text_of_a_100_frame_trajectory_is_small_and_the_viewer_gets_the_frames(backend):
    node = _trajectory(extra={"energy": np.zeros(100)})

    reply = _call(backend, "get_view", {"uuid": node.uuid, "name": "trajectory"})

    assert not reply.is_error
    assert len(reply.structured_content["trajectory"]["frames"]) == 100
    assert _size(reply.structured_content) > 400_000
    text = reply.content[0].text.encode()
    assert len(text) < 1024 < TEXT_LIMIT_BYTES
    assert f"[[aiida:{node.uuid}]]" in reply.content[0].text
    assert '"n_frames": 100' in reply.content[0].text


def test_get_result_of_a_64_atom_structure_draws_it_in_the_viewer_but_not_in_the_text(backend):
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 4))
    node = orm.StructureData(ase=atoms).store()

    reply = _call(backend, "get_result", {"uuid": node.uuid})

    assert not reply.is_error
    assert len(reply.structured_content["structure"]["sites"]) == 64
    assert reply.structured_content["uuid"] == node.uuid
    text = reply.content[0].text
    assert len(text.encode()) < 2048
    assert '"abc"' not in text and '"sites"' not in text
    assert '"formula": "Cu64"' in text


def test_get_result_of_a_trajectory_node_carries_its_frames_to_the_viewer(backend):
    node = _trajectory(n_frames=12, natoms=4)

    reply = _call(backend, "get_result", {"uuid": node.uuid})

    assert len(reply.structured_content["trajectory"]["frames"]) == 12
    assert '"frames"' not in reply.content[0].text


def test_get_view_of_a_too_large_trajectory_says_so_in_text_and_flags_it_for_the_viewer(
    backend, monkeypatch
):
    monkeypatch.setattr(structure_views, "MAX_SITES", 100)
    node = _trajectory(n_frames=30, natoms=10)

    reply = _call(backend, "get_view", {"uuid": node.uuid, "name": "trajectory"})

    assert not reply.is_error
    assert reply.structured_content["too_large"] is True
    assert reply.structured_content["download_url"] is None
    assert "trajectory" not in reply.structured_content
    assert structure_views.TOO_LARGE_NOTICE in reply.content[0].text
    assert len(reply.content[0].text.encode()) < 1024


def test_get_result_of_a_too_large_trajectory_node_flags_it_for_the_viewer_and_the_model(
    backend, monkeypatch
):
    monkeypatch.setattr(structure_views, "MAX_SITES", 100)
    node = _trajectory(n_frames=30, natoms=10)

    reply = _call(backend, "get_result", {"uuid": node.uuid})

    assert not reply.is_error
    assert reply.structured_content["uuid"] == node.uuid
    assert reply.structured_content["too_large"] is True
    assert reply.structured_content["download_url"] is None
    assert "trajectory" not in reply.structured_content
    text = reply.content[0].text
    assert structure_views.TOO_LARGE_NOTICE in text
    assert '"frames"' not in text and len(text.encode()) < 2048


def test_get_view_text_of_a_64_atom_structure_is_its_summary_only(backend):
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 4))
    node = orm.StructureData(ase=atoms).store()

    reply = _call(backend, "get_view", {"uuid": node.uuid, "name": "structure"})

    assert len(reply.structured_content["structure"]["sites"]) == 64
    text = reply.content[0].text
    assert len(text.encode()) < 1024
    assert '"abc"' not in text and f"[[aiida:{node.uuid}]]" in text
