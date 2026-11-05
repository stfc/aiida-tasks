"""get_series: plot-ready series and Vega-Lite specs from a real archive in the AiiDA profile."""

from __future__ import annotations

import importlib
import json
import threading

import numpy as np
import pytest
from aiida import orm
from core_stubs import MakeTask, attach_archive, build_core, close_harness
from md_exafs import EnsembleWriter, average_chi_arrays

from aiida_tasks import core as core_module
from aiida_tasks.models import TaskError

K = np.arange(0.05, 16.0, 0.05)
FT = {"kmin": 3.0, "kmax": 12.0, "kweight": 2, "dk": 1.0, "rmax": 6.0}


def write_archive(path, *, overall_scale: float = 1.0, n_frames: int = 3, n_sites: int = 2):
    chis = {
        (f, s): (0.5 + 0.05 * f + 0.01 * s) * np.sin(5.0 * K + 0.3 * s) * np.exp(-0.02 * K**2)
        for f in range(n_frames)
        for s in range(n_sites)
    }

    def avg(keys):
        return average_chi_arrays([K] * len(keys), [chis[x] for x in keys], k_grid=K)

    overall = avg(list(chis))
    with EnsembleWriter(path, k_grid=K, fourier_params=FT) as w:
        w.set_overall_average(
            K,
            overall.mean * overall_scale,
            chi_std=overall.std,
            n_contributors=overall.n_contributors,
        )
        for f in range(n_frames):
            a = avg([(f, s) for s in range(n_sites)])
            w.add_frame_average(f, K, a.mean, n_contributors=a.n_contributors)
        for s in range(n_sites):
            a = avg([(f, s) for f in range(n_frames)])
            w.add_site_average(s, K, a.mean, n_contributors=a.n_contributors)
    return path


@pytest.fixture
def harness(aiida_profile, tmp_path, monkeypatch):
    made = build_core(tmp_path, monkeypatch, [MakeTask])
    yield made
    close_harness(made)


def store_workchain(harness, archive_file=None) -> tuple[str, str | None]:
    """A finished workchain node, with `archive_file` as its `archive` output when given."""

    def build():
        wc = orm.WorkChainNode()
        wc.base.attributes.set("process_label", "EnsembleExafsWorkChain")
        wc.store()
        archive = attach_archive(wc, archive_file) if archive_file is not None else None
        return wc.uuid, archive.uuid if archive is not None else None

    return harness.run(build)


@pytest.fixture
def archive_file(tmp_path):
    return write_archive(tmp_path / "ensemble_results.h5")


def test_series_from_the_workchain_uuid(harness, archive_file):
    wc_uuid, _ = store_workchain(harness, archive_file)
    series = harness.core.get_series(wc_uuid)
    assert series["schema_version"] == 1
    assert series["ft_params"]["kweight"] == 2
    assert series["warnings"] == []
    assert series["checks"]["stored_vs_recomputed"]["status"] == "ok"
    assert len(series["overall"]["k"]) == len(K)
    assert series["frames"]["shown_indices"] == [0, 1, 2]
    json.dumps(series, allow_nan=False)


def test_series_from_the_archive_output_uuid(harness, archive_file):
    wc_uuid, archive_uuid = store_workchain(harness, archive_file)
    assert harness.core.get_series(archive_uuid) == harness.core.get_series(wc_uuid)


def test_series_matches_the_stored_archive(harness, archive_file):
    from md_exafs.hdf5 import ArchiveReader

    wc_uuid, _ = store_workchain(harness, archive_file)
    series = harness.core.get_series(wc_uuid)
    reader = ArchiveReader(archive_file)
    np.testing.assert_allclose(series["overall"]["chi"], reader.chi)
    np.testing.assert_allclose(series["overall"]["chir_mag"], reader.chir_mag)


def test_stale_stored_average_is_reported(harness, tmp_path):
    stale = write_archive(tmp_path / "stale.h5", overall_scale=1.2)
    wc_uuid, _ = store_workchain(harness, stale)
    series = harness.core.get_series(wc_uuid)
    assert series["checks"]["stored_vs_recomputed"]["status"] == "mismatch"
    assert series["warnings"]


def test_max_points_thins_the_curves(harness, archive_file):
    wc_uuid, _ = store_workchain(harness, archive_file)
    series = harness.core.get_series(wc_uuid, max_points=64)
    assert len(series["overall"]["chi"]) <= 64
    assert series["downsampling"]["max_points"] == 64


def test_default_max_points_is_always_applied(harness, archive_file, monkeypatch):
    seen = {}
    module = importlib.import_module("md_exafs.archive_series")

    real = module.archive_series

    def spy(path, **kwargs):
        seen.update(kwargs)
        return real(path, **kwargs)

    monkeypatch.setattr(module, "archive_series", spy)
    wc_uuid, _ = store_workchain(harness, archive_file)
    harness.core.get_series(wc_uuid)
    assert seen["max_points"] == core_module.DEFAULT_SERIES_POINTS


@pytest.mark.parametrize("view", ["chi_k", "chi_r", "sites", "frames"])
def test_vega_lite_views(harness, archive_file, view):
    wc_uuid, _ = store_workchain(harness, archive_file)
    spec = harness.core.get_series(wc_uuid, fmt="vega-lite", view=view)
    assert "vega-lite" in spec["$schema"]
    json.dumps(spec, allow_nan=False)
    assert spec.get("datasets") or spec.get("data")


@pytest.mark.parametrize(
    "kwargs,field",
    [
        ({"fmt": "csv"}, "format"),
        ({"view": "paths"}, "view"),
        ({"max_points": 3}, "max_points"),
        ({"max_points": core_module.MAX_SERIES_POINTS + 1}, "max_points"),
    ],
)
def test_bad_parameters_are_422(harness, archive_file, kwargs, field):
    wc_uuid, _ = store_workchain(harness, archive_file)
    with pytest.raises(TaskError) as excinfo:
        harness.core.get_series(wc_uuid, **kwargs)
    assert excinfo.value.status == 422
    assert [i.field for i in excinfo.value.issues] == [field]


def test_unknown_uuid_is_404(harness):
    with pytest.raises(TaskError) as excinfo:
        harness.core.get_series("00000000-0000-0000-0000-000000000000")
    assert excinfo.value.status == 404


def test_workchain_without_archive_is_409(harness):
    wc_uuid, _ = store_workchain(harness)
    with pytest.raises(TaskError) as excinfo:
        harness.core.get_series(wc_uuid)
    assert excinfo.value.status == 409
    assert excinfo.value.issues[0].code == "no_archive"


def test_other_node_types_are_409(harness):
    uuid = harness.run(lambda: orm.Int(7).store().uuid)
    with pytest.raises(TaskError) as excinfo:
        harness.core.get_series(uuid)
    assert excinfo.value.status == 409


def test_a_batch_shard_is_not_plottable(harness, tmp_path):
    from md_exafs import BatchShardWriter

    shard = tmp_path / "shard.h5"
    BatchShardWriter(shard, k_grid=K, threshold=5.0).close()
    wc_uuid, _ = store_workchain(harness, shard)
    with pytest.raises(TaskError) as excinfo:
        harness.core.get_series(wc_uuid)
    assert excinfo.value.status == 409
    assert excinfo.value.issues[0].code == "archive_not_plottable"


def test_view_without_data_is_409(harness, tmp_path):
    path = tmp_path / "overall_only.h5"
    with EnsembleWriter(path, k_grid=K, fourier_params=FT) as w:
        w.set_overall_average(K, np.sin(K))
    wc_uuid, _ = store_workchain(harness, path)
    with pytest.raises(TaskError) as excinfo:
        harness.core.get_series(wc_uuid, fmt="vega-lite", view="frames")
    assert (excinfo.value.status, excinfo.value.issues[0].code) == (409, "view_unavailable")


def test_oversized_payload_is_413(harness, archive_file, monkeypatch):
    monkeypatch.setattr(core_module, "MAX_SERIES_BYTES", 1000)
    wc_uuid, _ = store_workchain(harness, archive_file)
    with pytest.raises(TaskError) as excinfo:
        harness.core.get_series(wc_uuid)
    assert excinfo.value.status == 413


def test_series_is_read_on_the_aiida_worker_thread(harness, archive_file, monkeypatch):
    module = importlib.import_module("md_exafs.archive_series")
    real = module.archive_series
    threads = []

    def spy(path, **kwargs):
        threads.append(threading.current_thread().name)
        return real(path, **kwargs)

    monkeypatch.setattr(module, "archive_series", spy)
    wc_uuid, _ = store_workchain(harness, archive_file)
    harness.core.get_series(wc_uuid)
    assert threads == [harness.run(lambda: threading.current_thread().name)]


def test_a_foreign_hdf5_file_is_not_plottable(harness, tmp_path):
    import h5py

    foreign = tmp_path / "foreign.h5"
    with h5py.File(foreign, "w") as f:
        f.create_dataset("x", data=[1, 2, 3])
    wc_uuid, _ = store_workchain(harness, foreign)
    with pytest.raises(TaskError) as excinfo:
        harness.core.get_series(wc_uuid)
    assert (excinfo.value.status, excinfo.value.issues[0].code) == (409, "archive_not_plottable")
