"""get_series: plot-ready series and Vega-Lite specs from a real archive in the AiiDA profile."""

from __future__ import annotations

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


def write_archive(path, *, n_frames: int = 3, n_sites: int = 2):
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
            overall.mean,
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
    assert len(series["overall"]["k"]) == len(K)
    assert series["frames"]["shown_indices"] == [0, 1, 2]
    assert series["sites"]["shown_indices"] == [0, 1]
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


def spy_on_archive_series(monkeypatch):
    """Record the keyword arguments each archive_series call receives."""
    import md_exafs

    real = md_exafs.archive_series
    calls = []

    def spy(path, **kwargs):
        calls.append(kwargs)
        return real(path, **kwargs)

    monkeypatch.setattr(md_exafs, "archive_series", spy)
    return calls


def test_breakdown_caps_limit_the_spectra_read(harness, archive_file):
    wc_uuid, _ = store_workchain(harness, archive_file)
    series = harness.core.get_series(wc_uuid, max_frames=2, max_sites=1)
    assert series["frames"]["total"] == 3
    assert series["frames"]["shown_indices"] == [0, 2]
    assert series["sites"]["total"] == 2
    assert series["sites"]["shown_indices"] == [0]


def test_unset_breakdown_caps_are_left_to_archive_series(harness, archive_file, monkeypatch):
    calls = spy_on_archive_series(monkeypatch)
    wc_uuid, _ = store_workchain(harness, archive_file)
    harness.core.get_series(wc_uuid)
    assert "max_frames" not in calls[-1]
    assert "max_sites" not in calls[-1]


@pytest.mark.parametrize(
    "fmt,view,include",
    [
        ("series", None, ("sites", "frames")),
        ("series", "chi_k", ()),
        ("series", "chi_r", ()),
        ("series", "sites", ("sites",)),
        ("series", "frames", ("frames",)),
        ("vega-lite", None, ()),
        ("vega-lite", "chi_r", ()),
        ("vega-lite", "sites", ("sites",)),
        ("vega-lite", "frames", ("frames",)),
    ],
)
def test_view_selects_the_sections_read(harness, archive_file, monkeypatch, fmt, view, include):
    calls = spy_on_archive_series(monkeypatch)
    wc_uuid, _ = store_workchain(harness, archive_file)
    harness.core.get_series(wc_uuid, fmt=fmt, view=view)
    assert calls[-1]["include"] == include


def test_sites_view_reads_only_the_sites(harness, archive_file):
    wc_uuid, _ = store_workchain(harness, archive_file)
    spec = harness.core.get_series(wc_uuid, fmt="vega-lite", view="sites")
    assert spec["usermeta"]["shown"] == {"sites": [0, 1], "frames": []}
    assert spec["usermeta"]["units"]["k"] == "A^-1"


def test_frames_view_reads_only_the_frames(harness, archive_file):
    wc_uuid, _ = store_workchain(harness, archive_file)
    spec = harness.core.get_series(wc_uuid, fmt="vega-lite", view="frames")
    assert spec["usermeta"]["shown"] == {"sites": [], "frames": [0, 1, 2]}


def test_sites_view_without_sites_is_409(harness, tmp_path):
    path = tmp_path / "no_sites.h5"
    with EnsembleWriter(path, k_grid=K, fourier_params=FT) as w:
        w.set_overall_average(K, np.sin(K))
        w.add_frame_average(0, K, np.cos(K))
    wc_uuid, _ = store_workchain(harness, path)
    with pytest.raises(TaskError) as excinfo:
        harness.core.get_series(wc_uuid, fmt="vega-lite", view="sites")
    assert (excinfo.value.status, excinfo.value.issues[0].code) == (409, "view_unavailable")
    assert excinfo.value.issues[0].field == "view"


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
        ({"max_frames": 0}, "max_frames"),
        ({"max_frames": core_module.MAX_FRAMES_RANGE[1] + 1}, "max_frames"),
        ({"max_sites": 0}, "max_sites"),
        ({"max_sites": core_module.MAX_SITES_RANGE[1] + 1}, "max_sites"),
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
    assert "max_frames" in excinfo.value.issues[0].hint
    assert "max_sites" in excinfo.value.issues[0].hint


def test_series_is_read_on_the_aiida_worker_thread(harness, archive_file, monkeypatch):
    import md_exafs

    real = md_exafs.archive_series
    threads = []

    def spy(path, **kwargs):
        threads.append(threading.current_thread().name)
        return real(path, **kwargs)

    monkeypatch.setattr(md_exafs, "archive_series", spy)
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


def test_ft_params_are_echoed_with_source_request(harness, archive_file):
    wc_uuid, _ = store_workchain(harness, archive_file)
    series = harness.core.get_series(wc_uuid, ft_params={"kweight": 1, "rmax": 8.0})
    assert series["ft_params_source"] == "request"
    assert series["ft_params"]["kweight"] == 1
    assert series["ft_params"]["rmax"] == 8.0
    assert series["ft_params"]["kmin"] == FT["kmin"]
    assert series["ft_defaults"]["kweight"] == FT["kweight"]


def test_kweight_scales_chi_k_and_reshapes_chi_r(harness, archive_file):
    wc_uuid, _ = store_workchain(harness, archive_file)
    k0 = harness.core.get_series(wc_uuid, ft_params={"kweight": 0})
    k2 = harness.core.get_series(wc_uuid, ft_params={"kweight": 2})
    k = np.asarray(k0["overall"]["k"])
    chi = np.asarray(k0["overall"]["chi"])
    np.testing.assert_allclose(k0["overall"]["chi_weighted"], chi)
    np.testing.assert_allclose(k2["overall"]["chi_weighted"], k**2 * chi, rtol=1e-12)
    assert k2["units"]["chi_weighted"] == "A^-2"
    assert not np.allclose(k0["overall"]["chir_mag"], k2["overall"]["chir_mag"])


def test_omitted_ft_params_keep_the_archive_values(harness, archive_file):
    wc_uuid, _ = store_workchain(harness, archive_file)
    series = harness.core.get_series(wc_uuid)
    assert series["ft_params_source"] == "archive"
    assert series["ft_params"] == series["ft_defaults"]
    assert harness.core.get_series(wc_uuid, ft_params=None) == series


@pytest.fixture
def http(harness, tmp_path):
    from fakes import make_tokens
    from fastapi.testclient import TestClient

    from aiida_tasks.adapters.http import create_app

    return TestClient(create_app(harness.core, make_tokens(tmp_path)))


AGENT_HEADERS = {"Authorization": "Bearer agent-secret"}


@pytest.mark.parametrize(
    "query,key,value",
    [
        ("kmin=2", "kmin", 2.0),
        ("kmax=10", "kmax", 10.0),
        ("dk=0.5", "dk", 0.5),
        ("window=welch", "window", "welch"),
        ("kweight=1", "kweight", 1),
        ("rmax=8", "rmax", 8.0),
    ],
)
def test_each_ft_param_is_accepted_over_http(harness, archive_file, http, query, key, value):
    wc_uuid, _ = store_workchain(harness, archive_file)
    response = http.get(f"/results/{wc_uuid}/series?{query}", headers=AGENT_HEADERS)
    assert response.status_code == 200
    series = response.json()
    assert series["ft_params_source"] == "request"
    assert series["ft_params"][key] == value


def test_vega_lite_view_carries_the_requested_ft_params(harness, archive_file, http):
    wc_uuid, _ = store_workchain(harness, archive_file)
    spec = http.get(
        f"/results/{wc_uuid}/series?format=vega-lite&view=chi_r&kweight=1", headers=AGENT_HEADERS
    ).json()
    assert spec["usermeta"]["ft_params_source"] == "request"
    assert spec["usermeta"]["ft_params"]["kweight"] == 1


def test_omitted_ft_params_over_http_match_the_core(harness, archive_file, http):
    wc_uuid, _ = store_workchain(harness, archive_file)
    response = http.get(f"/results/{wc_uuid}/series", headers=AGENT_HEADERS)
    assert response.status_code == 200
    assert response.json()["ft_params_source"] == "archive"
    assert response.json() == json.loads(json.dumps(harness.core.get_series(wc_uuid)))


@pytest.mark.parametrize(
    "query,field",
    [
        ("window=bogus", "window"),
        ("kmin=5&kmax=3", "kmin"),
        ("kmin=-1", "kmin"),
        ("kweight=9", "kweight"),
        ("rmax=50", "rmax"),
        ("dk=-2", "dk"),
    ],
)
def test_invalid_ft_params_are_422_issues_naming_the_field(
    harness, archive_file, http, query, field
):
    wc_uuid, _ = store_workchain(harness, archive_file)
    response = http.get(f"/results/{wc_uuid}/series?{query}", headers=AGENT_HEADERS)
    assert response.status_code == 422
    errors = response.json()["errors"]
    assert [(e["code"], e["field"]) for e in errors] == [("invalid_ft_params", field)]
    assert errors[0]["hint"]


def test_window_hint_lists_the_md_exafs_windows(harness, archive_file, http):
    from md_exafs.spectra import FT_WINDOWS

    wc_uuid, _ = store_workchain(harness, archive_file)
    response = http.get(f"/results/{wc_uuid}/series?window=bogus", headers=AGENT_HEADERS)
    assert all(name in response.json()["errors"][0]["hint"] for name in FT_WINDOWS)


def test_non_numeric_ft_param_is_422_over_http(harness, archive_file, http):
    wc_uuid, _ = store_workchain(harness, archive_file)
    response = http.get(f"/results/{wc_uuid}/series?kmax=high", headers=AGENT_HEADERS)
    assert response.status_code == 422
    assert response.json()["errors"][0]["field"] == "kmax"


def test_default_series_for_a_large_archive(harness, tmp_path):
    path = write_archive(tmp_path / "large.h5", n_frames=10, n_sites=25)
    wc_uuid, _ = store_workchain(harness, path)
    series = harness.core.get_series(wc_uuid)
    assert len(series["sites"]["spectra"]) == 25
    assert len(series["frames"]["spectra"]) == 10
    assert len(json.dumps(series, separators=(",", ":"))) < core_module.MAX_SERIES_BYTES
