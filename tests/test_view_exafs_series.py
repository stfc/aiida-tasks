"""The `series` view: plot-ready series and Vega-Lite specs from a real archive in the profile."""

from __future__ import annotations

import json

import numpy as np
import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import run_get_node
from aiida_feff.data.archive import ExafsArchiveData
from aiida_feff.data.xasdata import XasData
from md_exafs import EnsembleWriter, average_chi_arrays
from md_exafs.hdf5 import ArchiveReader
from pydantic import ValidationError

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import TaskError
from aiida_tasks.registry import Registry, ViewRegistry
from aiida_tasks.results import Results
from aiida_tasks.task import BuildContext
from aiida_tasks.tasks import exafs_series
from aiida_tasks.tasks.exafs_compare import ExafsCompareInputs, ExafsCompareTask
from aiida_tasks.tasks.exafs_series import ExafsSeriesView, SeriesParams

K = np.arange(0.05, 16.0, 0.05)
FT = {"kmin": 3.0, "kmax": 12.0, "kweight": 2, "dk": 1.0, "rmax": 6.0}
VIEW = ExafsSeriesView()
TARGET = TargetConfig(name="local", computer="localhost", codes={}, resources={})


def write_archive(path, *, n_frames: int = 3, n_sites: int = 2):
    chis = {
        (f, s): (0.5 + 0.05 * f + 0.01 * s) * np.sin(5.0 * K + 0.3 * s) * np.exp(-0.02 * K**2)
        for f in range(n_frames)
        for s in range(n_sites)
    }

    def avg(keys):
        return average_chi_arrays([K] * len(keys), [chis[x] for x in keys], k_grid=K)

    overall = avg(list(chis))
    with EnsembleWriter(path, k_grid=K, fourier_params=FT, radius=8.0) as w:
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


def attach_archive(workchain, archive_file):
    """Store `archive_file` as an ExafsArchiveData from a calcfunction, returned by `workchain`."""
    from aiida_feff.data.archive import ExafsArchiveData

    calc = orm.CalcFunctionNode().store()
    archive = ExafsArchiveData(file=str(archive_file))
    archive.base.links.add_incoming(calc, link_type=LinkType.CREATE, link_label="result")
    archive.store()
    archive.base.links.add_incoming(workchain, link_type=LinkType.RETURN, link_label="archive")
    return archive


def store_workchain(archive_file=None):
    """A finished workchain node, with `archive_file` as its `archive` output when given."""
    wc = orm.WorkChainNode()
    wc.base.attributes.set("process_label", "EnsembleExafsWorkChain")
    wc.store()
    archive = attach_archive(wc, archive_file) if archive_file is not None else None
    return wc, archive


def render(node, **params):
    return VIEW.render(node, SeriesParams(**params))


@pytest.fixture
def archive_file(tmp_path):
    return write_archive(tmp_path / "ensemble_results.h5")


@pytest.fixture
def workchain(aiida_profile, archive_file):
    wc, _ = store_workchain(archive_file)
    return wc


def test_view_is_registered_as_series():
    assert VIEW.name == "series"
    assert VIEW.params_model is SeriesParams


def test_series_from_the_workchain(workchain):
    series = render(workchain)
    assert series["schema_version"] == 1
    assert series["ft_params"]["kweight"] == 2
    assert series["warnings"] == []
    assert len(series["overall"]["k"]) == len(K)
    assert series["frames"]["shown_indices"] == [0, 1, 2]
    assert series["sites"]["shown_indices"] == [0, 1]
    json.dumps(series, allow_nan=False)


def test_none_params_match_empty_params(workchain):
    assert VIEW.render(workchain, None) == render(workchain)


def test_series_from_the_archive_output(aiida_profile, archive_file):
    wc, archive = store_workchain(archive_file)
    assert render(archive) == render(wc)


def test_series_matches_the_stored_archive(workchain, archive_file):
    from md_exafs.hdf5 import ArchiveReader

    series = render(workchain)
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


def test_breakdown_caps_limit_the_spectra_read(workchain):
    series = render(workchain, max_frames=2, max_sites=1)
    assert series["frames"]["total"] == 3
    assert series["frames"]["shown_indices"] == [0, 2]
    assert series["sites"]["total"] == 2
    assert series["sites"]["shown_indices"] == [0]


def test_unset_breakdown_caps_are_left_to_archive_series(workchain, monkeypatch):
    calls = spy_on_archive_series(monkeypatch)
    render(workchain)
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
def test_view_selects_the_sections_read(workchain, monkeypatch, fmt, view, include):
    calls = spy_on_archive_series(monkeypatch)
    render(workchain, format=fmt, view=view)
    assert calls[-1]["include"] == include


def test_sites_view_reads_only_the_sites(workchain):
    spec = render(workchain, format="vega-lite", view="sites")
    assert spec["usermeta"]["shown"] == {"sites": [0, 1], "frames": []}
    assert spec["usermeta"]["units"]["k"] == "A^-1"


def test_frames_view_reads_only_the_frames(workchain):
    spec = render(workchain, format="vega-lite", view="frames")
    assert spec["usermeta"]["shown"] == {"sites": [], "frames": [0, 1, 2]}


def test_sites_view_without_sites_is_409(aiida_profile, tmp_path):
    path = tmp_path / "no_sites.h5"
    with EnsembleWriter(path, k_grid=K, fourier_params=FT) as w:
        w.set_overall_average(K, np.sin(K))
        w.add_frame_average(0, K, np.cos(K))
    wc, _ = store_workchain(path)
    with pytest.raises(TaskError) as excinfo:
        render(wc, format="vega-lite", view="sites")
    assert (excinfo.value.status, excinfo.value.issues[0].code) == (409, "view_unavailable")
    assert excinfo.value.issues[0].field == "view"


@pytest.mark.parametrize("view", ["chi_k", "chi_r", "sites", "frames"])
def test_vega_lite_views(workchain, view):
    spec = render(workchain, format="vega-lite", view=view)
    assert "vega-lite" in spec["$schema"]
    json.dumps(spec, allow_nan=False)
    assert spec.get("datasets") or spec.get("data")


@pytest.mark.parametrize(
    "params,field",
    [
        ({"format": "csv"}, "format"),
        ({"view": "paths"}, "view"),
        ({"max_frames": 0}, "max_frames"),
        ({"max_frames": exafs_series.MAX_FRAMES_RANGE[1] + 1}, "max_frames"),
        ({"max_sites": 0}, "max_sites"),
        ({"max_sites": exafs_series.MAX_SITES_RANGE[1] + 1}, "max_sites"),
    ],
)
def test_bad_parameters_are_422(workchain, params, field):
    with pytest.raises(TaskError) as excinfo:
        render(workchain, **params)
    assert excinfo.value.status == 422
    assert [i.field for i in excinfo.value.issues] == [field]


def test_workchain_without_archive_is_409(aiida_profile):
    wc, _ = store_workchain()
    with pytest.raises(TaskError) as excinfo:
        render(wc)
    assert excinfo.value.status == 409
    assert excinfo.value.issues[0].code == "no_archive"


def test_other_node_types_are_409_and_do_not_apply(aiida_profile):
    node = orm.Int(7).store()
    assert VIEW.applies(node) is False
    with pytest.raises(TaskError) as excinfo:
        render(node)
    assert excinfo.value.status == 409


def test_a_batch_shard_is_not_plottable(aiida_profile, tmp_path):
    from md_exafs import BatchShardWriter

    shard = tmp_path / "shard.h5"
    BatchShardWriter(shard, k_grid=K, threshold=5.0).close()
    wc, _ = store_workchain(shard)
    with pytest.raises(TaskError) as excinfo:
        render(wc)
    assert excinfo.value.status == 409
    assert excinfo.value.issues[0].code == "archive_not_plottable"


def test_view_without_data_is_409(aiida_profile, tmp_path):
    path = tmp_path / "overall_only.h5"
    with EnsembleWriter(path, k_grid=K, fourier_params=FT) as w:
        w.set_overall_average(K, np.sin(K))
    wc, _ = store_workchain(path)
    with pytest.raises(TaskError) as excinfo:
        render(wc, format="vega-lite", view="frames")
    assert (excinfo.value.status, excinfo.value.issues[0].code) == (409, "view_unavailable")


def test_oversized_payload_is_413(workchain, monkeypatch):
    monkeypatch.setattr(exafs_series, "MAX_SERIES_BYTES", 1000)
    with pytest.raises(TaskError) as excinfo:
        render(workchain)
    assert excinfo.value.status == 413
    assert "max_frames" in excinfo.value.issues[0].hint
    assert "max_sites" in excinfo.value.issues[0].hint


def test_a_foreign_hdf5_file_is_not_plottable(aiida_profile, tmp_path):
    import h5py

    foreign = tmp_path / "foreign.h5"
    with h5py.File(foreign, "w") as f:
        f.create_dataset("x", data=[1, 2, 3])
    wc, _ = store_workchain(foreign)
    assert VIEW.applies(wc) is False
    with pytest.raises(TaskError) as excinfo:
        render(wc)
    assert (excinfo.value.status, excinfo.value.issues[0].code) == (409, "archive_not_plottable")


def test_applies_to_an_ensemble_archive_and_its_producer(aiida_profile, archive_file):
    wc, archive = store_workchain(archive_file)
    assert VIEW.applies(archive) is True
    assert VIEW.applies(wc) is True


def test_does_not_apply_to_a_batch_shard(aiida_profile, tmp_path):
    from md_exafs import BatchShardWriter

    shard = tmp_path / "shard.h5"
    BatchShardWriter(shard, k_grid=K, threshold=5.0).close()
    wc, archive = store_workchain(shard)
    assert VIEW.applies(archive) is False
    assert VIEW.applies(wc) is False


def test_describe_reports_the_archive_shape(aiida_profile, archive_file):
    wc, archive = store_workchain(archive_file)
    summary = VIEW.describe(archive)
    assert (summary["is_ensemble"], summary["n_frames"], summary["n_sites"]) == (True, 3, 2)
    assert summary["overall_arrays"]["chi"] == [len(K)]
    assert VIEW.describe(wc) == summary


def test_describe_reports_an_unreadable_archive(aiida_profile, tmp_path):
    import h5py

    foreign = tmp_path / "foreign.h5"
    with h5py.File(foreign, "w") as f:
        f.create_dataset("x", data=[1, 2, 3])
    _, archive = store_workchain(foreign)
    assert set(VIEW.describe(archive)) == {"error", "display_only"}


def test_render_does_not_store_anything(workchain):
    before = orm.QueryBuilder().append(orm.Node).count()
    render(workchain, format="vega-lite", view="chi_k")
    render(workchain)
    assert orm.QueryBuilder().append(orm.Node).count() == before


def test_ft_params_are_echoed_with_source_request(workchain):
    series = render(workchain, kweight=1, rmax=8.0)
    assert series["ft_params_source"] == "request"
    assert series["ft_params"]["kweight"] == 1
    assert series["ft_params"]["rmax"] == 8.0
    assert series["ft_params"]["kmin"] == FT["kmin"]
    assert series["ft_defaults"]["kweight"] == FT["kweight"]


@pytest.mark.parametrize(
    "params,key,value",
    [
        ({"kmin": 2.0}, "kmin", 2.0),
        ({"kmax": 10.0}, "kmax", 10.0),
        ({"dk": 0.5}, "dk", 0.5),
        ({"window": "welch"}, "window", "welch"),
        ({"kweight": 1}, "kweight", 1),
        ({"rmax": 8.0}, "rmax", 8.0),
    ],
)
def test_each_ft_param_is_accepted(workchain, params, key, value):
    series = render(workchain, **params)
    assert series["ft_params_source"] == "request"
    assert series["ft_params"][key] == value


def test_vega_lite_view_carries_the_requested_ft_params(workchain):
    spec = render(workchain, format="vega-lite", view="chi_r", kweight=1)
    assert spec["usermeta"]["ft_params_source"] == "request"
    assert spec["usermeta"]["ft_params"]["kweight"] == 1


@pytest.mark.parametrize(
    "params,field",
    [
        ({"window": "bogus"}, "window"),
        ({"kmin": 5.0, "kmax": 3.0}, "kmin"),
        ({"kmin": -1.0}, "kmin"),
        ({"kweight": 9}, "kweight"),
        ({"rmax": 50.0}, "rmax"),
        ({"dk": -2.0}, "dk"),
    ],
)
def test_invalid_ft_params_are_422_issues_naming_the_field(workchain, params, field):
    with pytest.raises(TaskError) as excinfo:
        render(workchain, **params)
    assert excinfo.value.status == 422
    assert [(i.code, i.field) for i in excinfo.value.issues] == [("invalid_ft_params", field)]
    assert excinfo.value.issues[0].hint


def test_window_hint_lists_the_md_exafs_windows(workchain):
    from md_exafs.spectra import FT_WINDOWS

    with pytest.raises(TaskError) as excinfo:
        render(workchain, window="bogus")
    assert all(name in excinfo.value.issues[0].hint for name in FT_WINDOWS)


def test_non_numeric_ft_param_fails_the_params_model():
    with pytest.raises(ValidationError) as excinfo:
        SeriesParams.model_validate({"kmax": "high"})
    assert excinfo.value.errors()[0]["loc"] == ("kmax",)


def test_params_model_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        SeriesParams.model_validate({"paths": True})


def test_kweight_scales_chi_k_and_reshapes_chi_r(workchain):
    k0 = render(workchain, kweight=0)
    k2 = render(workchain, kweight=2)
    k = np.asarray(k0["overall"]["k"])
    chi = np.asarray(k0["overall"]["chi"])
    np.testing.assert_allclose(k0["overall"]["chi_weighted"], chi)
    np.testing.assert_allclose(k2["overall"]["chi_weighted"], k**2 * chi, rtol=1e-12)
    assert k2["units"]["chi_weighted"] == "A^-2"
    assert not np.allclose(k0["overall"]["chir_mag"], k2["overall"]["chir_mag"])


def test_omitted_ft_params_keep_the_archive_values(workchain):
    series = render(workchain)
    assert series["ft_params_source"] == "archive"
    assert series["ft_params"] == series["ft_defaults"]


def test_default_series_for_a_large_archive(aiida_profile, tmp_path):
    path = write_archive(tmp_path / "large.h5", n_frames=10, n_sites=25)
    wc, _ = store_workchain(path)
    series = render(wc)
    assert len(series["sites"]["spectra"]) == 25
    assert len(series["frames"]["spectra"]) == 10
    assert len(json.dumps(series, separators=(",", ":"))) < exafs_series.MAX_SERIES_BYTES


def test_chir_is_marked_display_only_in_every_output(workchain):
    marker = exafs_series.DISPLAY_ONLY
    assert (marker["stored"], marker["citable"]) == (False, False)
    assert VIEW.describe(workchain)["display_only"] == marker
    assert render(workchain)["display_only"] == marker
    for view in ("chi_k", "chi_r", "sites", "frames"):
        spec = render(workchain, format="vega-lite", view=view)
        assert spec["usermeta"]["display_only"] == marker


FIT_FT = {"kmin": 3.0, "kmax": 11.0, "dk": 1.0, "window": "welch", "kweight": 1, "rmax": 5.0}


def fit_result(*, s02=0.92, e0_shift=-1.4) -> dict:
    """Fit A as md-exafs writes it, with the fields the view reads. A non-finite value is None."""

    def param(value):
        return {"value": value, "stderr": 0.01, "start": 1.0, "vary": True}

    return {
        "ft_params": dict(FIT_FT),
        "params": {"s02": param(s02), "e0_shift": param(e0_shift)},
        "rfactor": 0.02,
    }


def unstored_experiment(*, chi_k: bool = True) -> XasData:
    node = XasData()
    if chi_k:
        node.set_chi(K, 0.6 * np.sin(5.0 * K + 0.25) * np.exp(-0.02 * K**2))
    else:
        node.set_spectrum(K, np.sin(K), np.cos(K))
    return node


def attach_output(node, output, label: str) -> None:
    """Store `output` as the result of a calcfunction, and return it from `node` as `label`."""
    calc = orm.CalcFunctionNode().store()
    output.base.links.add_incoming(calc, link_type=LinkType.CREATE, link_label="result")
    output.store()
    output.base.links.add_incoming(node, link_type=LinkType.RETURN, link_label=label)


def store_comparison(archive, *, experiment=None, fit=None):
    """A comparison run that took `archive` as input, with the outputs given. A failed run has
    none."""
    node = orm.WorkChainNode()
    node.base.attributes.set("process_label", "ExafsComparisonWorkChain")
    node.base.links.add_incoming(archive, link_type=LinkType.INPUT_WORK, link_label="archive")
    node.store()
    if experiment is not None:
        attach_output(node, experiment, "experiment")
    if fit is not None:
        attach_output(node, orm.Dict(dict=fit), "fit_ensemble")
    return node


def dataset_rows(spec):
    """Every inline row of a Vega-Lite spec, in top-level datasets and in nested layers."""
    rows = list(spec.get("data", {}).get("values", []))
    rows += [row for values in spec.get("datasets", {}).values() for row in values]
    for child in spec.get("layer", []) + spec.get("vconcat", []) + spec.get("hconcat", []):
        rows += dataset_rows(child)
    return rows


@pytest.fixture
def stored_archive(aiida_profile, archive_file):
    return ExafsArchiveData(file=str(archive_file)).store()


@pytest.fixture
def compare_node(stored_archive):
    return store_comparison(stored_archive, experiment=unstored_experiment(), fit=fit_result())


def test_a_v4_archive_has_its_radius_and_renders_both_formats(workchain, archive_file):
    reader = ArchiveReader(archive_file)
    assert (reader.format_version, reader.radius) == (4, 8.0)
    series = render(workchain)
    assert series["ft_limits"]["rmax_valid"] == pytest.approx(7.5)
    assert "experiment" not in series and "comparison" not in series
    spec = render(workchain, format="vega-lite", view="chi_r")
    assert spec["usermeta"]["ft_limits"]["rmax_valid"] == pytest.approx(7.5)
    assert spec["usermeta"]["has_experiment"] is False


def test_a_finished_comparison_applies_and_is_described(compare_node):
    assert VIEW.applies(compare_node) is True
    summary = VIEW.describe(compare_node)
    assert summary["has_experiment"] is True
    assert (summary["s02"], summary["e0_shift"]) == (0.92, -1.4)
    assert (summary["is_ensemble"], summary["n_frames"], summary["n_sites"]) == (True, 3, 2)
    assert summary["display_only"] == exafs_series.DISPLAY_ONLY


def test_a_non_finite_fit_value_is_left_out_of_the_description(stored_archive):
    node = store_comparison(
        stored_archive, experiment=unstored_experiment(), fit=fit_result(s02=None)
    )
    summary = VIEW.describe(node)
    assert summary["has_experiment"] is True
    assert "s02" not in summary
    assert summary["e0_shift"] == -1.4


@pytest.mark.parametrize("missing", ["experiment", "fit_ensemble", "both", "chi_k"])
def test_an_incomplete_comparison_does_not_apply(stored_archive, missing):
    experiment = None if missing in ("experiment", "both") else unstored_experiment(
        chi_k=missing != "chi_k"
    )
    fit = None if missing in ("fit_ensemble", "both") else fit_result()
    node = store_comparison(stored_archive, experiment=experiment, fit=fit)
    assert VIEW.applies(node) is False
    with pytest.raises(TaskError) as excinfo:
        render(node)
    assert (excinfo.value.status, excinfo.value.issues[0].code) == (409, "comparison_incomplete")


def test_the_series_overlays_the_experiment_and_the_fitted_s02_and_e0(compare_node):
    series = render(compare_node)
    assert len(series["experiment"]["k"]) == len(K)
    assert (series["comparison"]["s02"], series["comparison"]["e0_shift"]) == (0.92, -1.4)
    assert series["ft_params_source"] == "request"
    assert series["ft_params"] == FIT_FT
    assert series["ft_defaults"]["kweight"] == FT["kweight"]
    json.dumps(series, allow_nan=False)


def test_explicit_ft_parameters_override_fit_a(compare_node):
    series = render(compare_node, kweight=2, rmax=7.0)
    assert (series["ft_params"]["kweight"], series["ft_params"]["rmax"]) == (2, 7.0)
    assert series["ft_params"]["kmax"] == FIT_FT["kmax"]


def test_a_non_positive_fitted_s02_falls_back_to_one(stored_archive):
    node = store_comparison(
        stored_archive, experiment=unstored_experiment(), fit=fit_result(s02=-1.0)
    )
    assert render(node)["comparison"]["s02"] == 1.0


def test_a_missing_fitted_e0_shift_falls_back_to_zero(stored_archive):
    node = store_comparison(
        stored_archive, experiment=unstored_experiment(), fit=fit_result(e0_shift=None)
    )
    series = render(node)
    assert (series["comparison"]["s02"], series["comparison"]["e0_shift"]) == (0.92, 0.0)


@pytest.mark.parametrize("view", ["chi_k", "chi_r", "sites", "frames"])
def test_comparison_vega_lite_views_overlay_the_experiment(compare_node, view):
    spec = render(compare_node, format="vega-lite", view=view)
    json.dumps(spec, allow_nan=False)
    assert spec["usermeta"]["display_only"] == exafs_series.DISPLAY_ONLY
    assert spec["usermeta"]["has_experiment"] is True
    paths = {row.get("path") for row in dataset_rows(spec)}
    if view in ("chi_k", "chi_r"):
        assert any(path and path.startswith("experiment") for path in paths)
    if view == "chi_k":
        assert "ensemble mean (adjusted)" in paths


@pytest.fixture
def real_comparison(aiida_profile_clean, archive_file):
    archive = ExafsArchiveData(file=str(archive_file)).store()
    experiment = unstored_experiment().store()
    builder = ExafsCompareTask().build_inputs(
        ExafsCompareInputs(archive={"uuid": archive.uuid}, experiment={"uuid": experiment.uuid}),
        BuildContext(target=TARGET, refs={"archive": archive, "experiment": experiment}),
    )
    _, node = run_get_node(builder)
    assert node.is_finished_ok, node.exit_message
    return node


def test_a_real_comparison_applies_and_is_described(real_comparison):
    assert VIEW.applies(real_comparison) is True
    summary = VIEW.describe(real_comparison)
    params = real_comparison.outputs.fit_ensemble.get_dict()["params"]
    assert summary["has_experiment"] is True
    assert summary["s02"] == pytest.approx(params["s02"]["value"])
    assert summary["e0_shift"] == pytest.approx(params["e0_shift"]["value"])
    assert (summary["n_frames"], summary["n_sites"]) == (3, 2)


def test_a_real_comparison_series_uses_fit_a(real_comparison):
    fit = real_comparison.outputs.fit_ensemble.get_dict()
    series = render(real_comparison)
    assert series["comparison"]["s02"] == pytest.approx(fit["params"]["s02"]["value"])
    assert len(series["experiment"]["chi_weighted"]) == len(K)
    for name, value in fit["ft_params"].items():
        if name in exafs_series._FT_FIELDS:
            assert series["ft_params"][name] == value
    json.dumps(series, allow_nan=False)


@pytest.mark.parametrize("view", ["chi_k", "chi_r", "sites", "frames"])
def test_a_real_comparison_renders_every_vega_lite_view(real_comparison, view):
    spec = render(real_comparison, format="vega-lite", view=view)
    json.dumps(spec, allow_nan=False)
    assert spec["usermeta"]["has_experiment"] is True


class _EntryPoint:
    def __init__(self, name: str, target):
        self.name = name
        self.dist = None
        self._target = target

    def load(self):
        return self._target


@pytest.fixture
def results(aiida_profile):
    return Results(
        Registry(entries=[_EntryPoint("exafs-compare", ExafsCompareTask)]),
        ViewRegistry(entries=[_EntryPoint("exafs-series", ExafsSeriesView)]),
    )


def test_a_hand_built_comparison_lists_the_series_view(results, compare_node):
    descriptor = results.get_result(compare_node.uuid)
    assert [ref.name for ref in descriptor.views] == ["series"]
    assert descriptor.summary["has_experiment"] is True


def test_an_incomplete_comparison_lists_no_view(results, stored_archive):
    node = store_comparison(stored_archive, experiment=unstored_experiment(), fit=None)
    assert results.get_result(node.uuid).views == []


def test_a_finished_comparison_run_lists_and_renders_the_series_view(results, real_comparison):
    real_comparison.base.extras.set_many(
        {"task_id": ExafsCompareTask.id, "task_version": ExafsCompareTask.version}
    )
    envelope = results.get_result(real_comparison.uuid)
    assert "series" in [ref.name for ref in envelope.views]
    spec = results.get_view(
        real_comparison.uuid, "series", {"format": "vega-lite", "view": "chi_r"}
    )
    assert spec["usermeta"]["has_experiment"] is True
    assert spec["usermeta"]["display_only"] == exafs_series.DISPLAY_ONLY
