"""The `series` view: plot-ready series and Vega-Lite specs of an EXAFS ensemble archive.

The archive is the `ExafsArchiveData` written by aiida-feff, found on the node itself or on a
process's `archive` output. A finished `exafs.compare.v1` run is also a node of this view: its
archive is the input `archive`, and its experiment and Fit A (S0^2, delta-E0, Fourier window)
are overlaid on the ensemble. Rendering reads the file through md-exafs; nothing is stored.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any, ClassVar

from aiida import orm
from aiida.common.links import LinkType
from aiida_feff.data.archive import ExafsArchiveData
from aiida_feff.data.xasdata import XasData
from pydantic import BaseModel

from aiida_tasks.models import Issue, Model, TaskError
from aiida_tasks.task import View

SERIES_FORMATS = ("series", "vega-lite")
# Bounds on the breakdown sizes a caller may request (archive_series max_frames, max_sites).
MAX_FRAMES_RANGE = (1, 50)
MAX_SITES_RANGE = (1, 100)
MAX_SERIES_BYTES = 8 * 1024 * 1024

_SECTIONS_BY_VIEW = {
    "chi_k": (),
    "chi_r": (),
    "sites": ("sites",),
    "frames": ("frames",),
}
#: Stamped on the view's description and output: its chi(R) is computed on request.
DISPLAY_ONLY = {
    "applies_to": ["chi_r"],
    "stored": False,
    "citable": False,
    "note": (
        "chi(R) here is computed for display and is not stored: do not cite it. Cite the stored "
        "`chir` output of the exafs.ensemble.v1 step (exafs.chir.v1 stores a transform with other "
        "Fourier parameters)."
    ),
}
_FT_FIELDS = ("kmin", "kmax", "dk", "window", "kweight", "rmax")


class SeriesParams(Model):
    format: str = "series"
    view: str | None = None
    kmin: float | None = None
    kmax: float | None = None
    dk: float | None = None
    window: str | None = None
    kweight: int | None = None
    rmax: float | None = None
    max_frames: int | None = None
    max_sites: int | None = None


class ExafsSeriesView(View):
    name: ClassVar[str] = "series"
    description: ClassVar[str] = (
        "Plot-ready chi(k) and chi(R) series of an EXAFS ensemble archive, or one Vega-Lite spec "
        "(view chi_k, chi_r, sites or frames). On a finished exafs.compare.v1 run the experiment "
        "and the fitted S0^2 and delta-E0 are overlaid. Display only: its chi(R) is not stored "
        "and must not be cited; the stored chi(R) is the `chir` output of exafs.ensemble.v1."
    )
    params_model: ClassVar[type[BaseModel]] = SeriesParams

    def applies(self, node: Any) -> bool:
        try:
            archive = _archive_node(node)
            _comparison_parts(node)
        except TaskError:
            return False
        return _is_ensemble(archive)

    def describe(self, node: Any) -> dict[str, Any]:
        """Frame and site counts and overall-average array shapes of the archive, and
        `display_only` (see `DISPLAY_ONLY`). A comparison adds `has_experiment` and its finite
        fitted `s02` and `e0_shift`. An unreadable file is reported in `error`, not raised."""
        archive = _archive_node(node)
        summary = _describe_archive(archive)
        parts = _comparison_parts(node)
        if parts is not None:
            _, fit = parts
            summary["has_experiment"] = True
            for name in ("s02", "e0_shift"):
                value = _fit_param(fit, name)
                if value is not None:
                    summary[name] = value
        return summary

    def render(self, node: Any, params: BaseModel | None) -> dict[str, Any]:
        from md_exafs import InvalidFtParamsError, archive_series, series_to_vega_lite
        from md_exafs.archive_series import SECTIONS
        from md_exafs.viz import VIEWS, ViewUnavailableError

        params = params or SeriesParams()
        fmt, view = params.format, params.view
        _check_series_params(fmt, view, VIEWS, params.max_frames, params.max_sites)
        if fmt == "vega-lite" and view is None:
            view = "chi_k"
        include = SECTIONS if view is None else _SECTIONS_BY_VIEW[view]
        limits = {
            name: value
            for name, value in {
                "max_frames": params.max_frames,
                "max_sites": params.max_sites,
            }.items()
            if value is not None
        }
        ft_params = {
            name: value for name in _FT_FIELDS if (value := getattr(params, name)) is not None
        }
        archive = _archive_node(node)
        overlay: dict[str, Any] = {}
        parts = _comparison_parts(node)
        if parts is not None:
            experiment, fit = parts
            ft_params = {**_fit_ft_params(fit), **ft_params}
            overlay = {
                "experiment": (
                    experiment.get_array("k"),
                    experiment.get_array("chi_k"),
                ),
                "s02": _overlay_s02(fit),
                "e0_shift": _fit_param(fit, "e0_shift") or 0.0,
            }
        try:
            with archive.as_path() as path:
                series = archive_series(
                    path,
                    ft_params=ft_params or None,
                    include=include,
                    **limits,
                    **overlay,
                )
            result = series if fmt == "series" else series_to_vega_lite(series, view=view)
            if fmt == "series":
                result["display_only"] = DISPLAY_ONLY
            else:
                meta = result.setdefault("usermeta", {})
                meta["display_only"] = DISPLAY_ONLY
                meta["has_experiment"] = "experiment" in series
        except InvalidFtParamsError as exc:
            raise TaskError(_ft_issues(exc.problems), status=422) from exc
        except ViewUnavailableError as exc:
            raise TaskError(
                [Issue(code="view_unavailable", message=str(exc), field="view")], status=409
            ) from exc
        except ValueError as exc:
            raise TaskError(
                [Issue(code="archive_not_plottable", message=str(exc), field="uuid")], status=409
            ) from exc
        except OSError as exc:
            raise TaskError(
                [Issue(code="archive_unreadable", message=f"cannot read the archive: {exc}")],
                status=500,
            ) from exc
        size = len(json.dumps(result, separators=(",", ":")))
        if size > MAX_SERIES_BYTES:
            raise TaskError(
                [
                    Issue(
                        code="series_too_large",
                        message=f"the series is {size} bytes; the limit is {MAX_SERIES_BYTES}",
                        hint="request a smaller breakdown: fewer frames with max_frames "
                        "or fewer sites with max_sites, or a single view",
                    )
                ],
                status=413,
            )
        return result


def _archive_node(node: Any) -> ExafsArchiveData:
    """The `ExafsArchiveData` behind `node`: the node itself, its `archive` output, or for a
    comparison run the `archive` it took in."""
    if isinstance(node, ExafsArchiveData):
        return node
    if isinstance(node, orm.ProcessNode):
        links = node.base.links
        for found in (
            links.get_outgoing(link_label_filter="archive").all(),
            links.get_incoming(link_label_filter="archive").all(),
        ):
            if found and isinstance(found[0].node, ExafsArchiveData):
                return found[0].node
    raise TaskError(
        [
            Issue(
                code="no_archive",
                message=f"node {node.uuid} has no EXAFS archive output",
                field="uuid",
                hint="use the UUID of a finished exafs.ensemble.v1 step",
            )
        ],
        status=409,
    )


def _is_ensemble(archive: ExafsArchiveData) -> bool:
    """False for an unreadable file or a non-ensemble archive, rather than an error."""
    try:
        with archive.reader() as reader:
            return reader.is_ensemble is True
    except (OSError, KeyError, ValueError):
        return False


def _describe_archive(archive: ExafsArchiveData) -> dict[str, Any]:
    try:
        with archive.reader() as reader:
            overall = reader.get_overall_average()
            return {
                "is_ensemble": True,
                "n_frames": len(reader.frame_indices),
                "n_sites": len(reader.site_indices),
                "overall_arrays": {name: list(arr.shape) for name, arr in overall.items()},
                "display_only": DISPLAY_ONLY,
            }
    except (OSError, KeyError, ValueError) as exc:
        return {"error": f"archive not readable: {exc}", "display_only": DISPLAY_ONLY}


def _is_comparison(node: Any) -> bool:
    """A process that took an ensemble archive in and has no `archive` output of its own, as
    `exafs.compare.v1` does."""
    if not isinstance(node, orm.ProcessNode):
        return False
    links = node.base.links
    if links.get_outgoing(link_label_filter="archive").all():
        return False
    return any(
        isinstance(found.node, ExafsArchiveData)
        for found in links.get_incoming(link_label_filter="archive").all()
    )


def _comparison_parts(node: Any) -> tuple[XasData, dict[str, Any]] | None:
    """The experiment and Fit A dict of a finished comparison run, or None for any other node.

    Raises 409 for a comparison without a usable experiment (a chi(k) XasData) or without a
    `fit_ensemble` Dict, as a failed run has.
    """
    if not _is_comparison(node):
        return None
    experiment = _output(node, "experiment")
    fit = _output(node, "fit_ensemble")
    if (
        not isinstance(experiment, XasData)
        or not {"k", "chi_k"} <= set(experiment.get_arraynames())
        or not isinstance(fit, orm.Dict)
    ):
        raise TaskError(
            [
                Issue(
                    code="comparison_incomplete",
                    message=f"comparison {node.uuid} has no finished experiment and fit_ensemble",
                    field="uuid",
                    hint="use the UUID of a finished exafs.compare.v1 run",
                )
            ],
            status=409,
        )
    return experiment, fit.get_dict()


def _output(node: orm.ProcessNode, label: str) -> Any | None:
    found = node.base.links.get_outgoing(
        link_type=LinkType.RETURN, link_label_filter=label
    ).all()
    return found[0].node if found else None


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _fit_param(fit: Mapping[str, Any], name: str) -> float | None:
    """The finite fitted value of `name` (s02 or e0_shift) in a Fit A dict, or None."""
    entry = fit.get("params", {}).get(name)
    return _finite(entry.get("value")) if isinstance(entry, Mapping) else None


def _overlay_s02(fit: Mapping[str, Any]) -> float:
    """The fitted S0^2 when finite and positive, else the unscaled 1.0."""
    s02 = _fit_param(fit, "s02")
    return s02 if s02 is not None and s02 > 0 else 1.0


def _fit_ft_params(fit: Mapping[str, Any]) -> dict[str, Any]:
    """Fit A's Fourier-transform window and k-weight, the defaults of a comparison's series."""
    ft = fit.get("ft_params")
    if not isinstance(ft, Mapping):
        return {}
    return {name: ft[name] for name in _FT_FIELDS if ft.get(name) is not None}


def _ft_issues(problems: list[str]) -> list[Issue]:
    """One `invalid_ft_params` issue per md-exafs problem; the field is the parameter it names."""
    from md_exafs.archive_series import KWEIGHT_RANGE, RMAX_MAX
    from md_exafs.spectra import FT_WINDOWS

    hints = {
        "kmin": "kmin is a number >= 0 and must be below kmax",
        "kmax": "kmax is a finite number above kmin",
        "dk": "dk is a number >= 0",
        "window": f"window is one of {list(FT_WINDOWS)}",
        "kweight": f"kweight is an integer from {KWEIGHT_RANGE[0]} to {KWEIGHT_RANGE[1]}",
        "rmax": f"rmax is in (0, {RMAX_MAX:g}] A",
    }
    issues = []
    for message in problems:
        field = next((name for name in _FT_FIELDS if message.startswith(name)), None)
        issues.append(
            Issue(
                code="invalid_ft_params",
                message=message,
                field=field,
                hint=hints.get(field),
            )
        )
    return issues


def _check_series_params(
    fmt: str,
    view: str | None,
    views: tuple[str, ...],
    max_frames: int | None,
    max_sites: int | None,
) -> None:
    issues = []
    if fmt not in SERIES_FORMATS:
        issues.append(
            Issue(
                code="invalid_format",
                message=f"format must be one of {SERIES_FORMATS}",
                field="format",
            )
        )
    if view is not None and view not in views:
        issues.append(
            Issue(code="invalid_view", message=f"view must be one of {views}", field="view")
        )
    for name, value, (lo, hi) in (
        ("max_frames", max_frames, MAX_FRAMES_RANGE),
        ("max_sites", max_sites, MAX_SITES_RANGE),
    ):
        if value is not None and not lo <= value <= hi:
            issues.append(
                Issue(
                    code=f"invalid_{name}",
                    message=f"{name} must be between {lo} and {hi}",
                    field=name,
                )
            )
    if issues:
        raise TaskError(issues, status=422)
