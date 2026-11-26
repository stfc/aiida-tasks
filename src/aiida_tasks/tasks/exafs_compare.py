"""Experimental comparison of an ensemble EXAFS archive (`exafs.compare.v1`), via aiida-feff's
`feff.compare` workchain.

The plugin owns the physics: the fit (S0^2 and delta-E0), the site grouping, the peak attribution
and the site-group weights, with their defaults and parameter keys. This module passes the nodes
and the parameters given, launches no CalcJob, and maps the plugin's summary onto the envelope.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, ClassVar

from aiida import orm
from aiida.common.exceptions import MultipleObjectsError, NotExistent
from aiida.plugins import WorkflowFactory
from aiida_feff.calcfunctions.comparison import (
    ATTRIBUTION_KEYS,
    FIT_ENSEMBLE_KEYS,
    GROUP_SITES_KEYS,
    validate_param_keys,
)

# The plugin's import key set; the workchain checks against the same one.
from aiida_feff.calcfunctions.experimental import _VALID_IMPORT_KEYS
from aiida_feff.data.archive import ExafsArchiveData
from aiida_feff.summary import ComparisonSummary, summarise_comparison
from pydantic import Field

from aiida_tasks.models import Envelope, Issue, Model, NodeRef, StepRef, TaskError
from aiida_tasks.task import BuildContext, Prediction, StepContext
from aiida_tasks.tasks.exafs_chir import spectrum_issues
from aiida_tasks.tasks.workchain import HeadlineSpec, WorkChainTask

#: Four float64 fit curves on the archive's k grid, the experiment, a few small Dicts: rounded up.
_BYTES_PER_COMPARISON = 300_000
_PARAM_SETS = (
    ("import_params", _VALID_IMPORT_KEYS),
    ("fit_params", FIT_ENSEMBLE_KEYS),
    ("group_params", GROUP_SITES_KEYS),
    ("attribution_params", ATTRIBUTION_KEYS),
)


class ExafsCompareInputs(Model):
    archive: StepRef | NodeRef = Field(
        description=(
            "The ensemble archive to compare: an earlier exafs.ensemble.v1 step's archive "
            "output ({step, output: 'archive'}), or a stored ExafsArchiveData by {uuid}."
        ),
    )
    experiment: StepRef | NodeRef | None = Field(
        default=None,
        description=(
            "A chi(k) spectrum already stored or chained: a stored XasData by {uuid}, or an "
            "earlier step's output, such as {step, output: 'experiment'}. Give this or "
            "experiment_file, not both."
        ),
    )
    experiment_file: NodeRef | None = Field(
        default=None,
        description=(
            "A stored SinglefileData by {uuid}: an Athena .prj or an ASCII spectrum, imported "
            "with import_params. Give this or experiment, not both."
        ),
    )
    import_params: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Import options for experiment_file only: group (Athena group), autobk (derive "
            "chi(k) from mu(E), default true), labels (ASCII column names, e.g. 'energy,mu'), "
            "kind. Empty by default."
        ),
    )
    fit_params: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Fit A options: ft_params, rrange, kweights, fit_space ('r', 'k' or 'q'), vary "
            "(a subset of s02 and e0_shift), s02 and e0_shift starting values. Empty: the "
            "plugin defaults."
        ),
    )
    group_params: dict[str, Any] = Field(
        default_factory=dict,
        description="Site-grouping options: ft_params, rrange, tol, n_groups. Empty: defaults.",
    )
    attribution_params: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Peak-attribution options: by ('paths', 'sites' or 'site_groups'), ft_params, "
            "rrange, prominence, max_components. Empty: defaults, and by is chosen by the "
            "archive's format."
        ),
    )
    run_site_groups: bool = Field(
        default=True, description="Cluster the per-site chi(R) spectra into site groups."
    )
    run_attribution: bool = Field(
        default=True, description="Attribute chi(R) peaks, using Fit A's S0^2 and delta-E0."
    )
    run_site_weights: bool = Field(
        default=True,
        description="Fit simplex-constrained site-group weights, when there are 2 or more groups.",
    )


def _load(uuid: str) -> orm.Node | None:
    try:
        return orm.load_node(uuid=uuid)
    except (NotExistent, MultipleObjectsError, ValueError):
        return None


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _fit_value(node: Any, *keys: str) -> float | None:
    """A finite number at `keys` in the node's Fit A output, or None when absent or not finite."""
    if "fit_ensemble" not in node.outputs:
        return None
    value: Any = node.outputs.fit_ensemble.get_dict()
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    return _finite(value)


def _source_issues(inputs: ExafsCompareInputs) -> list[Issue]:
    given = [
        name
        for name in ("experiment", "experiment_file")
        if getattr(inputs, name) is not None
    ]
    if len(given) == 1:
        return []
    if not given:
        return [
            Issue(
                code="experiment_source_missing",
                message="Give one experiment source: experiment (XasData) or experiment_file.",
                field="experiment",
                hint="Set experiment to a chi(k) XasData, or experiment_file to a SinglefileData.",
            )
        ]
    return [
        Issue(
            code="experiment_source_conflict",
            message="Give experiment or experiment_file, not both.",
            field="experiment_file",
            hint="Remove one of them.",
        )
    ]


def _param_issues(inputs: ExafsCompareInputs) -> list[Issue]:
    issues = []
    for name, valid in _PARAM_SETS:
        try:
            validate_param_keys(getattr(inputs, name), valid, name)
        except ValueError as exc:
            issues.append(Issue(code="unknown_param", message=str(exc), field=name))
    if inputs.import_params and inputs.experiment_file is None:
        issues.append(
            Issue(
                code="import_params_without_file",
                message="import_params applies only when experiment_file is supplied.",
                field="import_params",
                hint="Remove import_params, or give experiment_file instead of experiment.",
            )
        )
    return issues


def archive_issues(node: Any) -> list[Issue]:
    if not isinstance(node, ExafsArchiveData):
        return [
            Issue(
                code="wrong_node_type",
                message=f"Node {node.uuid} is not an ExafsArchiveData.",
                field="archive",
            )
        ]
    if not node.is_ensemble:
        return [
            Issue(
                code="archive_not_ensemble",
                message=f"Node {node.uuid} is a batch shard, not a consolidated ensemble archive.",
                field="archive",
                hint="Use the archive output of an exafs.ensemble.v1 step, or a stored ensemble.",
            )
        ]
    return []


def file_issues(node: Any) -> list[Issue]:
    if not isinstance(node, orm.SinglefileData):
        return [
            Issue(
                code="wrong_node_type",
                message=f"Node {node.uuid} is not a SinglefileData.",
                field="experiment_file",
                hint="Give the UUID of an uploaded Athena .prj or ASCII spectrum.",
            )
        ]
    return []


def _overrides(inputs: ExafsCompareInputs) -> dict[str, Any]:
    overrides: dict[str, Any] = {
        "fit_params": dict(inputs.fit_params),
        "group_params": dict(inputs.group_params),
        "attribution_params": dict(inputs.attribution_params),
        "run_site_groups": inputs.run_site_groups,
        "run_attribution": inputs.run_attribution,
        "run_site_weights": inputs.run_site_weights,
    }
    if inputs.experiment_file is not None:
        overrides["import_params"] = dict(inputs.import_params)
    return overrides


def _extra(summary: ComparisonSummary) -> dict[str, Any]:
    diagnosis = summary.diagnosis
    return {
        "fit": summary.fit,
        "site_groups": summary.site_groups,
        "site_group_weights": summary.site_group_weights,
        "peaks": list(summary.peaks),
        "comparison": summary.comparison,
        "lineage": {"parent_uuids": list(summary.parent_uuids)},
        "exit_hint": (
            None
            if diagnosis is None
            else {
                "name": diagnosis.name,
                "cause": diagnosis.cause,
                "remedy": diagnosis.remedy,
            }
        ),
    }


class ExafsCompareTask(WorkChainTask):
    id: ClassVar[str] = "exafs.compare.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Compare an ensemble EXAFS archive with an experimental spectrum: fit S0^2 and delta-E0, "
        "group the sites, attribute the chi(R) peaks and fit the site-group weights. No "
        "calculation is launched."
    )
    targets: ClassVar[tuple[str, ...]] = ("local",)
    ref_fields: ClassVar[dict[str, str]] = {
        "archive": "ExafsArchiveData",
        "experiment": "XasData",
        "experiment_file": "SinglefileData",
    }
    input_model: ClassVar[type[Model]] = ExafsCompareInputs
    output_types: ClassVar[dict[str, str]] = {
        "experiment": "XasData",
        "fit_ensemble": "Dict",
        "site_groups": "Dict",
        "peak_attribution": "Dict",
        "site_group_weights": "Dict",
    }
    quantities: ClassVar[tuple[str, ...]] = ("calcjobs", "stored_bytes")
    units: ClassVar[dict[str, str]] = {
        "fit_s02": "dimensionless",
        "fit_e0_shift": "eV",
        "fit_rfactor": "dimensionless",
    }
    headlines: ClassVar[dict[str, HeadlineSpec]] = {
        "fit_s02": lambda node: _fit_value(node, "params", "s02", "value"),
        "fit_e0_shift": lambda node: _fit_value(node, "params", "e0_shift", "value"),
        "fit_rfactor": lambda node: _fit_value(node, "rfactor"),
    }
    usage: ClassVar[str] = (
        "Compares an ensemble archive with one experimental chi(k) spectrum. archive is "
        "{step, output: 'archive'} of an earlier exafs.ensemble.v1 step, or {uuid} of a stored "
        "ExafsArchiveData; it must be a consolidated ensemble, not a batch shard. The spectrum is "
        "either experiment (a chi(k) XasData: {uuid}, or {step, output: 'experiment'}) or "
        "experiment_file (a stored SinglefileData by {uuid}, an Athena .prj or ASCII file, "
        "imported with import_params: group, autobk, labels, kind). Give exactly one of them. "
        "fit_params, group_params and attribution_params take the plugin's keys, and an empty "
        "dict takes its defaults; run_site_groups, run_attribution and run_site_weights switch "
        "the steps on or off (site weights need two or more groups). Outputs: experiment "
        "(XasData), fit_ensemble (Fit A: S0^2 and delta-E0), site_groups, peak_attribution, "
        "site_group_weights (Dicts). Headlines: fit_s02 (dimensionless), fit_e0_shift (eV) and "
        "fit_rfactor (dimensionless), each cited to the compare node. The per-site and peak "
        "details are in extra; cite the Dict outputs by their UUIDs. It launches no CalcJob "
        "(calcjobs is 0)."
    )
    examples: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "task_id": "exafs.compare.v1",
            "version": 1,
            "inputs": {
                "archive": {"step": 0, "output": "archive"},
                "experiment_file": {"uuid": "<uuid of a stored SinglefileData>"},
                "import_params": {"labels": "energy,mu"},
            },
        },
        {
            "task_id": "exafs.compare.v1",
            "version": 1,
            "inputs": {
                "archive": {"uuid": "<uuid of a stored ExafsArchiveData>"},
                "experiment": {"uuid": "<uuid of a stored XasData>"},
                "fit_params": {"kweights": [2]},
                "run_attribution": False,
            },
        },
    )

    @classmethod
    def process_class(cls) -> type:
        return WorkflowFactory("feff.compare")

    def validate_inputs(self, inputs: ExafsCompareInputs, ctx: StepContext) -> list[Issue]:
        issues = _source_issues(inputs) + _param_issues(inputs)
        if isinstance(inputs.archive, NodeRef):
            node = _load(inputs.archive.uuid)
            if node is not None:
                issues += archive_issues(node)
        if isinstance(inputs.experiment, NodeRef):
            node = _load(inputs.experiment.uuid)
            if node is not None:
                issues += spectrum_issues(
                    node,
                    "experiment",
                    purpose="an EXAFS comparison",
                    hint="Give an experimental XasData with k and chi_k, or use experiment_file.",
                )
        if isinstance(inputs.experiment_file, NodeRef):
            node = _load(inputs.experiment_file.uuid)
            if node is not None:
                issues += file_issues(node)
        return issues

    def predict(self, inputs: ExafsCompareInputs, ctx: StepContext) -> Prediction:
        return Prediction(quantities={"calcjobs": 0, "stored_bytes": _BYTES_PER_COMPARISON})

    def make_builder(self, inputs: ExafsCompareInputs, ctx: BuildContext) -> Any:
        issues = _source_issues(inputs) + _param_issues(inputs)
        if issues:
            raise TaskError(issues)
        archive = ctx.refs["archive"]
        if inputs.experiment is not None:
            issues = spectrum_issues(
                ctx.refs["experiment"],
                "experiment",
                purpose="an EXAFS comparison",
                hint="Give an experimental XasData with k and chi_k, or use experiment_file.",
            )
        else:
            issues = file_issues(ctx.refs["experiment_file"])
        issues += archive_issues(archive)
        if issues:
            raise TaskError(issues)

        builder = self.process_class().get_builder()
        builder.archive = archive
        if inputs.experiment is not None:
            builder.experiment = ctx.refs["experiment"]
        else:
            builder.experiment_file = ctx.refs["experiment_file"]
            builder.import_params = orm.Dict(dict=dict(inputs.import_params))
        builder.fit_params = orm.Dict(dict=dict(inputs.fit_params))
        builder.group_params = orm.Dict(dict=dict(inputs.group_params))
        builder.attribution_params = orm.Dict(dict=dict(inputs.attribution_params))
        builder.run_site_groups = orm.Bool(inputs.run_site_groups)
        builder.run_attribution = orm.Bool(inputs.run_attribution)
        builder.run_site_weights = orm.Bool(inputs.run_site_weights)
        ctx.record(protocol=None, overrides=_overrides(inputs))
        return builder

    def summarise(self, node: Any) -> Envelope:
        envelope = super().summarise(node)
        summary = summarise_comparison(node)
        cause = summary.diagnosis.cause if summary.diagnosis is not None else None
        return envelope.model_copy(
            update={
                "exit": {"code": summary.exit_code, "message": summary.exit_message or cause},
                "warnings": list(summary.warnings),
                "extra": _extra(summary),
            }
        )


__all__ = ["ExafsCompareInputs", "ExafsCompareTask"]
