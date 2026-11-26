"""Stored chi(R) of an EXAFS spectrum (`exafs.chir.v1`), via aiida-feff's `feff.chir` workchain.

The plugin owns the Fourier transform and its defaults; this task passes the node and the
parameters given, and computes nothing. It launches no CalcJob: the workchain runs a calcfunction
in the daemon.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from aiida import orm
from aiida.common.exceptions import MultipleObjectsError, NotExistent
from aiida.plugins import WorkflowFactory
from aiida_feff.data.xasdata import XasData
from md_exafs.archive_series import KWEIGHT_RANGE, RMAX_MAX
from md_exafs.spectra import FT_DEFAULTS, FT_WINDOWS
from pydantic import Field

from aiida_tasks.models import Issue, Model, NodeRef, StepRef, TaskError
from aiida_tasks.task import BuildContext, Prediction, StepContext
from aiida_tasks.tasks.workchain import WorkChainTask

#: Four float64 arrays of up to ~1000 points (rmax at its ceiling), rounded up.
_BYTES_PER_CHIR = 40_000
_FT_KEYS = ("kmin", "kmax", "kweight", "dk", "rmax", "window")


class ExafsChirInputs(Model):
    xas_data: StepRef | NodeRef = Field(
        description=(
            "The spectrum to transform: an earlier exafs.ensemble.v1 step's grand average "
            "({step, output: 'averaged_xas__all'}), or a stored XasData by {uuid}, for example "
            "an `averaged_xas.all` or `averaged_xas.site_NNNN` output of an ensemble result."
        ),
    )
    kmin: float | None = Field(
        default=None, ge=0, description="Start of the k window, Å^-1. Unset: the plugin default."
    )
    kmax: float | None = Field(
        default=None, gt=0, description="End of the k window, Å^-1. Unset: the plugin default."
    )
    kweight: int | None = Field(
        default=None,
        ge=KWEIGHT_RANGE[0],
        le=KWEIGHT_RANGE[1],
        description="k-weighting exponent. Unset: the plugin default.",
    )
    dk: float | None = Field(
        default=None, ge=0, description="Window taper width, Å^-1. Unset: the plugin default."
    )
    rmax: float | None = Field(
        default=None,
        gt=0,
        le=RMAX_MAX,
        description="Largest R of the transform, Å. Unset: the plugin default.",
    )
    window: Literal[*FT_WINDOWS] | None = Field(  # type: ignore[valid-type]
        default=None, description="Window function. Unset: the plugin default."
    )


def _ft_params(inputs: ExafsChirInputs) -> dict[str, Any]:
    """The Fourier parameters the caller set; the plugin fills in the rest."""
    given = {key: getattr(inputs, key) for key in _FT_KEYS}
    return {key: value for key, value in given.items() if value is not None}


def stored_chir(node: Any) -> orm.ArrayData | None:
    """The `chir` output of a feff.ensemble or feff.chir process, None when it has none."""
    found = node.base.links.get_outgoing(link_label_filter="chir").all()
    return found[0].node if found else None


def _window_issues(params: dict[str, Any]) -> list[Issue]:
    merged = {**FT_DEFAULTS, **params}
    if merged["kmin"] < merged["kmax"]:
        return []
    return [
        Issue(
            code="invalid_ft_params",
            message=f"kmin ({merged['kmin']:g}) must be below kmax ({merged['kmax']:g}).",
            field="kmax" if "kmax" in params else "kmin",
            hint="Set kmin and kmax so that kmin < kmax; unset values take the plugin default.",
        )
    ]


def spectrum_issues(
    node: Any,
    field: str = "xas_data",
    *,
    purpose: str = "a Fourier transform",
    hint: str = "Use an averaged_xas output of an ensemble result.",
) -> list[Issue]:
    """Issues with a node that must hold a chi(k) spectrum: an XasData with k and chi_k."""
    if not isinstance(node, XasData):
        return [
            Issue(
                code="wrong_node_type",
                message=f"Node {node.uuid} is not an XasData.",
                field=field,
            )
        ]
    if not {"k", "chi_k"} <= set(node.get_arraynames()):
        return [
            Issue(
                code="no_chi_k",
                message=f"Node {node.uuid} has no chi(k): {purpose} needs k and chi_k.",
                field=field,
                hint=hint,
            )
        ]
    return []


class ExafsChirTask(WorkChainTask):
    id: ClassVar[str] = "exafs.chir.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Fourier-transform an EXAFS chi(k) spectrum to chi(R) and store the result, with "
        "chosen transform parameters. No calculation is launched."
    )
    targets: ClassVar[tuple[str, ...]] = ("local",)
    ref_fields: ClassVar[dict[str, str]] = {"xas_data": "XasData"}
    input_model: ClassVar[type[Model]] = ExafsChirInputs
    output_types: ClassVar[dict[str, str]] = {"chir": "ArrayData"}
    quantities: ClassVar[tuple[str, ...]] = ("calcjobs", "stored_bytes")
    usage: ClassVar[str] = (
        "Stores chi(R) of one chi(k) spectrum, computed by aiida-feff's feff.chir with the "
        "Fourier parameters given. An exafs.ensemble.v1 result already stores its grand "
        "average's chi(R) at the plugin defaults as the chir output: use this task only for "
        "other parameters. xas_data is {step, output: 'averaged_xas__all'} of an earlier "
        "exafs.ensemble.v1 step, or {uuid} of a stored XasData (an averaged_xas.all or "
        "averaged_xas.site_NNNN output, from the result's outputs). kmin, kmax, kweight, dk, "
        "rmax and window are optional and unset ones take the plugin's defaults; the values "
        "used are recorded on the output as fourier_params, and chi(R) has units "
        "Å^-(kweight+1). Output: chir (ArrayData with r, chir_mag, chir_re, chir_im). No "
        "headline: cite the chir node. It launches no CalcJob (calcjobs is 0)."
    )
    examples: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "task_id": "exafs.chir.v1",
            "version": 1,
            "inputs": {"xas_data": {"step": 1, "output": "averaged_xas__all"}},
        },
        {
            "task_id": "exafs.chir.v1",
            "version": 1,
            "inputs": {
                "xas_data": {"uuid": "<uuid of a stored XasData>"},
                "kmin": 2.0,
                "kmax": 12.0,
                "kweight": 3,
            },
        },
    )

    @classmethod
    def process_class(cls) -> type:
        return WorkflowFactory("feff.chir")

    def validate_inputs(self, inputs: ExafsChirInputs, ctx: StepContext) -> list[Issue]:
        issues = _window_issues(_ft_params(inputs))
        if isinstance(inputs.xas_data, NodeRef):
            try:
                node = orm.load_node(uuid=inputs.xas_data.uuid)
            except (NotExistent, MultipleObjectsError, ValueError):
                return issues
            issues += spectrum_issues(node)
        return issues

    def predict(self, inputs: ExafsChirInputs, ctx: StepContext) -> Prediction:
        return Prediction(quantities={"calcjobs": 0, "stored_bytes": _BYTES_PER_CHIR})

    def make_builder(self, inputs: ExafsChirInputs, ctx: BuildContext) -> Any:
        issues = spectrum_issues(ctx.refs["xas_data"])
        if issues:
            raise TaskError(issues)
        params = _ft_params(inputs)
        ctx.record(protocol=None, overrides=params)
        builder = self.process_class().get_builder()
        builder.xas_data = ctx.refs["xas_data"]
        builder.ft_params = orm.Dict(params)
        return builder

    def envelope_extra(self, node: Any) -> dict[str, Any]:
        chir = stored_chir(node)
        if chir is None:
            return {}
        return {"fourier_params": chir.base.attributes.get("fourier_params")}
