"""Stored chi(R) of an EXAFS spectrum (`exafs.chir.v1`), via aiida-feff's `feff.chir` workchain.

The task is declared in `manifests/exafs_chir.yaml`; this module is its hook (see `declarative`).
The plugin owns the Fourier transform and its defaults; the task passes the node and the
parameters given, and computes nothing. It launches no CalcJob: the workchain runs a calcfunction
in the daemon.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

from aiida import orm
from aiida.common.exceptions import MultipleObjectsError, NotExistent
from aiida_feff.data.xasdata import XasData
from md_exafs.spectra import FT_DEFAULTS

from aiida_tasks.models import Issue, NodeRef, TaskError
from aiida_tasks.task import Prediction
from aiida_tasks.tasks.declarative import load_declarative_task

#: Four float64 arrays of up to ~1000 points (rmax at its ceiling), rounded up.
_BYTES_PER_CHIR = 40_000
_FT_KEYS = ("kmin", "kmax", "kweight", "dk", "rmax", "window")
_MANIFEST = Path(__file__).parent / "manifests" / "exafs_chir.yaml"


@cache
def _task():
    return load_declarative_task(_MANIFEST)


def __getattr__(name: str) -> Any:
    if name == "ExafsChirTask":
        return _task()
    if name == "ExafsChirInputs":
        return _task().input_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _ft_params(inputs: Any) -> dict[str, Any]:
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


def validate_inputs(task, inputs, ctx):
    issues = _window_issues(_ft_params(inputs))
    if isinstance(inputs.xas_data, NodeRef):
        try:
            node = orm.load_node(uuid=inputs.xas_data.uuid)
        except (NotExistent, MultipleObjectsError, ValueError):
            return issues
        issues += spectrum_issues(node)
    return issues


def predict(task, inputs, ctx):
    return Prediction(quantities={"calcjobs": 0, "stored_bytes": _BYTES_PER_CHIR})


def pre_build(task, inputs, ctx):
    issues = spectrum_issues(ctx.refs["xas_data"])
    if issues:
        raise TaskError(issues)


def envelope_extra(task, node):
    chir = stored_chir(node)
    if chir is None:
        return {}
    return {"fourier_params": chir.base.attributes.get("fourier_params")}
