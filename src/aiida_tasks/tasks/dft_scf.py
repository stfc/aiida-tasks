"""DFT self-consistent field run (`dft.scf.v1`) over aiida-quantumespresso's `PwBaseWorkChain`.

The task is declared in `manifests/dft_scf.yaml`; this module is its hook (see `declarative`). The
plugin owns the physics: the `balanced` protocol, its convergence thresholds and the cutoffs of the
pseudopotential family. The hooks select the family, pin the inherited values into the input, and
map the stored output onto the shared envelope. Nothing else is overridden.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

from aiida_tasks.models import StepRef
from aiida_tasks.structure import to_structure_data
from aiida_tasks.targets import metadata_options
from aiida_tasks.tasks import qe_common
from aiida_tasks.tasks.declarative import load_declarative_task
from aiida_tasks.tasks.qe_common import PSEUDO_FAMILY, PW_ROLE

_MANIFEST = Path(__file__).parent / "manifests" / "dft_scf.yaml"


@cache
def _task():
    return load_declarative_task(_MANIFEST)


def __getattr__(name: str) -> Any:
    if name == "DftScfTask":
        return _task()
    if name == "DftScfInputs":
        return _task().input_model
    if name == "PROTOCOL":
        return _task()._manifest.protocol
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def preflight(task, target):
    return qe_common.preflight_issues()


def validate_inputs(task, inputs, ctx):
    if isinstance(inputs.structure, StepRef):
        derived = task.structure_prediction(inputs, ctx)
        if derived is None or derived.symbols is None:
            return []
        return qe_common.symbol_issues(derived.symbols)
    return qe_common.structure_issues(to_structure_data(ctx.structure))


def overrides(task, inputs, ctx):
    return qe_common.pw_overrides(*qe_common.pseudo_inputs(task.require_structure(ctx)))


def protocol_kwargs(task, inputs, ctx):
    """The operator's scheduler options go to the plugin as `options=`. A composite plugin
    workchain validates each sub-builder against the code's scheduler when it assigns it, before
    `build_inputs` writes the options, and its own default resources hold only `num_machines`."""
    return {
        "options": metadata_options(
            ctx.target,
            PW_ROLE,
            omp_threads=task.omp_threads(inputs, PW_ROLE),
            **task.scheduler_overrides(inputs, PW_ROLE),
        )
    }


def _input_parameters(node: Any) -> dict[str, Any]:
    links = node.base.links.get_incoming(link_label_filter="pw__parameters").all()
    return links[0].node.get_dict() if links else {}


def envelope_extra(task, node):
    return {
        "pseudo_family": PSEUDO_FAMILY,
        "protocol": task._manifest.protocol,
        "parameters": _input_parameters(node),
    }
