"""MD trajectory to ensemble-averaged EXAFS (`exafs.ensemble.v1`), via aiida-feff's `feff.ensemble`.

The plugin owns the physics: protocols, validation, the result summary and exit hints. This
module selects frames, resolves the absorber against the trajectory, and maps plugin output
onto the shared envelope.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from aiida import orm
from aiida.common.exceptions import NotExistent
from aiida.plugins import WorkflowFactory
from aiida_feff import summary as feff_summary
from aiida_feff.data.parameters import FeffParameters
from aiida_feff.protocols import get_builder_from_protocol, get_protocol
from aiida_feff.remediation import describe_exit
from aiida_feff.summary import SCHEMA_VERSION, TASK_ID
from aiida_feff.validation import validate_inputs as validate_feff_inputs
from aiida_feff.workflows.ensemble import EnsembleExafsWorkChain
from ase.data import chemical_symbols
from pydantic import Field

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import STEP_STATES, Envelope, Issue, Model, NodeRef, StepRef, TaskError
from aiida_tasks.targets import metadata_options
from aiida_tasks.task import BuildContext, Prediction, StepContext, StepOutcome, Task

_PARTIAL_EXIT = EnsembleExafsWorkChain.exit_codes.ERROR_PARTIAL_FAILURE.status
_ELEMENTS = frozenset(chemical_symbols[1:])
#: Rough size of one stored spectrum: about 400 k-points in three float64 columns, rounded up.
_BYTES_PER_SPECTRUM = 10_000
#: Plugin validation codes that are not errors here: the code is supplied at build time.
_CODE_SUPPLIED_LATER = frozenset({"missing_code"})


def select_frames(
    n_frames: int,
    skip_frames: int = 0,
    sample_interval: int = 1,
    step_ids: list[int] | None = None,
) -> list[int]:
    """Return the sorted trajectory frame indices an ensemble run computes.

    ``step_ids`` are 0-based frame indices and win over ``skip_frames`` and
    ``sample_interval``. Otherwise frames start at ``skip_frames`` and are taken every
    ``sample_interval``. An empty result is returned, not raised; callers report it.

    Raises:
        ValueError: A frame index is outside ``0..n_frames-1``, or ``skip_frames`` is negative
            or ``sample_interval`` is below 1.
    """
    if step_ids is not None:
        bad = [i for i in step_ids if not 0 <= i < n_frames]
        if bad:
            raise ValueError(f"frame indices {bad} are outside 0..{n_frames - 1}")
        return sorted(set(step_ids))
    if skip_frames < 0:
        raise ValueError(f"skip_frames must be >= 0, got {skip_frames}")
    if sample_interval < 1:
        raise ValueError(f"sample_interval must be >= 1, got {sample_interval}")
    return list(range(skip_frames, n_frames, sample_interval))


def check_trajectory_cells(node: orm.TrajectoryData) -> list[Issue]:
    """Reject a trajectory whose stored cells are all zero (a non-periodic MD run).

    aiida-feff does not catch this case, and a FEFF cluster cannot be built without a cell.
    A trajectory with no ``cells`` array is left to the plugin, which reports it.
    """
    if "cells" not in node.get_arraynames() or np.any(node.get_array("cells")):
        return []
    return [_zero_cells_issue()]


def _zero_cells_issue() -> Issue:
    return Issue(
        code="zero_cells",
        message=(
            "The MD run was non-periodic: every cell is zero, and a FEFF cluster needs a cell."
        ),
        field="trajectory",
        hint="Give the MD step a periodic structure with a non-zero cell.",
    )


class ExafsEnsembleInputs(Model):
    trajectory: StepRef | NodeRef = Field(
        description=(
            "The MD trajectory to average over: a reference to an earlier step's output "
            "({step, output}), or a stored TrajectoryData by {uuid}."
        ),
    )
    absorber: str | int | list[int] = Field(
        description=(
            "Absorbing atom(s), with no default. 'Fe' means every Fe atom; 'Fe:0,1' means "
            "the 1st and 2nd Fe atoms; an int or a list of ints means those 0-based atom "
            "indices. Indices refer to the MD input structure's atom order after the supercell."
        ),
    )
    edge: Literal["K", "L1", "L2", "L3", "M1", "M2", "M3", "M4", "M5"] = Field(
        description="X-ray absorption edge, with no default, e.g. 'K' for Fe or Cu K-edge.",
    )
    protocol: Literal["fast", "moderate", "precise"] = Field(
        default="moderate",
        description=(
            "Cluster size and cost. fast: 4.0 Å cluster, for screening only. moderate: 5.5 Å, "
            "the default. precise: 8.0 Å, the most expensive."
        ),
    )
    skip_frames: int = Field(
        default=0,
        ge=0,
        description=(
            "Drop this many leading frames. The first frame is the unthermalised input "
            "structure, so skipping some frames is usually right. Ignored when step_ids is set."
        ),
    )
    sample_interval: int = Field(
        default=1,
        ge=1,
        description="Take every N-th frame after skip_frames. Ignored when step_ids is set.",
    )
    step_ids: list[int] | None = Field(
        default=None,
        description=(
            "Explicit 0-based frame indices to compute, e.g. [0, 50, 100]. They are frame "
            "positions in the trajectory, not MD step numbers. When given, this wins over "
            "skip_frames and sample_interval, which are then ignored. Leave null to use "
            "skip_frames and sample_interval."
        ),
    )


def _parse_indices(text: str, absorber: str) -> list[int]:
    parts = text.split(",")
    if not all(part.isdigit() for part in parts):
        raise ValueError(f"'{absorber}': the part after ':' must be comma-separated indices")
    return [int(part) for part in parts]


def _resolve_absorber(absorber: str | int | list[int], symbols: list[str]) -> list[int]:
    """Return the sorted absolute atom indices an absorber spec selects.

    Raises:
        ValueError: The spec selects no atoms, mixes elements, or is out of range.
    """
    n = len(symbols)
    if isinstance(absorber, str):
        element, sep, relative = absorber.partition(":")
        if element not in _ELEMENTS:
            raise ValueError(f"'{absorber}' is not an element symbol or 'Element:relative_indices'")
        matches = [i for i, s in enumerate(symbols) if s == element]
        if not sep:
            if not matches:
                raise ValueError(f"the trajectory has no {element} atoms")
            return matches
        picks = _parse_indices(relative, absorber)
        if max(picks) >= len(matches):
            raise ValueError(
                f"'{absorber}' asks for {element} atom {max(picks)}, "
                f"but there are {len(matches)} {element} atoms"
            )
        return sorted({matches[p] for p in picks})

    indices = [absorber] if isinstance(absorber, int) else list(absorber)
    if not indices:
        raise ValueError("the absorber lists no atoms")
    bad = [i for i in indices if not 0 <= i < n]
    if bad:
        raise ValueError(f"absorber indices {bad} are outside 0..{n - 1}")
    elements = {symbols[i] for i in indices}
    if len(elements) > 1:
        raise ValueError(f"absorber indices must all be one element, got {sorted(elements)}")
    return sorted(set(indices))


def _selection_issues(inputs: ExafsEnsembleInputs, n_frames: int) -> list[Issue]:
    issues: list[Issue] = []
    if inputs.step_ids is not None:
        if not inputs.step_ids:
            return [
                Issue(
                    code="empty_step_ids",
                    message="step_ids is empty.",
                    field="step_ids",
                    hint="Give at least one frame index, or leave step_ids null.",
                )
            ]
        bad = [i for i in inputs.step_ids if not 0 <= i < n_frames]
        if bad:
            issues.append(
                Issue(
                    code="step_ids_out_of_range",
                    message=f"step_ids {bad} are outside frames 0..{n_frames - 1}.",
                    field="step_ids",
                )
            )
        if len(set(inputs.step_ids)) < len(inputs.step_ids):
            issues.append(
                Issue(
                    code="duplicate_step_ids",
                    message="step_ids contains duplicates; each duplicate is one frame.",
                    field="step_ids",
                    severity="warning",
                )
            )
        if inputs.skip_frames or inputs.sample_interval != 1:
            issues.append(
                Issue(
                    code="selection_ignored",
                    message="step_ids is set, so skip_frames and sample_interval are ignored.",
                    field="step_ids",
                    severity="warning",
                )
            )
        return issues

    if inputs.skip_frames >= n_frames:
        return [
            Issue(
                code="skip_frames_out_of_range",
                message=f"skip_frames={inputs.skip_frames} skips all {n_frames} frames.",
                field="skip_frames",
                hint="Use a smaller skip_frames.",
            )
        ]
    if not select_frames(n_frames, inputs.skip_frames, inputs.sample_interval):
        return [
            Issue(code="no_frames", message="The selection yields no frames.", field="trajectory")
        ]
    return issues


def _absorber_issues(inputs: ExafsEnsembleInputs, symbols: list[str]) -> list[Issue]:
    try:
        _resolve_absorber(inputs.absorber, symbols)
    except ValueError as exc:
        return [Issue(code="absorber_unresolved", message=str(exc), field="absorber")]
    return []


def _source_error(code: str, message: str) -> tuple[None, list[Issue]]:
    return None, [Issue(code=code, message=message, field="trajectory")]


@dataclass(frozen=True)
class _Source:
    """Frame count and element symbols of the trajectory an input refers to.

    ``node`` is the stored trajectory for a NodeRef, and None for a StepRef, whose trajectory
    does not exist until the upstream step runs. ``periodic`` is the upstream prediction's flag
    (None when unknown or for a NodeRef, which is checked from its cells instead).
    """

    n_frames: int
    symbols: list[str]
    node: orm.TrajectoryData | None
    periodic: bool | None = None


def _resolve_source(
    ref: StepRef | NodeRef, upstream: dict[int, Prediction]
) -> tuple[_Source | None, list[Issue]]:
    if isinstance(ref, StepRef):
        prediction = upstream.get(ref.step)
        if prediction is None:
            return _source_error(
                "upstream_missing", f"Step {ref.step} has no prediction to read from."
            )
        shape = prediction.shapes.get(ref.output)
        if not shape or "n_frames" not in shape or "symbols" not in shape:
            return _source_error(
                "upstream_output_unknown",
                f"Step {ref.step} does not predict '{ref.output}' with n_frames and symbols.",
            )
        return (
            _Source(
                int(shape["n_frames"]),
                list(shape["symbols"]),
                None,
                periodic=shape.get("periodic"),
            ),
            [],
        )

    try:
        node = orm.load_node(uuid=ref.uuid)
    except NotExistent:
        return _source_error("unknown_trajectory", f"No node with uuid {ref.uuid}.")
    if not isinstance(node, orm.TrajectoryData):
        return _source_error("wrong_node_type", f"Node {ref.uuid} is not a TrajectoryData.")
    if "positions" not in node.get_arraynames():
        return _source_error("trajectory_missing_positions", "The trajectory has no positions.")
    symbols = list(node.base.attributes.get("symbols", []))
    if not symbols:
        return _source_error("trajectory_missing_symbols", "The trajectory has no symbols.")
    return _Source(int(node.get_shape("positions")[0]), symbols, node), []


def _step_ids_of(node: orm.TrajectoryData, frames: list[int]) -> list[int]:
    """Map frame indices to the trajectory's MD step IDs, which aiida-feff takes."""
    steps = node.get_array("steps")
    return [int(steps[i]) for i in frames]


def _node_issues(node: orm.TrajectoryData, inputs: ExafsEnsembleInputs) -> list[Issue]:
    """Checks that need the stored trajectory: cells, step IDs, selection, absorber."""
    issues = check_trajectory_cells(node)
    issues += _selection_issues(inputs, int(node.get_shape("positions")[0]))
    issues += _absorber_issues(inputs, list(node.base.attributes.get("symbols", [])))
    return issues


def _feff_issues(data: Any, ignore: frozenset[str] = frozenset()) -> list[Issue]:
    """Run aiida-feff's validation and map its report onto Issues."""
    report = validate_feff_inputs(data)
    mapped = [
        Issue(code=i.code, message=i.message, field=i.field, severity=severity)
        for severity, items in (("error", report.errors), ("warning", report.warnings))
        for i in items
        if i.code not in ignore
    ]
    return mapped


def _plugin_data(node: orm.TrajectoryData, inputs: ExafsEnsembleInputs, frames: list[int]) -> dict:
    """The workchain inputs that do not need a code, for plugin validation at propose time."""
    key = "absorbing_atom" if isinstance(inputs.absorber, int) else "absorbing_atoms"
    parameters = {
        **get_protocol(inputs.protocol).parameters,
        "edge": inputs.edge,
        key: inputs.absorber,
    }
    return {
        "trajectory": node,
        "step_ids": orm.List(_step_ids_of(node, frames)),
        "parameters": FeffParameters(dict=parameters),
    }


def _outputs(artifacts: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    if artifacts.get("archive"):
        out["archive"] = artifacts["archive"]["uuid"]
    for key, ref in artifacts.get("averaged_xas", {}).items():
        out[f"averaged_xas.{key}"] = ref["uuid"]
    if artifacts.get("path_contributions"):
        out["path_contributions"] = artifacts["path_contributions"]["uuid"]
    return out


class ExafsEnsembleTask(Task):
    id: ClassVar[str] = TASK_ID
    version: ClassVar[int] = SCHEMA_VERSION
    description: ClassVar[str] = (
        "Ensemble-averaged EXAFS chi(k) and chi(R) from an MD trajectory, one FEFF run per "
        "selected frame and absorber site. Choose the absorber and edge; the frames can be "
        "thinned with skip_frames and sample_interval, or chosen with step_ids."
    )
    targets: ClassVar[tuple[str, ...]] = ("local", "scarf")
    code_roles: ClassVar[tuple[str, ...]] = ("feff", "python")
    optional_code_roles: ClassVar[tuple[str, ...]] = ("python",)
    structure_field: ClassVar[str | None] = None
    ref_fields: ClassVar[dict[str, str]] = {"trajectory": "TrajectoryData"}
    input_model: ClassVar[type[Model]] = ExafsEnsembleInputs
    output_types: ClassVar[dict[str, str]] = {
        "averaged_xas": "XasData",
        "archive": "ExafsArchiveData",
        "n_failed": "Int",
        "path_contributions": "PathContributionsData",
    }
    quantities: ClassVar[tuple[str, ...]] = ("feff_jobs", "stored_bytes", "calcjobs")
    units: ClassVar[dict[str, str]] = {"chir_first_peak_r_uncorrected": "Å"}
    pins: ClassVar[dict[str, Any]] = {"default_protocol": "moderate"}
    usage: ClassVar[str] = (
        "Ensemble-averaged EXAFS chi(k) and chi(R) from an MD trajectory: one FEFF calculation "
        "per selected frame and absorber site, averaged over frames. Usually chained after "
        "mlip.md.v1, with trajectory {step: <index of that step>, output: traj_output}, or a "
        "stored TrajectoryData given by {uuid}. absorber and edge have no defaults: set them. "
        "absorber is an element symbol (every atom of that element, e.g. Fe), 'Fe:0,1' (the 1st "
        "and 2nd Fe atoms), or 0-based atom indices (an int or a list of ints, counted after the "
        "supercell). edge is K, L1, L2, L3 or M1 to M5. protocol: fast (4.0 Å cluster, for "
        "screening only), moderate (5.5 Å, the default), or precise (8.0 Å, the most expensive). "
        "Frames: skip_frames drops leading frames (the first is the unthermalised input, so "
        "skipping some is usually right); sample_interval keeps every N-th frame; step_ids gives "
        "explicit 0-based frame positions and overrides both. The cost is one job per frame and "
        "site: see feff_jobs in the predicted quantities. Outputs: averaged_xas (XasData), "
        "archive (ExafsArchiveData), path_contributions and n_failed. Headline: "
        "chir_first_peak_r_uncorrected (Å) and chir_first_peak_amplitude. The archive's series "
        "view gives the plot-ready spectra. A partial exit (some frames failed) pauses the plan "
        "on partial_outcome."
    )
    examples: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "task_id": "exafs.ensemble.v1",
            "version": 1,
            "inputs": {
                "trajectory": {"step": 0, "output": "traj_output"},
                "absorber": "Fe",
                "edge": "K",
                "skip_frames": 1,
            },
        },
        {
            "task_id": "exafs.ensemble.v1",
            "version": 1,
            "inputs": {
                "trajectory": {"uuid": "<uuid of a stored TrajectoryData>"},
                "absorber": "Fe:0,1",
                "edge": "K",
                "protocol": "fast",
                "step_ids": [0, 50, 100],
            },
        },
    )

    @classmethod
    def process_class(cls) -> type:
        return WorkflowFactory("feff.ensemble")

    def validate_inputs(self, inputs: ExafsEnsembleInputs, ctx: StepContext) -> list[Issue]:
        source, issues = _resolve_source(inputs.trajectory, ctx.upstream)
        if source is None:
            return issues
        if source.node is None:
            if source.periodic is False:
                issues.append(_zero_cells_issue())
            issues += _selection_issues(inputs, source.n_frames)
            issues += _absorber_issues(inputs, source.symbols)
            return issues

        issues += _node_issues(source.node, inputs)
        if any(i.severity == "error" for i in issues):
            return issues
        frames = select_frames(
            source.n_frames, inputs.skip_frames, inputs.sample_interval, inputs.step_ids
        )
        data = _plugin_data(source.node, inputs, frames)
        return issues + _feff_issues(data, ignore=_CODE_SUPPLIED_LATER)

    def predict(self, inputs: ExafsEnsembleInputs, ctx: StepContext) -> Prediction:
        source, _ = _resolve_source(inputs.trajectory, ctx.upstream)
        if source is None:
            return Prediction()
        try:
            sites = _resolve_absorber(inputs.absorber, source.symbols)
            frames = select_frames(
                source.n_frames, inputs.skip_frames, inputs.sample_interval, inputs.step_ids
            )
        except ValueError:
            return Prediction()
        n_jobs = len(frames) * len(sites)
        # One FeffCalculation per (frame, site): the adapter sets neither batch_size nor
        # precompute_potentials, so feff.ensemble launches no other CalcJob.
        return Prediction(
            quantities={
                "feff_jobs": n_jobs,
                "calcjobs": n_jobs,
                "stored_bytes": (n_jobs + len(sites) + 1) * _BYTES_PER_SPECTRUM,
            },
            shapes={"averaged_xas": {"n_sites": len(sites), "n_frames": len(frames)}},
        )

    def build_inputs(self, inputs: ExafsEnsembleInputs, ctx: BuildContext) -> Any:
        node: orm.TrajectoryData = ctx.refs["trajectory"]
        issues = _node_issues(node, inputs)
        if any(i.severity == "error" for i in issues):
            raise TaskError(issues)
        frames = select_frames(
            int(node.get_shape("positions")[0]),
            inputs.skip_frames,
            inputs.sample_interval,
            inputs.step_ids,
        )
        ctx.record(protocol=inputs.protocol, overrides={"parameters": {}, "workchain": {}})
        builder = get_builder_from_protocol(
            ctx.codes["feff"],
            trajectory=node,
            absorber=inputs.absorber,
            edge=inputs.edge,
            protocol=inputs.protocol,
            python_code=ctx.codes.get("python"),
            step_ids=_step_ids_of(node, frames),
        )
        errors = [i for i in _feff_issues(builder) if i.severity == "error"]
        if errors:
            raise TaskError(errors)
        builder.options = orm.Dict(dict=self.scheduler_options(inputs, ctx.target)["feff"])
        return builder

    def scheduler_options(
        self, inputs: ExafsEnsembleInputs, target: TargetConfig
    ) -> dict[str, dict[str, Any]]:
        options = metadata_options(target, "feff")
        if not options["resources"]:
            # aiida-feff applies its own default resources only when the key is absent.
            del options["resources"]
        return {"feff": options}

    def classify(self, node: Any) -> StepOutcome:
        if node.exit_status == _PARTIAL_EXIT:
            return "partial"
        return "finished" if node.exit_status == 0 else "failed"

    def summarise(self, node: Any) -> Envelope:
        raw = feff_summary.summarise(node)
        exit_info = raw["exit"]
        hint = (
            describe_exit(node.process_label, exit_info["code"])
            if exit_info["code"] is not None
            else None
        )
        if raw["status"] not in STEP_STATES:
            raise ValueError(f"aiida-feff reported unknown status {raw['status']!r}")

        cite = f"{self.id} pk={node.pk}"
        units = raw["units"]
        results = raw["results"]
        headline = {}
        for key in ("chir_first_peak_r_uncorrected", "chir_first_peak_amplitude"):
            value, unit = results.get(key), units.get(key)
            if value is not None and unit is not None:
                headline[key] = {"value": value, "unit": unit, "cite": cite}

        outputs = _outputs(raw["artifacts"])
        extra: dict[str, Any] = {
            "partial": raw["partial"],
            "results": results,
            "units": units,
            "inputs": raw["inputs"],
            "lineage": raw["lineage"],
            "exit_hint": {
                "name": exit_info["name"],
                "cause": exit_info["cause"],
                "remedy": exit_info["remedy"],
            },
        }

        return Envelope(
            task_id=self.id,
            task_version=self.version,
            uuid=node.uuid,
            pk=node.pk,
            status=raw["status"],
            exit={
                "code": exit_info["code"],
                "message": exit_info["message"] or (hint.cause if hint is not None else None),
            },
            headline=headline,
            flags=dict(raw["flags"]),
            outputs=outputs,
            warnings=list(raw["warnings"]),
            extra=extra,
        )

    def flags(self, node: Any) -> dict[str, bool | None]:
        return dict(feff_summary.summarise(node)["flags"])
