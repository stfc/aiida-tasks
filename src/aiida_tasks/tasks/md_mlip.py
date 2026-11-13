"""MLIP molecular dynamics (`md.mlip.v1`) over aiida-mlip's `mlip.md` calcjob.

The MACE run happens in the janus container behind the `janus` code role. This module builds
inputs and reads stored outputs; it never imports MLIP runtimes.
"""

from __future__ import annotations

import math
import re
import subprocess
from datetime import datetime
from importlib import metadata
from typing import Any, ClassVar, Literal

import numpy as np
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from pydantic import Field

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import Envelope, Issue, Model, StepRef, StructureInput
from aiida_tasks.status import derive_status
from aiida_tasks.targets import metadata_options
from aiida_tasks.task import (
    BuildContext,
    PredictedStructure,
    Prediction,
    StepContext,
    StepOutcome,
    Task,
)

Ensemble = Literal[
    "nph",
    "npt",
    "nve",
    "nvt",
    "nvt-nh",
    "nvt-csvr",
    "npt-mtk",
    "npt-mtk-iso",
    "npt-mtk-aniso",
]

MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "mace-mp-0-medium": {
        "family": "mace",
        "uri": (
            "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/"
            "2023-12-03-mace-128-L1_epoch-199.model"
        ),
        "architecture": "mace",
    },
}

TRAJ_FILE = "aiida-traj.xyz"
STATS_FILE = "aiida-stats.dat"
TARGET_FRAMES = 150
MAX_WALLCLOCK_S = 12 * 3600
SUMMARY_TIME_FORMAT = "%d/%m/%Y, %H:%M:%S"
JANUS_ROLE = "janus"
JANUS_DIST = "janus-core"
MLIP_DIST = "aiida-mlip"
JANUS_CHECK_TIMEOUT_S = 120
VERSION_PATTERN = re.compile(r"(\d+\.\d+(?:\.\d+)?[^\s]*)")


class MdMlipInput(Model):
    structure: StructureInput = Field(
        description="Starting structure: {mp_id}, {cif: text}, {uuid} of a StructureData, "
        "or {step, output} of an earlier step."
    )
    supercell: tuple[int, int, int] = Field(
        (1, 1, 1),
        description=(
            "Repeat counts along a, b, c. Materials Project primitive cells are often too "
            "small for MD; the approval card shows the resulting atom count."
        ),
    )
    ensemble: Ensemble = Field(
        "nvt",
        description=(
            "Thermodynamic ensemble, named as in janus. nvt uses a Langevin thermostat; "
            "nve has no thermostat."
        ),
    )
    temperature: float = Field(300.0, description="Target temperature in kelvin (K).")
    steps: int = Field(1000, description="Number of MD steps (at least 1).")
    timestep: float = Field(1.0, description="Integrator timestep in femtoseconds (fs).")
    model: str = Field(
        "mace-mp-0-medium",
        description=f"MLIP model name. One of: {', '.join(MODEL_REGISTRY)}.",
    )
    traj_every: int | None = Field(
        None,
        description=(
            "Save a trajectory frame every N steps. Frames stored = steps // traj_every + 1, "
            "including step 0 (the unthermalised input). Null picks a value giving about "
            "150 frames."
        ),
    )
    stats_every: int | None = Field(
        None,
        description="Write thermodynamic statistics every N steps. Null picks about 150 rows.",
    )


def _default_every(steps: int) -> int:
    return max(1, math.ceil(steps / TARGET_FRAMES))


def _traj_every(inputs: MdMlipInput) -> int:
    return inputs.traj_every if inputs.traj_every is not None else _default_every(inputs.steps)


def _stats_every(inputs: MdMlipInput) -> int:
    return inputs.stats_every if inputs.stats_every is not None else _default_every(inputs.steps)


def _n_frames(steps: int, traj_every: int) -> int:
    return steps // traj_every + 1


def _wall_time(results: dict[str, Any]) -> float | None:
    try:
        start = datetime.strptime(results["start_time"], SUMMARY_TIME_FORMAT)
        end = datetime.strptime(results["end_time"], SUMMARY_TIME_FORMAT)
    except (KeyError, TypeError, ValueError):
        return None
    return (end - start).total_seconds()


def _trajectory_shape(node: Any) -> dict[str, Any]:
    """Frame count, symbols and periodicity of a stored TrajectoryData, as predict reports them."""
    symbols = list(node.base.attributes.get("symbols", []))
    names = node.get_arraynames()
    return {
        "n_frames": int(node.get_shape("positions")[0]),
        "symbols": symbols,
        "natoms": len(symbols),
        "periodic": bool(np.any(node.get_array("cells"))) if "cells" in names else None,
    }


def _janus_unavailable(message: str) -> Issue:
    return Issue(
        code="janus_unavailable",
        message=message,
        field="target",
        hint=(
            "fix the janus code label on this target, or rebuild the janus image with a "
            f"{JANUS_DIST} that satisfies {MLIP_DIST}'s pin"
        ),
    )


def _janus_check(label: str) -> tuple[bool, str]:
    """Run `janus --version` in the janus image and compare it with aiida-mlip's pin.

    Calls the docker CLI directly. Needs the AiiDA profile loaded on the calling thread.
    """
    from aiida import orm
    from aiida.common.exceptions import NotExistent

    try:
        code = orm.load_code(label)
    except NotExistent:
        return False, f"janus code {label!r} does not exist in the AiiDA profile"
    if not isinstance(code, orm.ContainerizedCode):
        return False, f"janus code {label!r} is not a containerized code"
    try:
        required = _janus_requirement()
    except RuntimeError as exc:
        return False, str(exc)
    cmd = ["docker", "run", "--rm", code.image_name, str(code.filepath_executable), "--version"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=JANUS_CHECK_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"could not run {' '.join(cmd)}: {exc}"
    output = f"{result.stdout}\n{result.stderr}"
    return _janus_version_verdict(result.returncode, output, code.image_name, required, cmd)


def _janus_version_verdict(
    returncode: int, output: str, image: str, required: SpecifierSet, cmd: list[str]
) -> tuple[bool, str]:
    command = " ".join(cmd)
    if returncode != 0:
        return False, f"{command} exited {returncode}: {output.strip()}"
    match = VERSION_PATTERN.search(output)
    if match is None:
        return False, f"no version number in the output of {command}: {output.strip()}"
    found = match.group(1)
    try:
        found_version = Version(found)
    except ValueError:
        return False, f"unparseable janus version {found!r} from image {image!r}"
    if found_version not in required:
        return False, (
            f"{JANUS_DIST} {found} in image {image!r} does not satisfy {MLIP_DIST} "
            f"{metadata.version(MLIP_DIST)}'s requirement {required}; rebuild the janus image "
            f"with a matching {JANUS_DIST}"
        )
    return True, f"{JANUS_DIST} {found} in image {image!r} satisfies {required}"


def _janus_requirement() -> SpecifierSet:
    try:
        lines = metadata.requires(MLIP_DIST) or []
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"{MLIP_DIST} is not installed, so the janus pin cannot be read"
        ) from exc
    for line in lines:
        req = Requirement(line)
        if req.name == JANUS_DIST and req.marker is None:
            return req.specifier
    raise RuntimeError(f"{MLIP_DIST} declares no unconditional {JANUS_DIST} requirement")


class MdMlipTask(Task):
    id: ClassVar[str] = "md.mlip.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Molecular dynamics of a structure with an MLIP (MACE) at fixed temperature. "
        "Returns the trajectory as TrajectoryData and a summary."
    )
    targets: ClassVar[tuple[str, ...]] = ("local", "scarf")
    code_roles: ClassVar[tuple[str, ...]] = (JANUS_ROLE,)
    input_model: ClassVar[type[MdMlipInput]] = MdMlipInput
    structure_field: ClassVar[str | None] = "structure"
    supercell_field: ClassVar[str | None] = "supercell"
    allowlisted_fields: ClassVar[dict[str, str]] = {"model": "model"}
    output_types: ClassVar[dict[str, str]] = {
        "remote_folder": "RemoteData",
        "remote_stash": "RemoteStashData",
        "retrieved": "FolderData",
        "std_output": "SinglefileData",
        "log_output": "SinglefileData",
        "results_dict": "Dict",
        "summary": "SinglefileData",
        "stats_file": "SinglefileData",
        "traj_file": "SinglefileData",
        "traj_output": "TrajectoryData",
        "final_structure": "StructureData",
    }
    quantities: ClassVar[tuple[str, ...]] = ("natoms", "steps", "stored_bytes", "calcjobs")
    units: ClassVar[dict[str, str]] = {"n_atoms": "atoms", "n_frames": "frames", "wall_time": "s"}
    pins: ClassVar[dict[str, Any]] = {
        "models": MODEL_REGISTRY,
        "target_frames": TARGET_FRAMES,
        "device": "cpu",
        "traj_file": TRAJ_FILE,
        "stats_file": STATS_FILE,
    }
    usage: ClassVar[str] = (
        "Molecular dynamics of a structure with the MACE MLIP (mace-mp-0-medium, the only "
        "registered model) at a fixed temperature, run in the janus container. Returns the "
        "trajectory (traj_output, TrajectoryData) and the final structure (final_structure). "
        "structure is {mp_id}, {cif}, {uuid}, or {step, output} of an earlier StructureData. "
        "Materials Project primitive cells are often too small for MD: set supercell, for "
        "example [2, 2, 2], and check natoms in the predicted quantities. ensemble defaults to "
        "nvt (Langevin thermostat); nve has no thermostat. temperature is in kelvin (default "
        "300), steps defaults to 1000, and timestep is in fs (default 1.0). traj_every and "
        "stats_every default to about 150 frames or rows. The stored frames number steps // "
        "traj_every + 1 and include step 0, the unthermalised input. Flags: completed and "
        "n_frames_ok. To analyse the trajectory, chain a later step whose trajectory input is "
        "{step: <index of this step>, output: traj_output}."
    )
    examples: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "task_id": "md.mlip.v1",
            "version": 1,
            "inputs": {
                "structure": {"mp_id": "mp-13"},
                "supercell": [2, 2, 2],
                "ensemble": "nvt",
                "temperature": 300,
                "steps": 1000,
            },
        },
    )

    @classmethod
    def process_class(cls) -> type:
        from aiida.plugins import CalculationFactory

        return CalculationFactory("mlip.md")

    def preflight(self, target: TargetConfig) -> list[Issue]:
        label = target.codes.get(JANUS_ROLE)
        if label is None:
            return [_janus_unavailable(f"target {target.name!r} has no janus code")]
        try:
            ok, message = _janus_check(label)
        except Exception as exc:
            return [_janus_unavailable(f"janus check raised {type(exc).__name__}: {exc}")]
        return [] if ok else [_janus_unavailable(message)]

    def validate_inputs(self, inputs: MdMlipInput, ctx: StepContext) -> list[Issue]:
        issues: list[Issue] = []
        if ctx.structure is None and not isinstance(inputs.structure, StepRef):
            issues.append(
                Issue(
                    code="structure_unresolved",
                    message="The structure could not be resolved.",
                    field="structure",
                    hint="Give a valid mp_id, cif or uuid source.",
                )
            )
        if inputs.model not in MODEL_REGISTRY:
            issues.append(
                Issue(
                    code="unknown_model",
                    message=f"Unknown model {inputs.model!r}.",
                    field="model",
                    hint=f"Use one of: {', '.join(MODEL_REGISTRY)}.",
                )
            )
        if inputs.temperature <= 0:
            issues.append(
                Issue(
                    code="temperature_not_positive",
                    message=f"Temperature must be above 0 K, got {inputs.temperature}.",
                    field="temperature",
                    hint="Set temperature to a positive value in kelvin.",
                )
            )
        if inputs.steps < 1:
            issues.append(
                Issue(
                    code="steps_not_positive",
                    message=f"steps must be at least 1, got {inputs.steps}.",
                    field="steps",
                    hint="Set steps to a positive integer.",
                )
            )
        if inputs.timestep <= 0:
            issues.append(
                Issue(
                    code="timestep_not_positive",
                    message=f"timestep must be above 0 fs, got {inputs.timestep}.",
                    field="timestep",
                    hint="Set timestep to a positive value in femtoseconds.",
                )
            )
        if any(n < 1 for n in inputs.supercell):
            issues.append(
                Issue(
                    code="supercell_not_positive",
                    message=f"Every supercell count must be at least 1, got {inputs.supercell}.",
                    field="supercell",
                    hint="Use three integers >= 1, for example [2, 2, 2].",
                )
            )
        if inputs.traj_every is not None:
            if inputs.traj_every < 1:
                issues.append(
                    Issue(
                        code="traj_every_not_positive",
                        message=f"traj_every must be at least 1, got {inputs.traj_every}.",
                        field="traj_every",
                        hint="Set traj_every to a positive integer or leave it null.",
                    )
                )
            elif inputs.traj_every > inputs.steps:
                issues.append(
                    Issue(
                        code="traj_every_exceeds_steps",
                        message=(
                            f"traj_every ({inputs.traj_every}) is larger than steps "
                            f"({inputs.steps}), so only the first frame would be stored."
                        ),
                        field="traj_every",
                        hint="Use a value between 1 and steps.",
                    )
                )
        if inputs.stats_every is not None and inputs.stats_every < 1:
            issues.append(
                Issue(
                    code="stats_every_not_positive",
                    message=f"stats_every must be at least 1, got {inputs.stats_every}.",
                    field="stats_every",
                    hint="Set stats_every to a positive integer or leave it null.",
                )
            )
        return issues

    def _natoms(self, inputs: MdMlipInput, ctx: StepContext) -> int | None:
        if ctx.structure is not None:
            return len(ctx.structure.atoms)
        if isinstance(inputs.structure, StepRef):
            upstream = ctx.upstream.get(inputs.structure.step)
            if upstream is not None and upstream.structure is not None:
                derived = self.derive_prediction(upstream.structure, inputs)
                return None if derived is None else derived.natoms
        return None

    def predict(self, inputs: MdMlipInput, ctx: StepContext) -> Prediction:
        n_frames = _n_frames(inputs.steps, _traj_every(inputs))
        traj_shape: dict[str, Any] = {"n_frames": n_frames, "periodic": None}
        natoms = self._natoms(inputs, ctx)
        quantities: dict[str, float] = {"steps": inputs.steps, "calcjobs": 1.0}
        if natoms is not None:
            quantities["natoms"] = natoms
            # float64 xyz, stored twice: traj_file and traj_output.
            quantities["stored_bytes"] = natoms * n_frames * 3 * 8 * 2
        if ctx.structure is not None:
            structure = ctx.structure
            symbols = structure.atoms.get_chemical_symbols()
            periodic = bool(structure.atoms.pbc.any()) and bool(
                np.any(structure.atoms.cell.array != 0)
            )
            traj_shape.update(symbols=symbols, natoms=len(symbols), periodic=periodic)
        structure_out = None if natoms is None else PredictedStructure(natoms=natoms)
        return Prediction(
            quantities=quantities,
            shapes={"traj_output": traj_shape},
            structure=structure_out,
        )

    def observed_shapes(self, node: Any) -> dict[str, Any]:
        if "traj_output" not in node.outputs:
            return {}
        return {"traj_output": _trajectory_shape(node.outputs.traj_output)}

    def build_inputs(self, inputs: MdMlipInput, ctx: BuildContext) -> Any:
        from aiida.orm import Dict, Str
        from aiida_mlip.data.model import ModelData

        if ctx.structure is None:
            raise ValueError("md.mlip.v1 needs the stored structure in ctx.structure")
        entry = MODEL_REGISTRY[inputs.model]
        model = ModelData.from_uri(entry["uri"], architecture=entry["architecture"])

        builder = self.process_class().get_builder()
        builder.struct = ctx.structure
        builder.code = ctx.codes[JANUS_ROLE]
        builder.model = model
        builder.arch = Str(entry["architecture"])
        builder.ensemble = Str(inputs.ensemble)
        builder.device = Str(self.pins["device"])
        builder.md_kwargs = Dict(
            {
                "steps": inputs.steps,
                "temp": inputs.temperature,
                "timestep": inputs.timestep,
                "traj-every": _traj_every(inputs),
                "stats-every": _stats_every(inputs),
                "traj-file": TRAJ_FILE,
                "stats-file": STATS_FILE,
            }
        )
        for key, value in metadata_options(
            ctx.target, JANUS_ROLE, max_wallclock_seconds=MAX_WALLCLOCK_S
        ).items():
            builder.metadata.options[key] = value
        return builder

    def classify(self, node: Any) -> StepOutcome:
        return "finished" if node.is_finished_ok else "failed"

    def summarise(self, node: Any) -> Envelope:
        headline: dict[str, dict[str, Any]] = {}
        cite = f"{self.id} pk={node.pk}"

        def put(key: str, value: Any) -> None:
            headline[key] = {"value": value, "unit": self.units[key], "cite": cite}

        results = node.outputs.results_dict.get_dict() if "results_dict" in node.outputs else {}
        n_atoms = results.get("info", {}).get("struct", {}).get("n_atoms")
        if n_atoms is not None:
            put("n_atoms", n_atoms)
        if "traj_output" in node.outputs:
            put("n_frames", node.outputs.traj_output.numsteps)
        wall_time = _wall_time(results)
        if wall_time is not None:
            put("wall_time", wall_time)

        md_kwargs = node.inputs.md_kwargs.get_dict() if "md_kwargs" in node.inputs else {}
        flags = self.flags(node)
        warnings = []
        if flags["n_frames_ok"] is False:
            expected = _n_frames(md_kwargs["steps"], md_kwargs["traj-every"])
            stored = node.outputs.traj_output.numsteps if "traj_output" in node.outputs else None
            warnings.append(f"stored trajectory has {stored} frames, expected {expected}")

        exit_code = node.exit_status
        exit_message = node.exit_message
        if exit_code is not None:
            for spec_exit in self.process_class().spec().exit_codes.values():
                if spec_exit.status == exit_code and "{" not in spec_exit.message:
                    exit_message = spec_exit.message

        return Envelope(
            task_id=self.id,
            task_version=self.version,
            uuid=node.uuid,
            pk=node.pk,
            status=derive_status(node),
            exit={"code": exit_code, "message": exit_message},
            headline=headline,
            flags=flags,
            outputs={
                link.link_label: link.node.uuid
                for link in node.base.links.get_outgoing().all()
                if link.link_label in self.output_types
            },
            warnings=warnings,
            extra={
                "md_kwargs": md_kwargs,
                "ensemble": node.inputs.ensemble.value if "ensemble" in node.inputs else None,
                "formula": results.get("info", {}).get("struct", {}).get("formula"),
                "model_hash": node.inputs.model.model_hash if "model" in node.inputs else None,
            },
        )

    def flags(self, node: Any) -> dict[str, bool | None]:
        if not node.is_terminated:
            return {"completed": None, "n_frames_ok": None}
        completed = node.is_finished_ok
        return {
            "completed": completed,
            "n_frames_ok": self._n_frames_ok(node) if completed else None,
        }

    @staticmethod
    def _n_frames_ok(node: Any) -> bool | None:
        md_kwargs = node.inputs.md_kwargs.get_dict() if "md_kwargs" in node.inputs else {}
        if "steps" not in md_kwargs or "traj-every" not in md_kwargs:
            return None
        if "traj_output" not in node.outputs:
            return False
        expected = _n_frames(md_kwargs["steps"], md_kwargs["traj-every"])
        return node.outputs.traj_output.numsteps == expected
