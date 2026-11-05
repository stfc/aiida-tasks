"""MLIP molecular dynamics (`md.mlip.v1`) over aiida-mlip's `mlip.md` calcjob.

The MACE run happens in the janus container behind `ctx.codes["janus"]`. This module builds
inputs and reads stored outputs; it never imports MLIP runtimes.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import Field

from aiida_tasks.models import Envelope, Issue, Model, StructureSource
from aiida_tasks.status import derive_status
from aiida_tasks.structure import ResolvedStructure
from aiida_tasks.tasks.base import BuildContext, Prediction, Task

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


class MdMlipInput(Model):
    structure: StructureSource = Field(
        description="Starting structure: {mp_id}, {cif: text} or {uuid} of a StructureData."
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


class MdMlipTask(Task):
    id: ClassVar[str] = "md.mlip.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Molecular dynamics of a structure with an MLIP (MACE) at fixed temperature. "
        "Returns the trajectory as TrajectoryData and a summary."
    )
    code_roles: ClassVar[tuple[str, ...]] = ("janus",)
    input_model: ClassVar[type[MdMlipInput]] = MdMlipInput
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
    units: ClassVar[dict[str, str]] = {"n_atoms": "atoms", "n_frames": "frames", "wall_time": "s"}

    @classmethod
    def process_class(cls) -> type:
        from aiida.plugins import CalculationFactory

        return CalculationFactory("mlip.md")

    def validate_inputs(
        self,
        inputs: MdMlipInput,
        upstream: dict[int, Prediction],
        structure: ResolvedStructure | None = None,
    ) -> list[Issue]:
        issues: list[Issue] = []
        if structure is None:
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

    def predict(
        self,
        inputs: MdMlipInput,
        upstream: dict[int, Prediction],
        structure: ResolvedStructure | None = None,
    ) -> Prediction:
        n_frames = _n_frames(inputs.steps, _traj_every(inputs))
        traj_shape: dict[str, Any] = {"n_frames": n_frames, "periodic": None}
        natoms = None
        stored_bytes = None
        if structure is not None:
            symbols = structure.atoms.get_chemical_symbols()
            natoms = len(symbols)
            periodic = bool(structure.atoms.pbc.any()) and bool(
                np.any(structure.atoms.cell.array != 0)
            )
            traj_shape.update(symbols=symbols, natoms=natoms, periodic=periodic)
            # float64 xyz, stored twice: traj_file and traj_output.
            stored_bytes = natoms * n_frames * 3 * 8 * 2
        return Prediction(
            shapes={"traj_output": traj_shape},
            natoms=natoms,
            steps=inputs.steps,
            stored_bytes=stored_bytes,
        )

    def build_inputs(self, inputs: MdMlipInput, ctx: BuildContext) -> Any:
        from aiida.orm import Dict, Str
        from aiida_mlip.data.model import ModelData

        if ctx.structure is None:
            raise ValueError("md.mlip.v1 needs the stored structure in ctx.structure")
        entry = MODEL_REGISTRY[inputs.model]
        model = ModelData.from_uri(entry["uri"], architecture=entry["architecture"])

        builder = self.process_class().get_builder()
        builder.struct = ctx.structure
        builder.code = ctx.codes["janus"]
        builder.model = model
        builder.arch = Str(entry["architecture"])
        builder.ensemble = Str(inputs.ensemble)
        builder.device = Str("cpu")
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
        builder.metadata.options.resources = {
            "num_machines": 1,
            "num_mpiprocs_per_machine": 1,
        }
        builder.metadata.options.max_wallclock_seconds = MAX_WALLCLOCK_S
        return builder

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
