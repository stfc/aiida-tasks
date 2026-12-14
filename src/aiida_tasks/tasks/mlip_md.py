"""MLIP molecular dynamics (`mlip.md.v1`) over aiida-mlip's `mlip.md` CalcJob."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import Field

from aiida_tasks.models import Issue
from aiida_tasks.task import BuildContext, PredictedStructure, Prediction, StepContext
from aiida_tasks.tasks.janus_common import JANUS_OUTPUTS, MlipInputs, MlipTask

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

TRAJ_FILE = "aiida-traj.xyz"
STATS_FILE = "aiida-stats.dat"
TARGET_FRAMES = 150
SUMMARY_TIME_FORMAT = "%d/%m/%Y, %H:%M:%S"


class MlipMdInputs(MlipInputs):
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
    temperature: float = Field(300.0, gt=0, description="Target temperature in kelvin (K).")
    steps: int = Field(1000, ge=1, description="Number of MD steps (at least 1).")
    timestep: float = Field(1.0, gt=0, description="Integrator timestep in femtoseconds (fs).")
    traj_every: int | None = Field(
        None,
        ge=1,
        description=(
            "Save a trajectory frame every N steps. Frames stored = steps // traj_every + 1, "
            "including step 0 (the unthermalised input). Null picks a value giving about "
            "150 frames."
        ),
    )
    stats_every: int | None = Field(
        None,
        ge=1,
        description="Write thermodynamic statistics every N steps. Null picks about 150 rows.",
    )


def _default_every(steps: int) -> int:
    return max(1, math.ceil(steps / TARGET_FRAMES))


def _traj_every(inputs: MlipMdInputs) -> int:
    return inputs.traj_every if inputs.traj_every is not None else _default_every(inputs.steps)


def _stats_every(inputs: MlipMdInputs) -> int:
    return inputs.stats_every if inputs.stats_every is not None else _default_every(inputs.steps)


def _n_frames(steps: int, traj_every: int) -> int:
    return steps // traj_every + 1


def _md_kwargs(node: Any) -> dict[str, Any]:
    return node.inputs.md_kwargs.get_dict() if "md_kwargs" in node.inputs else {}


def _results(node: Any) -> dict[str, Any]:
    return node.outputs.results_dict.get_dict() if "results_dict" in node.outputs else {}


def _wall_time(node: Any) -> float | None:
    results = _results(node)
    try:
        start = datetime.strptime(results["start_time"], SUMMARY_TIME_FORMAT)
        end = datetime.strptime(results["end_time"], SUMMARY_TIME_FORMAT)
    except (KeyError, TypeError, ValueError):
        return None
    return (end - start).total_seconds()


def _n_atoms(node: Any) -> int | None:
    return _results(node).get("info", {}).get("struct", {}).get("n_atoms")


def _stored_frames(node: Any) -> int | None:
    return node.outputs.traj_output.numsteps if "traj_output" in node.outputs else None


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


class MlipMdTask(MlipTask):
    id: ClassVar[str] = "mlip.md.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Molecular dynamics of a structure with an MLIP (MACE) at fixed temperature. "
        "Returns the trajectory as TrajectoryData and a summary."
    )
    targets: ClassVar[tuple[str, ...]] = ("local", "scarf")
    input_model: ClassVar[type[MlipMdInputs]] = MlipMdInputs
    supercell_field: ClassVar[str | None] = "supercell"
    output_types: ClassVar[dict[str, str]] = {
        **JANUS_OUTPUTS,
        "summary": "SinglefileData",
        "stats_file": "SinglefileData",
        "traj_file": "SinglefileData",
        "traj_output": "TrajectoryData",
        "final_structure": "StructureData",
    }
    quantities: ClassVar[tuple[str, ...]] = ("natoms", "steps", "stored_bytes", "calcjobs")
    units: ClassVar[dict[str, str]] = {"n_atoms": "atoms", "n_frames": "frames", "wall_time": "s"}
    headlines: ClassVar[dict[str, Any]] = {
        "n_atoms": _n_atoms,
        "n_frames": _stored_frames,
        "wall_time": _wall_time,
    }
    pins: ClassVar[dict[str, Any]] = {
        **MlipTask.pins,
        "target_frames": TARGET_FRAMES,
        "traj_file": TRAJ_FILE,
        "stats_file": STATS_FILE,
    }
    run_flags: ClassVar[tuple[str, ...]] = ("n_frames_ok",)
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
            "task_id": "mlip.md.v1",
            "version": 1,
            "inputs": {
                "structure": {"mp_id": "mp-13"},
                "supercell": [2, 2, 2],
                "ensemble": "nvt",
                "temperature": 300,
                "steps": 1000,
            },
        },
        {
            "task_id": "mlip.md.v1",
            "version": 1,
            "inputs": {
                "structure": {"mp_id": "mp-13"},
                "supercell": [2, 2, 2],
                "ensemble": "nvt",
                "temperature": 300,
                "steps": 300,
                "traj_every": 30,
            },
        },
    )

    @classmethod
    def process_class(cls) -> type:
        from aiida.plugins import CalculationFactory

        return CalculationFactory("mlip.md")

    def validate_inputs(self, inputs: MlipMdInputs, ctx: StepContext) -> list[Issue]:
        issues = super().validate_inputs(inputs, ctx)
        if any(n < 1 for n in inputs.supercell):
            issues.append(
                Issue(
                    code="supercell_not_positive",
                    message=f"Every supercell count must be at least 1, got {inputs.supercell}.",
                    field="supercell",
                    hint="Use three integers >= 1, for example [2, 2, 2].",
                )
            )
        if inputs.traj_every is not None and inputs.traj_every > inputs.steps:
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
        return issues

    def predict(self, inputs: MlipMdInputs, ctx: StepContext) -> Prediction:
        n_frames = _n_frames(inputs.steps, _traj_every(inputs))
        traj_shape: dict[str, Any] = {"n_frames": n_frames, "periodic": None}
        structure = self.structure_prediction(inputs, ctx)
        quantities: dict[str, float] = {"steps": inputs.steps, "calcjobs": 1.0}
        if structure is not None:
            quantities["natoms"] = structure.natoms
            # float64 xyz, stored twice: traj_file and traj_output.
            quantities["stored_bytes"] = structure.natoms * n_frames * 3 * 8 * 2
        if ctx.structure is not None:
            atoms = ctx.structure.atoms
            symbols = atoms.get_chemical_symbols()
            periodic = bool(atoms.pbc.any()) and bool(np.any(atoms.cell.array != 0))
            traj_shape.update(symbols=symbols, natoms=len(symbols), periodic=periodic)
        structure_out = None if structure is None else PredictedStructure(natoms=structure.natoms)
        return Prediction(
            quantities=quantities,
            shapes={"traj_output": traj_shape},
            structure=structure_out,
        )

    def observed_shapes(self, node: Any) -> dict[str, Any]:
        if "traj_output" not in node.outputs:
            return {}
        return {"traj_output": _trajectory_shape(node.outputs.traj_output)}

    def make_builder(self, inputs: MlipMdInputs, ctx: BuildContext) -> Any:
        from aiida.orm import Dict, Str

        builder = self.janus_builder(inputs, ctx)
        builder.ensemble = Str(inputs.ensemble)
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
        ctx.record(
            protocol=None,
            overrides={
                "ensemble": inputs.ensemble,
                "timestep": inputs.timestep,
                "traj_every": _traj_every(inputs),
            },
        )
        return builder

    def run_flag_values(self, node: Any) -> dict[str, bool | None]:
        md_kwargs = _md_kwargs(node)
        if "steps" not in md_kwargs or "traj-every" not in md_kwargs:
            return {"n_frames_ok": None}
        expected = _n_frames(md_kwargs["steps"], md_kwargs["traj-every"])
        return {"n_frames_ok": _stored_frames(node) == expected}

    def envelope_warnings(self, node: Any) -> list[str]:
        if self.flags(node).get("n_frames_ok") is not False:
            return []
        md_kwargs = _md_kwargs(node)
        expected = _n_frames(md_kwargs["steps"], md_kwargs["traj-every"])
        return [f"stored trajectory has {_stored_frames(node)} frames, expected {expected}"]

    def envelope_extra(self, node: Any) -> dict[str, Any]:
        return {
            **super().envelope_extra(node),
            "md_kwargs": _md_kwargs(node),
            "ensemble": node.inputs.ensemble.value if "ensemble" in node.inputs else None,
            "formula": _results(node).get("info", {}).get("struct", {}).get("formula"),
        }
