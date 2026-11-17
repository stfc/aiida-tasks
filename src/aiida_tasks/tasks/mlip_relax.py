"""MLIP geometry relaxation (`mlip.relax.v1`) over aiida-mlip's `mlip.opt` CalcJob."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, ClassVar, Literal

from pydantic import Field

from aiida_tasks.task import BuildContext, Prediction, StepContext
from aiida_tasks.tasks.janus_common import (
    JANUS_OUTPUTS,
    MlipInputs,
    MlipTask,
    max_atomic_force,
    pressure,
    total_energy,
)

MAX_FORCE_PATTERN = re.compile(r"Max force: (\S+)")


class MlipRelaxInputs(MlipInputs):
    relax_type: Literal["positions", "positions_cell"] = Field(
        default="positions_cell",
        description=(
            "What relaxes: positions_cell (the default) relaxes the atoms and the cell, "
            "positions keeps the cell fixed."
        ),
    )
    fmax: float = Field(
        0.01,
        gt=0,
        description=(
            "Convergence threshold on the largest force in eV/Å. With positions_cell it also "
            "covers the cell degrees of freedom."
        ),
    )
    steps: int = Field(500, ge=1, description="Maximum number of optimiser steps.")


def _log_max_force(node: Any) -> float | None:
    """The `Max force` janus logs after the optimiser stops: the quantity it compared with fmax,
    including the cell degrees of freedom when the cell relaxes. In eV/Å."""
    if "log_output" not in node.outputs:
        return None
    matches = MAX_FORCE_PATTERN.findall(node.outputs.log_output.get_content())
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def _volume(node: Any) -> float | None:
    if "final_structure" not in node.outputs:
        return None
    return float(node.outputs.final_structure.get_cell_volume())


class MlipRelaxTask(MlipTask):
    id: ClassVar[str] = "mlip.relax.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Geometry relaxation of a structure with an MLIP (MACE), of the atoms and optionally "
        "the cell. Returns the relaxed structure and the optimisation trajectory."
    )
    targets: ClassVar[tuple[str, ...]] = ("local",)
    input_model: ClassVar[type[MlipRelaxInputs]] = MlipRelaxInputs
    output_types: ClassVar[dict[str, str]] = {
        **JANUS_OUTPUTS,
        "xyz_output": "SinglefileData",
        "traj_file": "SinglefileData",
        "traj_output": "TrajectoryData",
        "final_structure": "StructureData",
    }
    quantities: ClassVar[tuple[str, ...]] = ("natoms", "calcjobs")
    units: ClassVar[dict[str, str]] = {
        "total_energy": "eV",
        "volume": "Å^3",
        "max_force": "eV/Å",
        "pressure": "GPa",
    }
    headlines: ClassVar[dict[str, Any]] = {
        "total_energy": total_energy,
        "volume": _volume,
        "max_force": max_atomic_force,
        "pressure": pressure,
    }
    run_flags: ClassVar[tuple[str, ...]] = ("converged",)
    usage: ClassVar[str] = (
        "Geometry relaxation of a structure with the MACE MLIP (mace-mp-0-medium, the only "
        "registered model), run in the janus container on the local target. The MLIP "
        "counterpart of dft.relax.v1, with the same relax_type and headlines. structure is "
        "{mp_id}, {cif}, {uuid}, or {step, output} of an earlier StructureData. relax_type is "
        "positions_cell (default: atoms and cell) or positions (fixed cell). fmax is the "
        "convergence threshold on the largest force in eV/Å (default 0.01, tighter than janus's "
        "own 0.1, which is too loose for phonons); steps is the optimiser step limit (default "
        "500). Headlines: total_energy (eV), volume (Å^3), max_force (the largest atomic force, "
        "eV/Å) and pressure (GPa). Flags: completed, and converged, true when the final force "
        "janus logs is within fmax (janus only warns when it stops short). Outputs: "
        "final_structure (StructureData) and traj_output (TrajectoryData). A chained step takes "
        "{step: <index of this step>, output: final_structure}."
    )
    examples: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "task_id": "mlip.relax.v1",
            "version": 1,
            "inputs": {"structure": {"mp_id": "mp-149"}, "fmax": 0.01, "steps": 500},
        },
        {
            "task_id": "mlip.relax.v1",
            "version": 1,
            "inputs": {"structure": {"mp_id": "mp-149"}, "relax_type": "positions"},
        },
    )

    @classmethod
    def process_class(cls) -> type:
        from aiida.plugins import CalculationFactory

        return CalculationFactory("mlip.opt")

    def predict(self, inputs: MlipRelaxInputs, ctx: StepContext) -> Prediction:
        quantities: dict[str, float] = {"calcjobs": 1.0}
        structure = self.structure_prediction(inputs, ctx)
        if structure is None:
            return Prediction(quantities=quantities)
        quantities["natoms"] = float(structure.natoms)
        if inputs.relax_type == "positions_cell":
            structure = replace(structure, cell=None)
        return Prediction(quantities=quantities, structure=structure)

    def make_builder(self, inputs: MlipRelaxInputs, ctx: BuildContext) -> Any:
        from aiida.orm import Bool, Float, Int

        builder = self.janus_builder(inputs, ctx)
        builder.opt_cell_fully = Bool(inputs.relax_type == "positions_cell")
        builder.fmax = Float(inputs.fmax)
        builder.steps = Int(inputs.steps)
        return builder

    def run_flag_values(self, node: Any) -> dict[str, bool | None]:
        max_force = _log_max_force(node)
        if max_force is None or "fmax" not in node.inputs:
            return {"converged": None}
        return {"converged": max_force <= node.inputs.fmax.value}

    def envelope_warnings(self, node: Any) -> list[str]:
        if self.flags(node).get("converged") is not False:
            return []
        return [
            f"relaxation stopped with max force {_log_max_force(node)} eV/Å, above fmax "
            f"{node.inputs.fmax.value} eV/Å"
        ]

    def envelope_extra(self, node: Any) -> dict[str, Any]:
        def value(port: str) -> Any:
            return node.inputs[port].value if port in node.inputs else None

        return {
            **super().envelope_extra(node),
            "relax_type": "positions_cell" if value("opt_cell_fully") else "positions",
            "fmax": value("fmax"),
            "steps": value("steps"),
            "log_max_force": _log_max_force(node),
        }
