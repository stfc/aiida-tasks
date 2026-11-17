"""MLIP single-point energy (`mlip.singlepoint.v1`) over aiida-mlip's `mlip.sp` CalcJob."""

from __future__ import annotations

from typing import Any, ClassVar

from aiida_tasks.task import BuildContext, Prediction, StepContext
from aiida_tasks.tasks.janus_common import (
    JANUS_OUTPUTS,
    MlipInputs,
    MlipTask,
    max_atomic_force,
    pressure,
    total_energy,
)


class MlipSinglepointInputs(MlipInputs):
    pass


class MlipSinglepointTask(MlipTask):
    id: ClassVar[str] = "mlip.singlepoint.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Single-point energy, forces and stress of a structure with an MLIP (MACE)."
    )
    targets: ClassVar[tuple[str, ...]] = ("local",)
    input_model: ClassVar[type[MlipSinglepointInputs]] = MlipSinglepointInputs
    output_types: ClassVar[dict[str, str]] = {**JANUS_OUTPUTS, "xyz_output": "SinglefileData"}
    quantities: ClassVar[tuple[str, ...]] = ("natoms", "calcjobs")
    units: ClassVar[dict[str, str]] = {
        "total_energy": "eV",
        "max_force": "eV/Å",
        "pressure": "GPa",
    }
    headlines: ClassVar[dict[str, Any]] = {
        "total_energy": total_energy,
        "max_force": max_atomic_force,
        "pressure": pressure,
    }
    usage: ClassVar[str] = (
        "Single-point energy, forces and stress of a structure with the MACE MLIP "
        "(mace-mp-0-medium, the only registered model), run in the janus container on the local "
        "target. The MLIP counterpart of dft.scf.v1. structure is {mp_id}, {cif}, {uuid}, or "
        "{step, output} of an earlier step that outputs a StructureData, for example "
        "mlip.relax.v1's final_structure. Headlines: total_energy (eV), max_force (the largest "
        "atomic force, eV/Å) and pressure (GPa, from the stress; absent for a non-periodic "
        "structure). Outputs: results_dict (every janus result) and xyz_output. Flag: completed."
    )
    examples: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "task_id": "mlip.singlepoint.v1",
            "version": 1,
            "inputs": {"structure": {"mp_id": "mp-149"}},
        },
    )

    @classmethod
    def process_class(cls) -> type:
        from aiida.plugins import CalculationFactory

        return CalculationFactory("mlip.sp")

    def predict(self, inputs: MlipSinglepointInputs, ctx: StepContext) -> Prediction:
        quantities: dict[str, float] = {"calcjobs": 1.0}
        structure = self.structure_prediction(inputs, ctx)
        if structure is not None:
            quantities["natoms"] = float(structure.natoms)
        return Prediction(quantities=quantities)

    def make_builder(self, inputs: MlipSinglepointInputs, ctx: BuildContext) -> Any:
        return self.janus_builder(inputs, ctx)
