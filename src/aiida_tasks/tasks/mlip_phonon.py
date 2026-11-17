"""MLIP phonons by finite displacements (`mlip.phonon.v1`) over aiida-mlip's `mlip.ph` CalcJob.

janus builds the displaced supercells itself, so the kernel derives no supercell for this task.
"""

from __future__ import annotations

import io
import lzma
import math
from typing import Any, ClassVar

import h5py
import yaml
from pydantic import Field

from aiida_tasks.models import Issue
from aiida_tasks.task import BuildContext, Prediction, StepContext
from aiida_tasks.tasks.janus_common import JANUS_OUTPUTS, MlipInputs, MlipTask

N_QPOINTS = 51
#: Frequencies below minus this, in THz, count as imaginary. Acoustic modes at the zone centre
#: sit near zero, so a small negative value is numerical noise, not an instability.
IMAGINARY_TOLERANCE_THZ = 0.1
XZ_MAGIC = b"\xfd7zXZ"
HDF5_MAGIC = b"\x89HDF"


class MlipPhononInputs(MlipInputs):
    supercell: tuple[int, int, int] = Field(
        description=(
            "Repeat counts along a, b, c for the finite-displacement supercells. Required. "
            "The displaced supercell's atom count is in natoms, and the approval card shows it."
        )
    )
    displacement: float = Field(
        0.01,
        gt=0,
        description="Atomic displacement in Å for the finite differences.",
    )


def _band_frequencies(node: Any) -> list[float] | None:
    """Every band frequency in THz on the stored band path, or None when there is no band file.

    janus-core writes the bands as HDF5 by default, plain yaml with --no-hdf5, and compressed yaml
    in older releases; the format is read from the file's first bytes.
    """
    if "band_structure" not in node.outputs:
        return None
    raw = node.outputs.band_structure.get_content(mode="rb")
    if raw.startswith(HDF5_MAGIC):
        with h5py.File(io.BytesIO(raw)) as bands:
            return bands["frequency"][...].ravel().tolist()
    if raw.startswith(XZ_MAGIC):
        raw = lzma.decompress(raw)
    data = yaml.safe_load(raw)
    return [band["frequency"] for point in data["phonon"] for band in point["band"]]


def _min_frequency(node: Any) -> float | None:
    frequencies = _band_frequencies(node)
    return None if frequencies is None else min(frequencies)


def _imaginary_modes(node: Any) -> int | None:
    frequencies = _band_frequencies(node)
    if frequencies is None:
        return None
    return sum(1 for f in frequencies if f < -IMAGINARY_TOLERANCE_THZ)


def _supercell(node: Any) -> list[int] | None:
    if "results_dict" not in node.outputs:
        return None
    matrix = node.outputs.results_dict.get_dict().get("supercell_matrix")
    return None if matrix is None else [int(matrix[i][i]) for i in range(3)]


class MlipPhononTask(MlipTask):
    id: ClassVar[str] = "mlip.phonon.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Phonons of a structure with an MLIP (MACE) by finite displacements. Returns the phonon "
        "band structure, its minimum frequency and the number of imaginary modes."
    )
    targets: ClassVar[tuple[str, ...]] = ("local",)
    input_model: ClassVar[type[MlipPhononInputs]] = MlipPhononInputs
    output_types: ClassVar[dict[str, str]] = {
        **JANUS_OUTPUTS,
        "phonon_output": "SinglefileData",
        "force_constants": "SinglefileData",
        "dos": "SinglefileData",
        "pdos": "SinglefileData",
        "band_structure": "SinglefileData",
    }
    quantities: ClassVar[tuple[str, ...]] = ("natoms", "calcjobs")
    units: ClassVar[dict[str, str]] = {
        "supercell": "repeats",
        "imaginary_modes": "modes",
        "min_frequency": "THz",
    }
    headlines: ClassVar[dict[str, Any]] = {
        "supercell": _supercell,
        "min_frequency": _min_frequency,
        "imaginary_modes": _imaginary_modes,
    }
    pins: ClassVar[dict[str, Any]] = {
        **MlipTask.pins,
        "n_qpoints": N_QPOINTS,
        "imaginary_tolerance_thz": IMAGINARY_TOLERANCE_THZ,
        "symmetrize": False,
        "dos": False,
        "pdos": False,
        "bands": True,
        "no_hdf5": False,
    }
    run_flags: ClassVar[tuple[str, ...]] = ("stable",)
    usage: ClassVar[str] = (
        "Phonons of a structure with the MACE MLIP (mace-mp-0-medium, the only registered model) "
        "by finite displacements, run in the janus container on the local target. janus builds "
        "the displaced supercells itself, so the structure is the primitive cell, typically "
        "{step: <index>, output: final_structure} of an mlip.relax.v1 step. supercell is "
        "required, for example [2, 2, 2]; displacement is in Å (default 0.01). The band "
        "structure is always computed on the automatic path (band_structure). Headlines: "
        "supercell (the repeats janus used), min_frequency (the lowest band frequency in THz on "
        "that path) and imaginary_modes (the number of band frequencies below -0.1 THz, counted "
        "over every q-point and band). The flag stable is true when no imaginary modes are "
        "found, and null when the band file is missing. Force constants are stored as an HDF5 "
        "file (force_constants), not in results_dict."
    )
    examples: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "task_id": "mlip.phonon.v1",
            "version": 1,
            "inputs": {
                "structure": {"mp_id": "mp-149"},
                "supercell": [2, 2, 2],
                "displacement": 0.01,
            },
        },
    )

    @classmethod
    def process_class(cls) -> type:
        from aiida.plugins import CalculationFactory

        return CalculationFactory("mlip.ph")

    def validate_inputs(self, inputs: MlipPhononInputs, ctx: StepContext) -> list[Issue]:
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
        return issues

    def predict(self, inputs: MlipPhononInputs, ctx: StepContext) -> Prediction:
        quantities: dict[str, float] = {"calcjobs": 1.0}
        structure = self.structure_prediction(inputs, ctx)
        if structure is not None:
            quantities["natoms"] = float(structure.natoms * math.prod(inputs.supercell))
        return Prediction(quantities=quantities)

    def make_builder(self, inputs: MlipPhononInputs, ctx: BuildContext) -> Any:
        from aiida.orm import Bool, Float, Int, Str

        builder = self.janus_builder(inputs, ctx)
        builder.supercell = Str(" ".join(str(n) for n in inputs.supercell))
        builder.displacement = Float(inputs.displacement)
        builder.n_qpoints = Int(self.pins["n_qpoints"])
        for name in ("dos", "pdos", "bands", "symmetrize", "no_hdf5"):
            builder[name] = Bool(self.pins[name])
        return builder

    def run_flag_values(self, node: Any) -> dict[str, bool | None]:
        modes = _imaginary_modes(node)
        return {"stable": None if modes is None else modes == 0}

    def envelope_warnings(self, node: Any) -> list[str]:
        if node.is_finished_ok and "band_structure" not in node.outputs:
            return ["the run finished without a band structure file"]
        return []

    def envelope_extra(self, node: Any) -> dict[str, Any]:
        supercell = node.inputs.supercell.value.split() if "supercell" in node.inputs else None
        return {
            **super().envelope_extra(node),
            "supercell": None if supercell is None else [int(n) for n in supercell],
            "displacement": node.inputs.displacement.value
            if "displacement" in node.inputs
            else None,
        }
