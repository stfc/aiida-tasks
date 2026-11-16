"""DFT band structure (`dft.bands.v1`) over aiida-quantumespresso's `PwBandsWorkChain`.

The plugin owns the physics: the `balanced` protocol, the SCF and bands inputs and the SeeKpath
path. This module selects the family, pins the inherited values and the two bands settings into
the input, and maps the stored output onto the shared envelope.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from aiida.plugins import WorkflowFactory
from pydantic import Field

from aiida_tasks.models import Issue, Model, StructureInput
from aiida_tasks.task import BuildContext, Prediction, StepContext
from aiida_tasks.tasks import qe_common
from aiida_tasks.tasks.qe_common import PSEUDO_FAMILY, PW_BASE_PINS, PW_ROLE, PwInputs, PwTask

PROCESS = "quantumespresso.pw.bands"
PROTOCOL = "balanced"
BANDS_KPOINTS_DISTANCE = 0.025
NBANDS_FACTOR = 3.0
BANDS_PINS = (
    *PW_BASE_PINS,
    "CONTROL.calculation",
    "ELECTRONS.diagonalization",
    "ELECTRONS.diago_full_acc",
    "ELECTRONS.startingpot",
)


class DftBandsInputs(PwInputs):
    structure: StructureInput = Field(
        description=(
            "Structure to compute bands for: {mp_id}, {cif: text}, {uuid} of a StructureData, or "
            "{step, output} of an earlier step that outputs a StructureData, for example "
            "dft.relax.v1's output_structure. SeeKpath standardises it to its primitive cell "
            "first (output primitive_structure), so the cell of the bands can differ from the "
            "input's."
        )
    )


def _output(node: Any, port: str) -> Any:
    return node.outputs[port] if port in node.outputs else None


def _fermi_energy(node: Any) -> float | None:
    parameters = _output(node, "scf_parameters")
    return None if parameters is None else parameters.get_dict().get("fermi_energy")


def _band_gap(node: Any) -> float | None:
    """The fundamental gap of the bands on the k-path, from the electron count (not the Fermi
    energy, which smearing can place inside a band edge): the lowest conduction band minus the
    highest valence band over all k-points. 0 when they overlap, and for an odd electron count
    (a half-filled band). None when the bands do not reach the conduction band."""
    bands, parameters = _output(node, "band_structure"), _output(node, "scf_parameters")
    if bands is None or parameters is None:
        return None
    electrons = parameters.get_dict().get("number_of_electrons")
    if electrons is None:
        return None
    if round(electrons) % 2:
        return 0.0
    array = np.asarray(bands.get_bands())
    array = array.reshape(-1, array.shape[-1])
    occupied = round(electrons) // 2
    if occupied == 0 or array.shape[-1] <= occupied:
        return None
    return max(0.0, float(array[:, occupied].min() - array[:, occupied - 1].max()))


class DftBandsTask(PwTask):
    id: ClassVar[str] = "dft.bands.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Band structure of a structure along its SeeKpath high-symmetry path with Quantum "
        "ESPRESSO (pw.x): an SCF run, then a bands run. Balanced protocol, SSSP 1.3 PBEsol "
        "efficiency pseudopotentials."
    )
    targets: ClassVar[tuple[str, ...]] = ("local",)
    input_model: ClassVar[type[Model]] = DftBandsInputs
    output_types: ClassVar[dict[str, str]] = {
        "primitive_structure": "StructureData",
        "seekpath_parameters": "Dict",
        "scf_parameters": "Dict",
        "band_parameters": "Dict",
        "band_structure": "BandsData",
    }
    quantities: ClassVar[tuple[str, ...]] = ("natoms", "calcjobs")
    units: ClassVar[dict[str, str]] = {"fermi_energy": "eV", "band_gap": "eV"}
    pins: ClassVar[dict[str, Any]] = {
        "protocol": PROTOCOL,
        "pseudo_family": PSEUDO_FAMILY,
        "bands_kpoints_distance": BANDS_KPOINTS_DISTANCE,
        "nbands_factor": NBANDS_FACTOR,
    }
    pinned: ClassVar[dict[str, tuple[str, ...]]] = {
        "scf.pw.parameters": PW_BASE_PINS,
        "bands.pw.parameters": BANDS_PINS,
    }
    options_paths: ClassVar[dict[str, tuple[str, ...]]] = {PW_ROLE: ("scf.pw", "bands.pw")}
    headlines: ClassVar[dict[str, Any]] = {
        "fermi_energy": _fermi_energy,
        "band_gap": _band_gap,
    }
    usage: ClassVar[str] = (
        "Band structure of a structure with Quantum ESPRESSO pw.x: an SCF run, then a bands run "
        "along the SeeKpath high-symmetry path (k-point distance 0.025 1/Å, three times the "
        "occupied bands), with the balanced protocol and the SSSP 1.3 PBEsol efficiency "
        "pseudopotentials. Runs on the local target only. SeeKpath standardises the structure "
        "to its primitive cell, so the bands belong to output primitive_structure, not the "
        "input cell. structure is {mp_id}, {cif}, {uuid}, or {step, output} of an earlier step "
        "that outputs a StructureData, for example dft.relax.v1's output_structure (relax "
        "first for a band structure at the relaxed geometry). mpi_procs sets the MPI ranks "
        "(default: the target's resources for pw). omp_threads sets OpenMP threads per rank "
        "(default: not set). The SSSP pseudopotential family must be installed in the profile, "
        "or the task is unavailable. natoms is the input's, an upper bound for the primitive "
        "cell. Headline: fermi_energy (eV) of the SCF run, and band_gap (eV), the fundamental "
        "gap on the sampled path (an upper bound of the true gap; 0 for a metal). Outputs: "
        "band_structure (BandsData), primitive_structure, scf_parameters, band_parameters and "
        "seekpath_parameters. Flag: completed."
    )
    examples: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "task_id": "dft.bands.v1",
            "version": 1,
            "inputs": {"structure": {"mp_id": "mp-149"}, "mpi_procs": 2},
        },
        {
            "task_id": "dft.bands.v1",
            "version": 1,
            "inputs": {"structure": {"step": 0, "output": "output_structure"}},
        },
    )

    @classmethod
    def process_class(cls) -> type:
        return WorkflowFactory(PROCESS)

    def validate_inputs(self, inputs: DftBandsInputs, ctx: StepContext) -> list[Issue]:
        issues = super().validate_inputs(inputs, ctx)
        if ctx.structure is not None and not ctx.structure.atoms.pbc.all():
            issues.append(
                Issue(
                    code="structure_not_periodic",
                    message="SeeKpath needs a structure that is periodic in all three directions.",
                    field="structure",
                    hint="Give a bulk crystal; use the SCF or relax task for molecules and slabs.",
                )
            )
        return issues

    def predict(self, inputs: DftBandsInputs, ctx: StepContext) -> Prediction:
        quantities = {"calcjobs": 2.0}
        structure = self.structure_prediction(inputs, ctx)
        if structure is not None:
            quantities["natoms"] = float(structure.natoms)
        return Prediction(quantities=quantities)

    def make_builder(self, inputs: DftBandsInputs, ctx: BuildContext) -> Any:
        pseudos, ecutwfc, ecutrho = qe_common.pseudo_inputs(self.require_structure(ctx))
        namespace = qe_common.pw_overrides(pseudos, ecutwfc, ecutrho)
        overrides = {
            "bands_kpoints_distance": BANDS_KPOINTS_DISTANCE,
            "nbands_factor": NBANDS_FACTOR,
            "scf": namespace,
            "bands": namespace,
        }
        return self.pw_builder(inputs, ctx, PROTOCOL, overrides)

    def envelope_extra(self, node: Any) -> dict[str, Any]:
        return {
            "pseudo_family": PSEUDO_FAMILY,
            "protocol": PROTOCOL,
            "bands_kpoints_distance": BANDS_KPOINTS_DISTANCE,
        }
