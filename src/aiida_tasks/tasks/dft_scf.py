"""DFT self-consistent field run (`dft.scf.v1`) over aiida-quantumespresso's `PwBaseWorkChain`.

The plugin owns the physics: the `balanced` protocol, its convergence thresholds and the cutoffs of
the pseudopotential family. This module selects the family, pins the inherited values into the
input, and maps the stored output onto the shared envelope. It overrides nothing else.
"""

from __future__ import annotations

from typing import Any, ClassVar

from aiida.plugins import WorkflowFactory

from aiida_tasks.models import Model
from aiida_tasks.task import BuildContext, Prediction, StepContext
from aiida_tasks.tasks import qe_common
from aiida_tasks.tasks.qe_common import PSEUDO_FAMILY, PW_BASE_PINS, PW_ROLE, PwInputs, PwTask

PROCESS = "quantumespresso.pw.base"
PROTOCOL = "balanced"


class DftScfInputs(PwInputs):
    pass


def _input_parameters(node: Any) -> dict[str, Any]:
    links = node.base.links.get_incoming(link_label_filter="pw__parameters").all()
    return links[0].node.get_dict() if links else {}


class DftScfTask(PwTask):
    id: ClassVar[str] = "dft.scf.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Self-consistent field DFT energy of a structure with Quantum ESPRESSO (pw.x), with the "
        "balanced protocol and the SSSP 1.3 PBEsol efficiency pseudopotentials."
    )
    # Only the local target has a verified pw code (the QE container preset). Adding a target here
    # changes the fingerprint, so approvals made before the change are refused, as intended.
    targets: ClassVar[tuple[str, ...]] = ("local",)
    input_model: ClassVar[type[Model]] = DftScfInputs
    output_types: ClassVar[dict[str, str]] = {
        "remote_folder": "RemoteData",
        "remote_stash": "RemoteStashData",
        "retrieved": "FolderData",
        "output_parameters": "Dict",
        "output_structure": "StructureData",
        "output_trajectory": "TrajectoryData",
        "output_band": "BandsData",
        "output_kpoints": "KpointsData",
        "output_atomic_occupations": "Dict",
    }
    quantities: ClassVar[tuple[str, ...]] = ("natoms", "calcjobs")
    units: ClassVar[dict[str, str]] = {"total_energy": "eV", "fermi_energy": "eV"}
    pins: ClassVar[dict[str, Any]] = {"protocol": PROTOCOL, "pseudo_family": PSEUDO_FAMILY}
    #: Inherited values the input must carry explicitly, not left to pw.x defaults (ticket 04).
    pinned: ClassVar[dict[str, tuple[str, ...]]] = {"pw.parameters": PW_BASE_PINS}
    options_paths: ClassVar[dict[str, tuple[str, ...]]] = {PW_ROLE: ("pw",)}
    headlines: ClassVar[dict[str, str]] = {
        "total_energy": "output_parameters.energy",
        "fermi_energy": "output_parameters.fermi_energy",
    }
    usage: ClassVar[str] = (
        "Self-consistent field DFT energy of a structure with Quantum ESPRESSO pw.x, with the "
        "balanced protocol and the SSSP 1.3 PBEsol efficiency pseudopotentials. Runs on the local "
        "target only. structure is {mp_id}, {cif}, {uuid}, or {step, output} of an earlier step "
        "that outputs a StructureData, for example md.mlip.v1's final_structure. mpi_procs sets "
        "the MPI ranks (default: the target's resources for pw). omp_threads sets OpenMP threads "
        "per rank (default: not set). The SSSP pseudopotential family must be installed in the "
        "profile, or the task is unavailable. Headline: total_energy (eV) and fermi_energy (eV). "
        "Outputs: output_parameters, output_structure, output_trajectory, output_band and "
        "output_kpoints. Flag: completed."
    )
    examples: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "task_id": "dft.scf.v1",
            "version": 1,
            "inputs": {"structure": {"mp_id": "mp-13"}, "mpi_procs": 2},
        },
        {
            "task_id": "dft.scf.v1",
            "version": 1,
            "inputs": {"structure": {"step": 0, "output": "final_structure"}},
        },
    )

    @classmethod
    def process_class(cls) -> type:
        return WorkflowFactory(PROCESS)

    def predict(self, inputs: DftScfInputs, ctx: StepContext) -> Prediction:
        structure = self.structure_prediction(inputs, ctx)
        quantities = {"calcjobs": 1.0}
        if structure is not None:
            quantities["natoms"] = float(structure.natoms)
        return Prediction(quantities=quantities)

    def make_builder(self, inputs: DftScfInputs, ctx: BuildContext) -> Any:
        pseudos, ecutwfc, ecutrho = qe_common.pseudo_inputs(self.require_structure(ctx))
        return self.pw_builder(
            inputs, ctx, PROTOCOL, qe_common.pw_overrides(pseudos, ecutwfc, ecutrho)
        )

    def envelope_extra(self, node: Any) -> dict[str, Any]:
        return {
            "pseudo_family": PSEUDO_FAMILY,
            "protocol": PROTOCOL,
            "parameters": _input_parameters(node),
        }
