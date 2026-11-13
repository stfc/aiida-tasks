"""DFT self-consistent field run (`dft.scf.v1`) over aiida-quantumespresso's `PwBaseWorkChain`.

The plugin owns the physics: the `balanced` protocol, its convergence thresholds and the cutoffs of
the pseudopotential family. This module selects the family, pins the inherited values into the
input, and maps the stored output onto the shared envelope. It overrides nothing else.
"""

from __future__ import annotations

from typing import Any, ClassVar

from aiida.plugins import WorkflowFactory
from pydantic import Field

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import Issue, Model, StepRef, StructureInput, TaskError
from aiida_tasks.structure import to_structure_data
from aiida_tasks.task import (
    BuildContext,
    PredictedStructure,
    Prediction,
    StepContext,
)
from aiida_tasks.tasks import qe_common
from aiida_tasks.tasks.qe_common import PSEUDO_FAMILY
from aiida_tasks.tasks.workchain import WorkChainTask

PROCESS = "quantumespresso.pw.base"
PROTOCOL = "balanced"
PW_ROLE = "pw"


class DftScfInputs(Model):
    structure: StructureInput = Field(
        description=(
            "Structure to compute: {mp_id}, {cif: text}, {uuid} of a StructureData, or "
            "{step, output} of an earlier step that outputs a StructureData."
        )
    )
    mpi_procs: int | None = Field(
        default=None,
        ge=1,
        description="MPI ranks per machine. Default: the target's resources for pw.",
    )
    omp_threads: int | None = Field(
        default=None,
        ge=1,
        description="OpenMP threads per MPI rank (OMP_NUM_THREADS). Default: not set.",
    )


def _overrides(pseudos: dict[str, Any], ecutwfc: float, ecutrho: float) -> dict[str, Any]:
    return {
        "pw": {
            "pseudos": pseudos,
            "parameters": {"SYSTEM": {"ecutwfc": ecutwfc, "ecutrho": ecutrho}},
        },
    }


def _input_parameters(node: Any) -> dict[str, Any]:
    links = node.base.links.get_incoming(link_label_filter="pw__parameters").all()
    return links[0].node.get_dict() if links else {}


def _structure_prediction(
    task: DftScfTask, inputs: DftScfInputs, ctx: StepContext
) -> PredictedStructure | None:
    ref = inputs.structure
    if isinstance(ref, StepRef):
        upstream = ctx.upstream.get(ref.step)
        if upstream is None or upstream.structure is None:
            return None
        return task.derive_prediction(upstream.structure, inputs)
    if ctx.structure is None:
        return None
    atoms = ctx.structure.atoms
    cell = [[float(x) for x in row] for row in atoms.cell[:]]
    return PredictedStructure(natoms=len(atoms), cell=cell, symbols=atoms.get_chemical_symbols())


class DftScfTask(WorkChainTask):
    id: ClassVar[str] = "dft.scf.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Self-consistent field DFT energy of a structure with Quantum ESPRESSO (pw.x), with the "
        "balanced protocol and the SSSP 1.3 PBEsol efficiency pseudopotentials."
    )
    # Only the local target has a verified pw code (the QE container preset). Adding a target here
    # changes the fingerprint, so approvals made before the change are refused, as intended.
    targets: ClassVar[tuple[str, ...]] = ("local",)
    code_roles: ClassVar[tuple[str, ...]] = (PW_ROLE,)
    input_model: ClassVar[type[Model]] = DftScfInputs
    structure_field: ClassVar[str | None] = "structure"
    supercell_field: ClassVar[str | None] = None
    allowlisted_fields: ClassVar[dict[str, str]] = {}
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
    pinned: ClassVar[dict[str, tuple[str, ...]]] = {
        "pw.parameters": (
            "CONTROL.etot_conv_thr",
            "CONTROL.forc_conv_thr",
            "SYSTEM.smearing",
            "SYSTEM.occupations",
            "SYSTEM.nosym",
            "ELECTRONS.conv_thr",
            "ELECTRONS.mixing_beta",
            "ELECTRONS.electron_maxstep",
        ),
    }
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

    def preflight(self, target: TargetConfig) -> list[Issue]:
        return qe_common.preflight_issues()

    def validate_inputs(self, inputs: DftScfInputs, ctx: StepContext) -> list[Issue]:
        ref = inputs.structure
        if isinstance(ref, StepRef):
            upstream = ctx.upstream.get(ref.step)
            if upstream is None or upstream.structure is None:
                return [
                    Issue(
                        code="upstream_structure_missing",
                        message=f"step {ref.step} does not predict a structure",
                        field="structure",
                        hint="Reference an earlier step that outputs a StructureData.",
                    )
                ]
            derived = self.derive_prediction(upstream.structure, inputs)
            symbols = None if derived is None else derived.symbols
            if symbols is None:
                return []
            return qe_common.symbol_issues(symbols)
        if ctx.structure is None:
            return [
                Issue(
                    code="structure_unresolved",
                    message="The structure could not be resolved.",
                    field="structure",
                    hint="Give a valid mp_id, cif or uuid source.",
                )
            ]
        return qe_common.structure_issues(to_structure_data(ctx.structure))

    def predict(self, inputs: DftScfInputs, ctx: StepContext) -> Prediction:
        structure = _structure_prediction(self, inputs, ctx)
        quantities = {"calcjobs": 1.0}
        if structure is not None:
            quantities["natoms"] = float(structure.natoms)
        return Prediction(quantities=quantities)

    def scheduler_overrides(self, inputs: DftScfInputs, role: str) -> dict[str, Any]:
        return {"num_mpiprocs_per_machine": inputs.mpi_procs}

    def omp_threads(self, inputs: DftScfInputs, role: str) -> int | None:
        return inputs.omp_threads

    def make_builder(self, inputs: DftScfInputs, ctx: BuildContext) -> Any:
        pseudos, ecutwfc, ecutrho = qe_common.pseudo_inputs(self.require_structure(ctx))
        try:
            return self.protocol_builder(
                self.process_class(),
                ctx,
                code_args={PW_ROLE: "code"},
                protocol=PROTOCOL,
                overrides=_overrides(pseudos, ecutwfc, ecutrho),
            )
        except ValueError as exc:
            raise TaskError(
                [Issue(code="structure_unsupported", message=str(exc), field="structure")]
            ) from exc

    def envelope_extra(self, node: Any) -> dict[str, Any]:
        return {
            "pseudo_family": PSEUDO_FAMILY,
            "protocol": PROTOCOL,
            "parameters": _input_parameters(node),
        }
