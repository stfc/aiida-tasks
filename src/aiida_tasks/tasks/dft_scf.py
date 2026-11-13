"""DFT self-consistent field run (`dft.scf.v1`) over aiida-quantumespresso's `PwBaseWorkChain`.

The plugin owns the physics: the `balanced` protocol, its convergence thresholds and the cutoffs of
the pseudopotential family. This module selects the family, pins the inherited values into the
input, and maps the stored output onto the shared envelope. It overrides nothing else.
"""

from __future__ import annotations

from typing import Any, ClassVar

from aiida import orm
from aiida.plugins import WorkflowFactory
from aiida_pseudo.groups.family import SsspFamily
from ase import Atoms
from pydantic import Field

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import Envelope, Issue, Model, StepRef, StructureInput, TaskError
from aiida_tasks.status import derive_status
from aiida_tasks.structure import to_structure_data
from aiida_tasks.targets import metadata_options
from aiida_tasks.task import (
    BuildContext,
    PredictedStructure,
    Prediction,
    StepContext,
    StepOutcome,
    Task,
)

PROCESS = "quantumespresso.pw.base"
PROTOCOL = "balanced"
PSEUDO_FAMILY = "SSSP/1.3/PBEsol/efficiency"
PW_ROLE = "pw"
#: Inherited values the input must carry explicitly, not left to pw.x defaults (ticket 04).
PINNED: dict[str, list[str]] = {
    "CONTROL": ["etot_conv_thr", "forc_conv_thr"],
    "SYSTEM": ["smearing", "occupations", "nosym"],
    "ELECTRONS": ["conv_thr", "mixing_beta", "electron_maxstep"],
}
_INSTALL_HINT = "install it with: aiida-pseudo install sssp -v 1.3 -x PBEsol -p efficiency"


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


def _family() -> SsspFamily | None:
    return orm.QueryBuilder().append(SsspFamily, filters={"label": PSEUDO_FAMILY}).first(flat=True)


def _family_missing() -> Issue:
    return Issue(
        code="pseudo_family_missing",
        message=f"the pseudo family {PSEUDO_FAMILY!r} is not installed",
        field="structure",
        hint=_INSTALL_HINT,
    )


def _pseudo_inputs(structure: orm.StructureData) -> tuple[dict[str, Any], float, float]:
    """Pseudos per kind and the family's recommended cutoffs (Ry) for `structure`.

    Raises:
        TaskError: The family is not installed, or it has no pseudo for an element.
    """
    family = _family()
    if family is None:
        raise TaskError([_family_missing()])
    try:
        pseudos = family.get_pseudos(structure=structure)
        ecutwfc, ecutrho = family.get_recommended_cutoffs(structure=structure, unit="Ry")
    except ValueError as exc:
        raise TaskError(
            [Issue(code="pseudo_missing", message=str(exc), field="structure", hint=_INSTALL_HINT)]
        ) from exc
    return pseudos, ecutwfc, ecutrho


def _overrides(pseudos: dict[str, Any], ecutwfc: float, ecutrho: float) -> dict[str, Any]:
    return {
        "pw": {
            "pseudos": pseudos,
            "parameters": {"SYSTEM": {"ecutwfc": ecutwfc, "ecutrho": ecutrho}},
        },
    }


def _check_pinned(parameters: dict[str, Any]) -> None:
    missing = [
        f"{namelist}.{key}"
        for namelist, keys in PINNED.items()
        for key in keys
        if key not in parameters.get(namelist, {})
    ]
    if missing:
        raise ValueError(f"the input does not set {missing}; these values must be explicit")


def _exit_message(process: type, code: int | None, fallback: str | None) -> str | None:
    if code is None:
        return fallback
    for exit_code in process.spec().exit_codes.values():
        if exit_code.status == code and "{" not in exit_code.message:
            return exit_code.message
    return fallback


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


class DftScfTask(Task):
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
    pins: ClassVar[dict[str, Any]] = {
        "protocol": PROTOCOL,
        "pseudo_family": PSEUDO_FAMILY,
        "pinned_inputs": PINNED,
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
        if _family() is None:
            return [_family_missing()]
        return []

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
            try:
                _pseudo_inputs(orm.StructureData(ase=Atoms(symbols=symbols)))
            except TaskError as exc:
                return exc.issues
            return []
        if ctx.structure is None:
            return [
                Issue(
                    code="structure_unresolved",
                    message="The structure could not be resolved.",
                    field="structure",
                    hint="Give a valid mp_id, cif or uuid source.",
                )
            ]
        try:
            _pseudo_inputs(to_structure_data(ctx.structure))
        except TaskError as exc:
            return exc.issues
        return []

    def predict(self, inputs: DftScfInputs, ctx: StepContext) -> Prediction:
        structure = _structure_prediction(self, inputs, ctx)
        quantities = {"calcjobs": 1.0}
        if structure is not None:
            quantities["natoms"] = float(structure.natoms)
        return Prediction(quantities=quantities)

    def build_inputs(self, inputs: DftScfInputs, ctx: BuildContext) -> Any:
        if ctx.structure is None:
            raise ValueError("dft.scf.v1 needs the stored structure in ctx.structure")
        pseudos, ecutwfc, ecutrho = _pseudo_inputs(ctx.structure)
        try:
            builder = self.process_class().get_builder_from_protocol(
                ctx.codes[PW_ROLE],
                ctx.structure,
                protocol=PROTOCOL,
                overrides=_overrides(pseudos, ecutwfc, ecutrho),
            )
        except ValueError as exc:
            raise TaskError(
                [Issue(code="structure_unsupported", message=str(exc), field="structure")]
            ) from exc
        _check_pinned(builder.pw["parameters"].get_dict())

        builder.pw.metadata.options.update(
            metadata_options(
                ctx.target,
                PW_ROLE,
                omp_threads=inputs.omp_threads,
                num_mpiprocs_per_machine=inputs.mpi_procs,
            )
        )
        return builder

    def classify(self, node: Any) -> StepOutcome:
        return "finished" if node.is_finished_ok else "failed"

    def summarise(self, node: Any) -> Envelope:
        cite = f"{self.id} pk={node.pk}"
        results = (
            node.outputs.output_parameters.get_dict() if "output_parameters" in node.outputs else {}
        )
        headline: dict[str, dict[str, Any]] = {}
        for key, name in (("energy", "total_energy"), ("fermi_energy", "fermi_energy")):
            if key in results:
                headline[name] = {"value": results[key], "unit": self.units[name], "cite": cite}

        exit_code = node.exit_status
        return Envelope(
            task_id=self.id,
            task_version=self.version,
            uuid=node.uuid,
            pk=node.pk,
            status=derive_status(node),
            exit={
                "code": exit_code,
                "message": _exit_message(self.process_class(), exit_code, node.exit_message),
            },
            headline=headline,
            flags=self.flags(node),
            outputs={
                link.link_label: link.node.uuid
                for link in node.base.links.get_outgoing().all()
                if link.link_label in self.output_types
            },
            extra={
                "pseudo_family": PSEUDO_FAMILY,
                "protocol": PROTOCOL,
                "parameters": _input_parameters(node),
            },
        )

    def flags(self, node: Any) -> dict[str, bool | None]:
        if not node.is_terminated:
            return {"completed": None}
        return {"completed": node.is_finished_ok}
