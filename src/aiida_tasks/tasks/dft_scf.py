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
from pydantic import Field

from aiida_tasks.models import Envelope, Issue, Model, StructureSource, TaskError
from aiida_tasks.status import derive_status
from aiida_tasks.structure import ResolvedStructure, to_structure_data
from aiida_tasks.tasks.base import BuildContext, Prediction, Task

PROCESS = "quantumespresso.pw.base"
PROTOCOL = "balanced"
PSEUDO_FAMILY = "SSSP/1.3/PBEsol/efficiency"
#: Inherited values the input must carry explicitly, not left to pw.x defaults (ticket 04).
PINNED = {
    "CONTROL": ("etot_conv_thr", "forc_conv_thr"),
    "SYSTEM": ("smearing", "occupations", "nosym"),
    "ELECTRONS": ("conv_thr", "mixing_beta", "electron_maxstep"),
}
_INSTALL_HINT = "install it with: aiida-pseudo install sssp -v 1.3 -x PBEsol -p efficiency"


class DftScfInputs(Model):
    structure: StructureSource = Field(
        description="Structure to compute: {mp_id}, {cif: text} or {uuid} of a StructureData."
    )
    mpi_procs: int = Field(
        default=1, ge=1, description="MPI ranks, run as mpirun -np N pw.x (OpenMPI in the image)."
    )
    omp_threads: int = Field(
        default=1, ge=1, description="OpenMP threads per MPI rank (OMP_NUM_THREADS)."
    )


def _family() -> SsspFamily | None:
    return orm.QueryBuilder().append(SsspFamily, filters={"label": PSEUDO_FAMILY}).first(flat=True)


def _pseudo_inputs(structure: orm.StructureData) -> tuple[dict[str, Any], float, float]:
    """Pseudos per kind and the family's recommended cutoffs (Ry) for `structure`.

    Raises:
        TaskError: The family is not installed, or it has no pseudo for an element.
    """
    family = _family()
    if family is None:
        raise TaskError(
            [
                Issue(
                    code="pseudo_family_missing",
                    message=f"the pseudo family {PSEUDO_FAMILY!r} is not installed",
                    field="structure",
                    hint=_INSTALL_HINT,
                )
            ]
        )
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


class DftScfTask(Task):
    id: ClassVar[str] = "dft.scf.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Self-consistent field DFT energy of a structure with Quantum ESPRESSO (pw.x), with the "
        "balanced protocol and the SSSP 1.3 PBEsol efficiency pseudopotentials."
    )
    targets: ClassVar[tuple[str, ...]] = ("local",)
    code_roles: ClassVar[tuple[str, ...]] = ("pw",)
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

    @classmethod
    def process_class(cls) -> type:
        return WorkflowFactory(PROCESS)

    def validate_inputs(
        self,
        inputs: DftScfInputs,
        upstream: dict[int, Prediction],
        structure: ResolvedStructure | None = None,
    ) -> list[Issue]:
        if structure is None:
            return [
                Issue(
                    code="structure_unresolved",
                    message="The structure could not be resolved.",
                    field="structure",
                    hint="Give a valid mp_id, cif or uuid source.",
                )
            ]
        try:
            _pseudo_inputs(to_structure_data(structure))
        except TaskError as exc:
            return exc.issues
        return []

    def predict(
        self,
        inputs: DftScfInputs,
        upstream: dict[int, Prediction],
        structure: ResolvedStructure | None = None,
    ) -> Prediction:
        return Prediction(natoms=None if structure is None else len(structure.atoms))

    def build_inputs(self, inputs: DftScfInputs, ctx: BuildContext) -> Any:
        if ctx.structure is None:
            raise ValueError("dft.scf.v1 needs the stored structure in ctx.structure")
        pseudos, ecutwfc, ecutrho = _pseudo_inputs(ctx.structure)
        builder = self.process_class().get_builder_from_protocol(
            ctx.codes["pw"],
            ctx.structure,
            protocol=PROTOCOL,
            overrides=_overrides(pseudos, ecutwfc, ecutrho),
        )
        _check_pinned(builder.pw["parameters"].get_dict())
        builder.pw.metadata.options.resources = {
            "num_machines": 1,
            "num_mpiprocs_per_machine": inputs.mpi_procs,
        }
        builder.pw.metadata.options.prepend_text = f"export OMP_NUM_THREADS={inputs.omp_threads}"
        return builder

    def summarise(self, node: Any) -> Envelope:
        cite = f"{self.id} pk={node.pk}"
        results = (
            node.outputs.output_parameters.get_dict() if "output_parameters" in node.outputs else {}
        )
        headline: dict[str, dict[str, Any]] = {}
        for key, name in (("energy", "total_energy"), ("fermi_energy", "fermi_energy")):
            if key in results and f"{key}_units" in results:
                headline[name] = {
                    "value": results[key],
                    "unit": results[f"{key}_units"],
                    "cite": cite,
                }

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
