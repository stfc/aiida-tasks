"""Quantum ESPRESSO helpers shared by the tasks that run aiida-quantumespresso workchains: the
pseudopotential family, its recommended cutoffs, the checks of a structure against it, and
`PwTask`, the base of the tasks that run `pw.x` on one structure."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from aiida import orm
from aiida_pseudo.groups.family import SsspFamily
from ase import Atoms
from pydantic import Field

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import Issue, Model, StepRef, StructureInput, TaskError
from aiida_tasks.structure import to_structure_data
from aiida_tasks.targets import metadata_options
from aiida_tasks.task import BuildContext, PredictedStructure, StepContext
from aiida_tasks.tasks.workchain import WorkChainTask

PSEUDO_FAMILY = "SSSP/1.3/PBEsol/efficiency"
INSTALL_HINT = "install it with: aiida-pseudo install sssp -v 1.3 -x PBEsol -p efficiency"
PW_ROLE = "pw"

#: Inherited values of a `PwBaseWorkChain` protocol that its `pw.parameters` must carry explicitly.
PW_BASE_PINS = (
    "CONTROL.etot_conv_thr",
    "CONTROL.forc_conv_thr",
    "SYSTEM.smearing",
    "SYSTEM.occupations",
    "SYSTEM.nosym",
    "ELECTRONS.conv_thr",
    "ELECTRONS.mixing_beta",
    "ELECTRONS.electron_maxstep",
)


def family() -> SsspFamily | None:
    return orm.QueryBuilder().append(SsspFamily, filters={"label": PSEUDO_FAMILY}).first(flat=True)


def family_missing() -> Issue:
    return Issue(
        code="pseudo_family_missing",
        message=f"the pseudo family {PSEUDO_FAMILY!r} is not installed",
        field="structure",
        hint=INSTALL_HINT,
    )


def preflight_issues() -> list[Issue]:
    """The task is unavailable until the family is installed in the profile."""
    return [family_missing()] if family() is None else []


def pseudo_inputs(structure: orm.StructureData) -> tuple[dict[str, Any], float, float]:
    """Pseudos per kind and the family's recommended cutoffs (Ry) for `structure`.

    Raises:
        TaskError: The family is not installed, or it has no pseudo for an element.
    """
    found = family()
    if found is None:
        raise TaskError([family_missing()])
    try:
        pseudos = found.get_pseudos(structure=structure)
        ecutwfc, ecutrho = found.get_recommended_cutoffs(structure=structure, unit="Ry")
    except ValueError as exc:
        raise TaskError(
            [Issue(code="pseudo_missing", message=str(exc), field="structure", hint=INSTALL_HINT)]
        ) from exc
    return pseudos, ecutwfc, ecutrho


def structure_issues(structure: orm.StructureData) -> list[Issue]:
    """Errors when the family is missing or lacks a pseudo for an element of `structure`."""
    try:
        pseudo_inputs(structure)
    except TaskError as exc:
        return exc.issues
    return []


def symbol_issues(symbols: Sequence[str]) -> list[Issue]:
    """`structure_issues` for chemical symbols alone, as a predicted structure carries them."""
    return structure_issues(orm.StructureData(ase=Atoms(symbols=list(symbols))))


def pw_overrides(pseudos: dict[str, Any], ecutwfc: float, ecutrho: float) -> dict[str, Any]:
    """The `PwBaseWorkChain` overrides that select the family's pseudos and cutoffs."""
    return {
        "pw": {
            "pseudos": pseudos,
            "parameters": {"SYSTEM": {"ecutwfc": ecutwfc, "ecutrho": ecutrho}},
        },
    }


class PwInputs(Model):
    """The inputs every `PwTask` takes: a structure and the parallel layout of `pw.x`."""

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


class PwTask(WorkChainTask):
    """A task over a workchain that runs `pw.x` on one structure with the SSSP family.

    A subclass declares `id`, `version`, `targets`, `input_model` (a `PwInputs`), the outputs,
    headlines and pins, and implements `process_class`, `predict` and `make_builder`
    (`pw_builder` wraps the protocol call). Every CalcJob of the workchain is `pw.x`, so the
    operator's `pw` role options go to every namespace in `options_paths`.
    """

    code_roles: ClassVar[tuple[str, ...]] = (PW_ROLE,)
    structure_field: ClassVar[str | None] = "structure"
    supercell_field: ClassVar[str | None] = None
    allowlisted_fields: ClassVar[dict[str, str]] = {}

    def preflight(self, target: TargetConfig) -> list[Issue]:
        return preflight_issues()

    def structure_prediction(self, inputs: PwInputs, ctx: StepContext) -> PredictedStructure | None:
        """The structure the step runs on: the upstream prediction for a chained structure."""
        ref = inputs.structure
        if isinstance(ref, StepRef):
            upstream = ctx.upstream.get(ref.step)
            if upstream is None or upstream.structure is None:
                return None
            return self.derive_prediction(upstream.structure, inputs)
        if ctx.structure is None:
            return None
        atoms = ctx.structure.atoms
        cell = [[float(x) for x in row] for row in atoms.cell[:]]
        return PredictedStructure(
            natoms=len(atoms), cell=cell, symbols=atoms.get_chemical_symbols()
        )

    def validate_inputs(self, inputs: PwInputs, ctx: StepContext) -> list[Issue]:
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
            return symbol_issues(symbols)
        if ctx.structure is None:
            return [
                Issue(
                    code="structure_unresolved",
                    message="The structure could not be resolved.",
                    field="structure",
                    hint="Give a valid mp_id, cif or uuid source.",
                )
            ]
        return structure_issues(to_structure_data(ctx.structure))

    def scheduler_overrides(self, inputs: PwInputs, role: str) -> dict[str, Any]:
        return {"num_mpiprocs_per_machine": inputs.mpi_procs}

    def omp_threads(self, inputs: PwInputs, role: str) -> int | None:
        return inputs.omp_threads

    def pw_builder(
        self,
        inputs: PwInputs,
        ctx: BuildContext,
        protocol: str,
        overrides: dict[str, Any],
        **kwargs: Any,
    ) -> Any:
        """`protocol_builder` for the `pw` code and the step's structure.

        The operator's scheduler options go to the plugin as `options=`. A composite plugin
        workchain validates each sub-builder against the code's scheduler when it assigns it,
        before `build_inputs` writes the options, and its own default resources hold only
        `num_machines`.

        Raises:
            TaskError: `structure_unsupported` when the plugin rejects the structure, plus the
                errors of `protocol_builder`.
        """
        try:
            return self.protocol_builder(
                self.process_class(),
                ctx,
                code_args={PW_ROLE: "code"},
                protocol=protocol,
                overrides=overrides,
                options=metadata_options(
                    ctx.target,
                    PW_ROLE,
                    omp_threads=self.omp_threads(inputs, PW_ROLE),
                    **self.scheduler_overrides(inputs, PW_ROLE),
                ),
                **kwargs,
            )
        except ValueError as exc:
            raise TaskError(
                [Issue(code="structure_unsupported", message=str(exc), field="structure")]
            ) from exc
