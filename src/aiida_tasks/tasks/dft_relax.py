"""DFT geometry relaxation (`dft.relax.v1`) over aiida-quantumespresso's `PwRelaxWorkChain`.

The plugin owns the physics: the `balanced` protocol, its convergence thresholds, the initial
relaxation and the meta-convergence loop. This module selects the family, the relax type and the
loop bound, pins the inherited values into both `PwBaseWorkChain` inputs, and maps the stored
output onto the shared envelope.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar, Literal

import numpy as np
from aiida.plugins import WorkflowFactory
from aiida_quantumespresso.common.types import RelaxType
from pydantic import Field

from aiida_tasks.models import Model
from aiida_tasks.task import BuildContext, Prediction, StepContext
from aiida_tasks.tasks import qe_common
from aiida_tasks.tasks.qe_common import PSEUDO_FAMILY, PW_BASE_PINS, PW_ROLE, PwInputs, PwTask
from aiida_tasks.tasks.workchain import check_pinned

PROCESS = "quantumespresso.pw.relax"
PROTOCOL = "balanced"
MAX_META_ITERATIONS = 5
NAMESPACES = ("base_init_relax", "base_relax")
VC_PINS = ("CELL.press_conv_thr",)
RELAX_TYPES = {"positions": RelaxType.POSITIONS, "positions_cell": RelaxType.POSITIONS_CELL}


class DftRelaxInputs(PwInputs):
    relax_type: Literal["positions", "positions_cell"] = Field(
        default="positions_cell",
        description=(
            "What relaxes: positions_cell (variable-cell, the default) relaxes the atoms and the "
            "cell, positions keeps the cell fixed."
        ),
    )


def _output(node: Any, port: str) -> Any:
    return node.outputs[port] if port in node.outputs else None


def _volume(node: Any) -> float | None:
    structure = _output(node, "output_structure")
    return None if structure is None else float(structure.get_cell_volume())


def _last_frame(node: Any, array: str) -> Any:
    trajectory = _output(node, "output_trajectory")
    if trajectory is None or array not in trajectory.get_arraynames():
        return None
    return trajectory.get_array(array)[-1]


def _max_force(node: Any) -> float | None:
    forces = _last_frame(node, "forces")
    return None if forces is None else float(np.linalg.norm(forces, axis=-1).max())


def _pressure(node: Any) -> float | None:
    stress = _last_frame(node, "stress")
    return None if stress is None else float(np.trace(stress) / 3)


def _base_parameters(node: Any) -> dict[str, Any]:
    links = node.base.links.get_incoming(link_label_filter="base_relax__pw__parameters").all()
    return links[0].node.get_dict() if links else {}


class DftRelaxTask(PwTask):
    id: ClassVar[str] = "dft.relax.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Geometry relaxation of a structure with Quantum ESPRESSO (pw.x), with the balanced "
        "protocol and the SSSP 1.3 PBEsol efficiency pseudopotentials."
    )
    targets: ClassVar[tuple[str, ...]] = ("local",)
    input_model: ClassVar[type[Model]] = DftRelaxInputs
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
    units: ClassVar[dict[str, str]] = {
        "total_energy": "eV",
        "volume": "Å^3",
        "max_force": "eV/Å",
        "pressure": "GPa",
    }
    pins: ClassVar[dict[str, Any]] = {
        "protocol": PROTOCOL,
        "pseudo_family": PSEUDO_FAMILY,
        "meta_convergence": True,
        "max_meta_convergence_iterations": MAX_META_ITERATIONS,
        "variable_cell_pinned": list(VC_PINS),
    }
    pinned: ClassVar[dict[str, tuple[str, ...]]] = {
        f"{namespace}.pw.parameters": PW_BASE_PINS for namespace in NAMESPACES
    }
    options_paths: ClassVar[dict[str, tuple[str, ...]]] = {
        PW_ROLE: tuple(f"{namespace}.pw" for namespace in NAMESPACES)
    }
    headlines: ClassVar[dict[str, Any]] = {
        "total_energy": "output_parameters.energy",
        "volume": _volume,
        "max_force": _max_force,
        "pressure": _pressure,
    }
    usage: ClassVar[str] = (
        "Geometry relaxation of a structure with Quantum ESPRESSO pw.x, with the balanced "
        "protocol and the SSSP 1.3 PBEsol efficiency pseudopotentials: an initial relaxation, "
        "then variable-cell relaxations until the cell and positions stop changing (at most "
        f"{MAX_META_ITERATIONS} rounds). Runs on the local target only. structure is {{mp_id}}, "
        "{cif}, {uuid}, or {step, output} of an earlier step that outputs a StructureData, for "
        "example md.mlip.v1's final_structure. relax_type is positions_cell (default: atoms and "
        "cell) or positions (fixed cell). mpi_procs sets the MPI ranks (default: the target's "
        "resources for pw). omp_threads sets OpenMP threads per rank (default: not set). The "
        "SSSP pseudopotential family must be installed in the profile, or the task is "
        "unavailable. calcjobs is an upper bound (restarts are not counted). Headline: "
        "total_energy (eV), volume (Å^3), max_force (eV/Å, the largest atomic force) and "
        "pressure (GPa) of the final frame. Outputs: output_structure (the relaxed structure; "
        "chain it with {step, output: output_structure}), output_parameters, "
        "output_trajectory, output_band and output_kpoints. Flag: completed."
    )
    examples: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "task_id": "dft.relax.v1",
            "version": 1,
            "inputs": {"structure": {"mp_id": "mp-13"}, "mpi_procs": 2},
        },
        {
            "task_id": "dft.relax.v1",
            "version": 1,
            "inputs": {"structure": {"mp_id": "mp-13"}, "relax_type": "positions"},
        },
        {
            "task_id": "dft.relax.v1",
            "version": 1,
            "inputs": {"structure": {"step": 0, "output": "final_structure"}},
        },
    )

    @classmethod
    def process_class(cls) -> type:
        return WorkflowFactory(PROCESS)

    def predict(self, inputs: DftRelaxInputs, ctx: StepContext) -> Prediction:
        quantities = {"calcjobs": float(1 + MAX_META_ITERATIONS)}
        structure = self.structure_prediction(inputs, ctx)
        if structure is None:
            return Prediction(quantities=quantities)
        quantities["natoms"] = float(structure.natoms)
        if inputs.relax_type == "positions_cell":
            structure = replace(structure, cell=None)
        return Prediction(quantities=quantities, structure=structure)

    def make_builder(self, inputs: DftRelaxInputs, ctx: BuildContext) -> Any:
        pseudos, ecutwfc, ecutrho = qe_common.pseudo_inputs(self.require_structure(ctx))
        overrides = {
            "meta_convergence": True,
            "max_meta_convergence_iterations": MAX_META_ITERATIONS,
            **{
                namespace: qe_common.pw_overrides(pseudos, ecutwfc, ecutrho)
                for namespace in NAMESPACES
            },
        }
        builder = self.pw_builder(
            inputs, ctx, PROTOCOL, overrides, relax_type=RELAX_TYPES[inputs.relax_type]
        )
        if inputs.relax_type == "positions_cell":
            vc_pinned = {f"{namespace}.pw.parameters": VC_PINS for namespace in NAMESPACES}
            check_pinned(self.id, builder, vc_pinned)
        return builder

    def envelope_extra(self, node: Any) -> dict[str, Any]:
        return {
            "pseudo_family": PSEUDO_FAMILY,
            "protocol": PROTOCOL,
            "parameters": _base_parameters(node),
        }
