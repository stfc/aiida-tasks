"""The plugin contracts: `Task` and `View`.

Tasks and views are registered under the entry-point groups `aiida_tasks.tasks` and
`aiida_tasks.views`. A task submits nothing and stores nothing except through the builder it
returns; only `execution.py` submits. The kernel reads the class-level declarations without
running any task code. Nothing in the kernel may name an engine or a code role.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar

from ase import Atoms
from pydantic import BaseModel

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import Envelope, Issue, StepOutcome
from aiida_tasks.resolved import Derivation, ResolvedStructure, supercell, validate_repeats


@dataclass
class PredictedStructure:
    """Structure a step is expected to output, so chained steps can be checked before it runs."""

    natoms: int
    cell: list[list[float]] | None = None
    symbols: list[str] | None = None  # chemical symbols in atom order, when known


def scaled_prediction(predicted: PredictedStructure, repeats: Sequence[int]) -> PredictedStructure:
    """The natoms, cell and symbols a predicted structure has after a supercell of `repeats`."""
    values = validate_repeats(repeats)
    images = math.prod(values)
    cell = (
        None
        if predicted.cell is None
        else [[float(x) * n for x in row] for row, n in zip(predicted.cell, values)]
    )
    symbols = None if predicted.symbols is None else list(predicted.symbols) * images
    return replace(predicted, natoms=predicted.natoms * images, cell=cell, symbols=symbols)


@dataclass
class Prediction:
    """What a step will produce, computed from inputs (and upstream predictions).

    `quantities` names are the ones in `Task.quantities` (e.g. natoms, steps, stored_bytes);
    operator policy limits refer to them by name. Every task reports `calcjobs`, the number of
    CalcJobs the step launches.
    """

    quantities: dict[str, float] = field(default_factory=dict)
    shapes: dict[str, Any] = field(default_factory=dict)  # e.g. {"traj_output": {"n_frames": 101}}
    structure: PredictedStructure | None = None


@dataclass
class StepContext:
    """Read-only services the kernel hands to `validate_inputs` and `predict`.

    structure: this step's resolved structure after `derive_structure` (None if the task has no
    structure input, or it is a StepRef whose producer has not run: then use upstream[...].structure
    and `derive_prediction`).
    upstream: step index -> that step's Prediction. target: the resolved target.
    """

    target: TargetConfig
    structure: ResolvedStructure | None = None
    upstream: dict[int, Prediction] = field(default_factory=dict)


#: What `BuildContext.record` accepts: the protocol a task built from (None when it has none), the
#: overrides it applied on top of it, and whether the process cleans its remote work directory.
#: See `provenance.stamps` for their shapes.
RECORDED = ("protocol", "overrides", "clean_workdir")


@dataclass
class BuildContext:
    """Services the kernel hands to `build_inputs` so the task stays pure.

    structure: the stored StructureData the step runs on (after `derive_structure`) for the step's
    structure field, else None.
    codes: role -> loaded AbstractCode, for the roles in `Task.code_roles` on this target.
    refs: input field name -> real upstream node, for fields given as a StepRef or NodeRef.
    target: the resolved target; resources come from `target.resources`.
    provenance: what the task recorded through `record` while building, stamped on the process.
    """

    target: TargetConfig
    structure: Any = None
    codes: dict[str, Any] = field(default_factory=dict)
    refs: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def record(self, **provenance: Any) -> None:
        """Merge `provenance` into `self.provenance`. The accepted names are `RECORDED`.

        Raises:
            ValueError: A name outside `RECORDED`.
        """
        unknown = sorted(set(provenance) - set(RECORDED))
        if unknown:
            raise ValueError(f"cannot record {unknown}; the recordable names are {list(RECORDED)}")
        self.provenance.update(provenance)


class Task(ABC):
    # identity
    id: ClassVar[str]  # read from the plugin's exported TASK_ID where one exists
    version: ClassVar[int]
    description: ClassVar[str]

    # declarations, read by the kernel without running task code
    input_model: ClassVar[type[BaseModel]]
    targets: ClassVar[tuple[str, ...]] = ()  # targets this task may run on
    code_roles: ClassVar[tuple[str, ...]] = ()  # role names; operator config maps role -> code
    # roles in code_roles that a target may leave unmapped; absent from BuildContext.codes then
    optional_code_roles: ClassVar[tuple[str, ...]] = ()
    # code role -> fnmatch pattern over an AiiDA `default_calc_job_plugin`; read by profile
    # discovery to map a profile's codes onto roles. NOT part of the fingerprint.
    role_plugins: ClassVar[dict[str, str]] = {}
    structure_field: ClassVar[str | None] = None  # input holding a StructureInput
    supercell_field: ClassVar[str | None] = None  # input holding the supercell, if any (default
    # derive_structure reads it)
    # input fields that hold a StepRef | NodeRef to a non-structure node -> expected type name
    ref_fields: ClassVar[dict[str, str]] = {}
    allowlisted_fields: ClassVar[dict[str, str]] = {}  # input field -> allowlist name
    output_types: ClassVar[dict[str, str]]  # output port -> AiiDA type class name
    quantities: ClassVar[tuple[str, ...]] = ()  # names predict() reports, usable in limits
    units: ClassVar[dict[str, str]] = {}  # headline key -> unit
    pins: ClassVar[dict[str, Any]] = {}  # physics-relevant constants; part of the fingerprint
    # documentation for clients, read by search_tasks; NOT part of the fingerprint
    usage: ClassVar[str] = ""  # what it computes, key inputs and values, typical chaining
    examples: ClassVar[tuple[dict[str, Any], ...]] = ()  # StepSpec-shaped; may hold StepRefs

    @classmethod
    @abstractmethod
    def process_class(cls) -> type:
        """The AiiDA CalcJob or WorkChain class, named in code (never a free string)."""

    @classmethod
    def is_available(cls) -> bool:
        """Whether the plugin this task needs is installed. False makes the registry record the
        task as `skipped`, not `delisted`. Default: True."""
        return True

    def preflight(self, target: TargetConfig) -> list[Issue]:
        """Check this task's runtime on `target`. Any error issue marks the task unavailable
        for that target (visible in search_tasks, not delisted). Default: nothing to check."""
        return []

    def derive_structure(self, atoms: Atoms, inputs: BaseModel) -> Derivation | None:
        """Pure and deterministic. The structure this step runs on, derived from its parent's atoms:
        the resolved source at propose, the stored output of an earlier step at advance. None keeps
        the parent. The kernel stores the result with provenance (its label and parameters).
        Default: the supercell named by `supercell_field`, when set."""
        if self.supercell_field is None:
            return None
        return supercell(atoms, getattr(inputs, self.supercell_field))

    def derive_prediction(
        self, predicted: PredictedStructure, inputs: BaseModel
    ) -> PredictedStructure | None:
        """The natoms, cell and symbols `derive_structure` gives for a parent that has not run yet,
        or None when they cannot be known before it runs (the chained check then waits for advance).
        A task whose `derive_structure` is overridden gets None unless it overrides this too.
        Default: the supercell's prediction, or the parent's when there is no derivation."""
        if type(self).derive_structure is not Task.derive_structure:
            return None
        if self.supercell_field is None:
            return predicted
        return scaled_prediction(predicted, getattr(inputs, self.supercell_field))

    def scheduler_options(
        self, inputs: BaseModel, target: TargetConfig
    ) -> dict[str, dict[str, Any]]:
        """Code role -> the `metadata.options` the step's processes get on `target`, as JSON
        values. Pure, and the same values `build_inputs` applies: the kernel records them at
        propose and compares them again before each submission. Default: none."""
        return {}

    @abstractmethod
    def validate_inputs(self, inputs: BaseModel, ctx: StepContext) -> list[Issue]:
        """Plugin-level validation after the pydantic model. Never raises for bad input."""

    @abstractmethod
    def predict(self, inputs: BaseModel, ctx: StepContext) -> Prediction:
        """Pure. Never touches the database."""

    @abstractmethod
    def build_inputs(self, inputs: BaseModel, ctx: BuildContext) -> Any:
        """Pure over `ctx`. Returns an unstored ProcessBuilder with every relied-on value set."""

    def observed_shapes(self, node: Any) -> dict[str, Any]:
        """Shapes of the real outputs of a finished process, by output port. They replace the
        predicted shapes for downstream steps. Default: nothing to refresh."""
        return {}

    @abstractmethod
    def classify(self, node: Any) -> StepOutcome:
        """`partial` pauses the plan and can be overridden; `failed` and `finished` are
        terminal. Called only for a terminated process node."""

    @abstractmethod
    def summarise(self, node: Any) -> Envelope:
        """Pure over stored nodes. Generated on request, never stored."""

    @abstractmethod
    def flags(self, node: Any) -> dict[str, bool | None]:
        """Deterministic. False pauses the plan; None means unknowable (not a pause)."""


class View(ABC):
    """A read-only renderer for a stored node. It takes a node and typed parameters and returns
    JSON-able data. It cannot submit, store or modify anything."""

    name: ClassVar[str]
    description: ClassVar[str]
    params_model: ClassVar[type[BaseModel] | None] = None

    @classmethod
    def is_available(cls) -> bool:
        """Whether the plugin this view needs is installed. False makes the registry record the
        view as `skipped`, not `delisted`. Default: True."""
        return True

    @abstractmethod
    def applies(self, node: Any) -> bool:
        """True when this view can render `node`."""

    def describe(self, node: Any) -> dict[str, Any]:
        """Extra facts about `node` for `NodeDescriptor.summary`, called only when `applies`."""
        return {}

    @abstractmethod
    def render(self, node: Any, params: BaseModel | None) -> dict[str, Any]:
        """Raises TaskError (422) with model-correctable issues for bad parameters."""
