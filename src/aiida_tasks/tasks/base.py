"""The task contract (handoff section 6). Adapters subclass `Task` and are registered
under the entry-point group `aiida_tasks.tasks`. A task submits nothing and stores
nothing except through the builder it returns; only `advance` submits."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from pydantic import BaseModel

from aiida_tasks.models import Envelope, Issue
from aiida_tasks.structure import ResolvedStructure


@dataclass
class Prediction:
    """What a step will produce, computed from inputs (and upstream predictions)."""

    shapes: dict[str, Any] = field(default_factory=dict)  # e.g. {"traj_output": {"n_frames": 101}}
    n_feff_jobs: int | None = None
    stored_bytes: int | None = None
    natoms: int | None = None
    steps: int | None = None


@dataclass
class BuildContext:
    """Services the core hands to a task so the task stays pure.

    structure: the stored (post-supercell) StructureData for steps with a `structure`
      input, else None. codes: role -> loaded AbstractCode (roles in `Task.code_roles`).
    refs: input field name -> real upstream node, for fields given as a StepRef/NodeRef.
    """

    structure: Any = None
    codes: dict[str, Any] = field(default_factory=dict)
    refs: dict[str, Any] = field(default_factory=dict)
    target: str = "local"


class Task(ABC):
    id: ClassVar[str]  # read from plugin's exported TASK_ID where the plugin has one
    version: ClassVar[int]
    description: ClassVar[str]
    targets: ClassVar[tuple[str, ...]] = ("local", "scarf")
    code_roles: ClassVar[tuple[str, ...]] = ()  # roles the core must load, e.g. ("janus",)
    # input fields that are node references (StepRef | NodeRef) -> expected output type name
    ref_fields: ClassVar[dict[str, str]] = {}
    input_model: ClassVar[type[BaseModel]]
    # output port -> AiiDA data type class name, used to type-check step references
    output_types: ClassVar[dict[str, str]]
    # unit per headline key; AiiDA Float nodes carry none
    units: ClassVar[dict[str, str]] = {}

    @classmethod
    @abstractmethod
    def process_class(cls) -> type:
        """The AiiDA CalcJob/WorkChain class (loaded lazily via the plugin factory)."""

    @abstractmethod
    def validate_inputs(
        self,
        inputs: BaseModel,
        upstream: dict[int, Prediction],
        structure: ResolvedStructure | None = None,
    ) -> list[Issue]:
        """Plugin-level validation, after the pydantic model. Never raises for bad input."""

    @abstractmethod
    def predict(
        self,
        inputs: BaseModel,
        upstream: dict[int, Prediction],
        structure: ResolvedStructure | None = None,
    ) -> Prediction:
        """Pure. `upstream` maps step index -> that step's Prediction. `structure` is the
        resolved, supercelled structure of this step (None if the task has no structure input)."""

    @abstractmethod
    def build_inputs(self, inputs: BaseModel, ctx: BuildContext) -> Any:
        """Pure over `ctx`. Returns an unstored ProcessBuilder with every relied-on value set."""

    @abstractmethod
    def summarise(self, node: Any) -> Envelope:
        """Pure over stored nodes. Generated on request, never stored."""

    @abstractmethod
    def flags(self, node: Any) -> dict[str, bool | None]:
        """Deterministic. False pauses the plan; None means unknowable (not a pause)."""
