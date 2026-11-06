"""Request and response models shared by the core and every transport adapter."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

STEP_STATES = (
    "created",
    "waiting",
    "running",
    "finished",
    "failed",
    "excepted",
    "killed",
    "needs_attention",
)
PLAN_STATES = (
    "awaiting_approval",
    "running",
    "paused",
    "finished",
    "failed",
    "stopped",
    "superseded",
)
ACTIVE_PLAN_STATES = ("awaiting_approval", "running", "paused")


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Issue(Model):
    """A structured, model-correctable problem. `hint` says what to change."""

    code: str
    message: str
    field: str | None = None
    hint: str | None = None
    severity: Literal["error", "warning"] = "error"


class TaskError(Exception):
    """Raised by the core. Adapters turn it into a 4xx / MCP error / CLI exit 1."""

    def __init__(self, issues: list[Issue], status: int = 422):
        self.issues = issues
        self.status = status
        super().__init__("; ".join(i.message for i in issues))


class ErrorResponse(Model):
    errors: list[Issue]


# ---- structure source (tagged union, handoff section 9) -------------------


class MpIdSource(Model):
    mp_id: str


class CifSource(Model):
    cif: str


class UuidSource(Model):
    uuid: str


StructureSource = MpIdSource | CifSource | UuidSource


# ---- plans -------------------------------------------------------------------


class StepRef(Model):
    """Symbolic reference to an earlier step's output, resolved by `advance`."""

    from_step: int
    output: str


class NodeRef(Model):
    uuid: str


class StepSpec(Model):
    task_id: str
    version: int | None = None  # None at propose time means "latest"; stored pinned
    inputs: dict[str, Any] = Field(default_factory=dict)
    target: str | None = None  # None means the policy default


class PlanSpec(Model):
    steps: list[StepSpec]
    correlation_id: str | None = None
    supersedes: str | None = None  # plan_id of an old plan, closed by this one


class ResolvedStep(Model):
    index: int
    task_id: str
    version: int
    target: str
    inputs: dict[str, Any]  # defaults filled in, structure summarised, refs kept symbolic
    predicted: dict[str, Any] = Field(default_factory=dict)
    warnings: list[Issue] = Field(default_factory=list)


class ProposeResponse(Model):
    plan_id: str
    approve_url: str
    state: str
    steps: list[ResolvedStep]
    structure: dict[str, Any] | None = None  # formula, natoms, cell
    policy: dict[str, Any] = Field(default_factory=dict)
    taskset_hash: str
    correlation_id: str


# ---- envelopes and status ---------------------------------------------------


class Envelope(Model):
    schema_version: int = 1
    task_id: str
    task_version: int
    uuid: str
    pk: int
    status: str
    exit: dict[str, Any] = Field(default_factory=lambda: {"code": None, "message": None})
    headline: dict[str, dict[str, Any]] = Field(default_factory=dict)
    flags: dict[str, bool | None] = Field(default_factory=dict)
    outputs: dict[str, str] = Field(default_factory=dict)  # port -> node uuid
    warnings: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)  # plugin-specific detail


class NodeDescriptor(Model):
    """A stored node that is not a task result. `producer` is the task process that made it
    (uuid, pk, task_id, plan_id, step), if any. `series_url` is set when the node is, or was
    made alongside, an ensemble archive that `/results/{uuid}/series` can plot."""

    uuid: str
    pk: int
    type: str
    label: str
    producer: dict[str, Any] | None = None
    summary: dict[str, Any] = Field(default_factory=dict)
    series_url: str | None = None


class StepStatus(Model):
    index: int
    task_id: str
    state: str
    process_uuid: str | None = None
    pk: int | None = None
    envelope: Envelope | None = None
    failed_flags: list[str] = Field(default_factory=list)


class CheckResponse(Model):
    plan_id: str
    state: str
    steps: list[StepStatus]
    delayed: bool = False  # daemon is not running while processes are non-terminal
    pause_reason: str | None = None
    queued: bool = False  # the next step waits for a free compute slot on its target
    queued_reason: str | None = None
    taskset_hash: str
    correlation_id: str


class ChainSummary(Model):
    plan_id: str
    state: str
    created: str
    task_ids: list[str]
    correlation_id: str
    superseded_by: str | None = None


class TaskInfo(Model):
    id: str
    version: int
    description: str
    targets: list[str]
    input_schema: dict[str, Any]
    outputs: dict[str, str]  # port -> AiiDA valid_type name
