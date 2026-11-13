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
EVENT_KINDS = (
    "proposed",
    "approved",
    "superseded",
    "submitted",
    "recovered",
    "queued",
    "paused",
    "continued",
    "step_failed",
    "stop_requested",
    "kill_failed",
    "state_changed",
)
EVENTS_DEFAULT_LIMIT = 100
EVENTS_MAX_LIMIT = 500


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


# ---- structure input (tagged union, handoff section 5.1) ------------------


class MpIdSource(Model):
    mp_id: str


class CifSource(Model):
    cif: str


class UuidSource(Model):
    uuid: str


class StepRef(Model):
    """Symbolic reference to output port `output` of earlier step `step`, resolved by `advance`."""

    step: int
    output: str


StructureInput = MpIdSource | CifSource | UuidSource | StepRef


# ---- plans -------------------------------------------------------------------


class NodeRef(Model):
    uuid: str


class StepSpec(Model):
    task_id: str
    version: int  # explicit; nothing resolves to "latest"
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
    fingerprint: str  # task fingerprint at propose time; approve and advance compare against it
    predicted: dict[str, Any] = Field(default_factory=dict)  # quantities, shapes, structure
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


class ViewRef(Model):
    """A read-only view of a result node, served at `/results/{uuid}/views/{name}`."""

    name: str
    description: str
    url: str
    params_schema: dict[str, Any] = Field(default_factory=dict)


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
    views: list[ViewRef] = Field(default_factory=list)


class NodeDescriptor(Model):
    """A stored node that is not a task result. `producer` is the task process that made it
    (uuid, pk, task_id, plan_id, step), if any."""

    uuid: str
    pk: int
    type: str
    label: str
    producer: dict[str, Any] | None = None
    summary: dict[str, Any] = Field(default_factory=dict)
    views: list[ViewRef] = Field(default_factory=list)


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
    pause_code: str | None = None  # machine-readable, e.g. "fingerprint_changed", "flags"
    queued: bool = False  # the next step waits for a free compute slot on its target
    queued_reason: str | None = None
    taskset_hash: str
    correlation_id: str


EventKind = Literal[EVENT_KINDS]


class PlanEvent(Model):
    """One entry of the event log. `seq` is global and increases across plans, so a client keeps
    the last one it saw and passes it as `after`. `state_changed` carries
    `{from, to, steps: [{index, from, to}], delayed, pause_code}`."""

    seq: int
    plan_id: str
    kind: EventKind
    at: str
    detail: dict[str, Any] = Field(default_factory=dict)


class EventsResponse(Model):
    events: list[PlanEvent]
    next_after: int  # the `after` of the next page: the last seq returned, or `after` when empty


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
    fingerprint: str
    targets: list[str]
    unavailable: dict[str, str] = Field(default_factory=dict)  # target -> failed preflight reason
    input_schema: dict[str, Any]
    outputs: dict[str, str]  # port -> AiiDA valid_type name
