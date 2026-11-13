"""Request and response models shared by the core and every transport adapter."""

from __future__ import annotations

from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

Severity = Literal["error", "warning"]
StepOutcome = Literal["finished", "partial", "failed"]
StepState = Literal[
    "created",
    "waiting",
    "running",
    "finished",
    "failed",
    "excepted",
    "killed",
    "needs_attention",
]
PlanState = Literal[
    "awaiting_approval",
    "running",
    "paused",
    "finished",
    "failed",
    "stopped",
    "superseded",
]
PauseCode = Literal[
    "flags",
    "needs_attention",
    "fingerprint_changed",
    "step_blocked",
    "submit_failed",
]
EventKind = Literal[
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
]
# Actions a client may be told to take next. Most are operation names (ops.py). `wait` is for
# the service moving the plan on by itself; `share_approve_url` is for the person to open the link.
NextActionName = Literal[
    "check",
    "propose_run",
    "continue_",
    "stop",
    "get_result",
    "wait",
    "share_approve_url",
]

STEP_STATES: tuple[str, ...] = get_args(StepState)
PLAN_STATES: tuple[str, ...] = get_args(PlanState)
PAUSE_CODES: tuple[str, ...] = get_args(PauseCode)
EVENT_KINDS: tuple[str, ...] = get_args(EventKind)
ACTIVE_PLAN_STATES: tuple[PlanState, ...] = ("awaiting_approval", "running", "paused")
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
    severity: Severity = "error"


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
    state: PlanState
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
    status: StepState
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
    state: StepState
    process_uuid: str | None = None
    pk: int | None = None
    envelope: Envelope | None = None
    failed_flags: list[str] = Field(default_factory=list)


class NextAction(Model):
    """One thing to do next, in words a client can show. `action` is an operation name, or one
    of the non-operation actions in `NextActionName`. Who may take it is in `description`."""

    action: NextActionName
    description: str


class CheckResponse(Model):
    plan_id: str
    state: PlanState
    steps: list[StepStatus]
    delayed: bool = False  # daemon is not running while processes are non-terminal
    pause_reason: str | None = None
    pause_code: PauseCode | None = None  # machine-readable reason behind pause_reason
    queued: bool = False  # the next step waits for a free compute slot on its target
    queued_reason: str | None = None
    next_actions: list[NextAction] = Field(default_factory=list)  # what to do now, in order
    taskset_hash: str
    correlation_id: str


class PlanEvent(Model):
    """One entry of the event log. `seq` is global and increases across plans, so a client keeps
    the last one it saw and passes it as `after`. `state_changed` carries
    `{from, to, steps: [{index, from, to}], delayed, pause_code, next_actions}`."""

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
    state: PlanState
    created: str
    task_ids: list[str]
    correlation_id: str
    superseded_by: str | None = None


class TaskInfo(Model):
    id: str
    version: int
    description: str
    usage: str = ""  # how to use the task; documentation, not part of the fingerprint
    examples: list[dict[str, Any]] = Field(default_factory=list)  # StepSpec-shaped; same caveat
    fingerprint: str
    targets: list[str]
    unavailable: dict[str, str] = Field(default_factory=dict)  # target -> failed preflight reason
    input_schema: dict[str, Any]
    outputs: dict[str, str]  # port -> AiiDA valid_type name
