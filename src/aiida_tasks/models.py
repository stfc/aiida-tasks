"""Request and response models shared by the core and every transport adapter."""

from __future__ import annotations

from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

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
    "differs",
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
    "investigation_created",
    "investigation_updated",
    "session_started",
    "session_ended",
]
InvestigationStatus = Literal["active", "paused", "done"]
SessionState = Literal["open", "ended"]
INVESTIGATION_SLUG_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}$"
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
CHAINS_DEFAULT_LIMIT = 100
CHAINS_MAX_LIMIT = 500
TaskDetail = Literal["summary", "full"]
# How an approval reached the service. A client states it in CLIENT_HEADER; the HTTP transport
# accepts only the values below it, and anything else (or no header) counts as "http".
CLIENT_HEADER = "x-aiida-tasks-client"
APPROVED_VIA_CLI = "cli"
APPROVED_VIA_PAGE = "approve_page"
APPROVED_VIA_HTTP = "http"
APPROVED_VIA_ELICITATION = "elicitation"  # typed confirmation inside an MCP form elicitation
DEFAULT_APPROVER_NAME = "approver"
ApproverName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]
# Largest accepted request text, in characters.
TRANSCRIPT_MAX_LENGTH = 20_000_000
GOAL_MAX_LENGTH = 10_000
NOTE_MAX_LENGTH = 5_000
NAME_MAX_LENGTH = 200  # harness, harness version, model, a skill or MCP server name or version
DECLARED_MAX_ITEMS = 100  # skills or MCP servers a session may declare
Goal = Annotated[str, StringConstraints(max_length=GOAL_MAX_LENGTH)]
Declared = Annotated[
    dict[
        Annotated[str, StringConstraints(max_length=NAME_MAX_LENGTH)],
        Annotated[str, StringConstraints(max_length=NAME_MAX_LENGTH)],
    ],
    Field(max_length=DECLARED_MAX_ITEMS),
]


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


# ---- structure input (tagged union) ------------------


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
    note: str | None = Field(  # why this step; recorded on the step, in no fingerprint
        default=None, max_length=NOTE_MAX_LENGTH
    )


class PlanSpec(Model):
    steps: list[StepSpec]
    correlation_id: str | None = None
    supersedes: str | None = None  # plan_id of an old plan, closed by this one
    investigation: str = Field(pattern=INVESTIGATION_SLUG_PATTERN)
    session_id: str | None = None


class ResolvedStep(Model):
    index: int
    task_id: str
    version: int
    target: str
    inputs: dict[str, Any]  # defaults filled in, structure summarised, refs kept symbolic
    fingerprint: str  # task fingerprint at propose time; approve and advance compare against it
    predicted: dict[str, Any] = Field(default_factory=dict)  # quantities, shapes, structure
    warnings: list[Issue] = Field(default_factory=list)
    transport: str | None = None  # transport type of the target's computer
    computer: dict[str, str] | None = None  # identity of the target's computer
    codes: dict[str, str] = Field(default_factory=dict)  # code role -> uuid of the loaded code
    options: dict[str, dict[str, Any]] = Field(default_factory=dict)  # role -> metadata options
    note: str | None = None  # the step's note, as the approver should read it


class ProposeResponse(Model):
    plan_id: str
    approve_url: str
    state: PlanState
    steps: list[ResolvedStep]
    structure: dict[str, Any] | None = None  # formula, natoms, cell
    policy: dict[str, Any] = Field(default_factory=dict)
    taskset_hash: str
    correlation_id: str
    investigation: str
    session_id: str | None = None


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
    structure_uuid: str | None = None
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
    plan_id: str | None = None  # None for investigation and session events
    investigation: str | None = None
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
    investigation: str
    formulas: list[str] = Field(default_factory=list)
    task_ids: list[str]
    correlation_id: str
    superseded_by: str | None = None


class WhatChanged(Model):
    """Events of one investigation after a `seq`, in the shape of `EventsResponse`."""

    investigation: str
    events: list[PlanEvent]
    next_after: int


class ReloadResponse(Model):
    """What the service has loaded after an operator-triggered reload."""

    loaded: list[str]  # task_id@version, sorted
    skipped: dict[str, str]  # entry point -> why its optional plugin is unavailable
    delisted: dict[str, str]  # entry point -> why it failed to load
    taskset_hash: str
    policy_problems: list[str]


class ApproveRequest(Model):
    """Body of `approve`. `approver_name` is free text until accounts exist (Phase 5)."""

    approver_name: ApproverName = DEFAULT_APPROVER_NAME


class ContinueRequest(Model):
    """Body of `continue_`. `approver_name` is recorded when the continue re-approves a step."""

    override_flags: list[str] | None = None
    approver_name: ApproverName = DEFAULT_APPROVER_NAME


class ApprovalRecord(Model):
    """Summary of one approval node. `steps` are the step indices it covers."""

    approval_uuid: str
    plan_id: str
    approved_by: str
    approved_via: str
    at: str
    steps: list[int]
    supersedes_approval: str | None = None


# ---- investigations and sessions ---------------------------------------------


class InvestigationSpec(Model):
    slug: str = Field(pattern=INVESTIGATION_SLUG_PATTERN)
    goal: Goal = ""
    session_id: str | None = None


class InvestigationUpdate(Model):
    goal: Goal | None = None
    status: InvestigationStatus | None = None
    session_id: str | None = None


class Investigation(Model):
    """An investigation, read from its Group. `status` is a cache for clients, not provenance:
    the record of what happened is the events, sessions and stamped processes."""

    slug: str
    uuid: str
    pk: int
    goal: str
    status: InvestigationStatus
    workspace: str
    created_by_session: str | None = None
    created: str


class SessionStart(Model):
    investigation: str
    harness: str = Field(max_length=NAME_MAX_LENGTH)
    harness_version: str = Field(default="", max_length=NAME_MAX_LENGTH)
    model: str = Field(default="", max_length=NAME_MAX_LENGTH)
    skills: Declared = Field(default_factory=dict)  # name -> version
    mcp: Declared = Field(default_factory=dict)  # name -> version
    goal: Goal | None = None


class Session(Model):
    session_id: str
    investigation: str
    harness: str
    harness_version: str
    model: str
    skills: dict[str, str]
    mcp: dict[str, str]
    goal: str | None
    started_at: str
    state: SessionState
    ended_at: str | None = None
    ended_by: Literal["client", "timeout"] | None = None
    last_seen: str | None = None
    transcript_uuid: str | None = None


class SessionEnd(Model):
    """Body of `session_end` (the session id is in the route). `transcript` is JSONL, one
    `{role, content, tool?}` per line, or plain text."""

    transcript: str | None = Field(default=None, max_length=TRANSCRIPT_MAX_LENGTH)


class Capabilities(Model):
    workspace: str
    policy_mode: Literal["locked", "open"]
    actions: list[str]
    approval: dict[str, str]  # transport type (or "*") -> rule ("plan" or "auto")
    limits: dict[str, Any] = Field(default_factory=dict)  # policy summary


class SearchTasksRequest(Model):
    query: str | None = None
    detail: TaskDetail = "summary"


class TaskInfo(Model):
    id: str
    version: int
    description: str
    usage: str | None = None  # omitted when detail='summary'; not part of the fingerprint
    examples: list[dict[str, Any]] | None = None  # StepSpec-shaped; same caveat
    fingerprint: str
    targets: list[str]
    unavailable: dict[str, str] = Field(default_factory=dict)  # target -> failed preflight reason
    input_schema: dict[str, Any] | None = None  # omitted when detail='summary'
    outputs: dict[str, str]  # port -> AiiDA valid_type name
