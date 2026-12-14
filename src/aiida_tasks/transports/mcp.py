"""MCP transport: the agent-facing tools over the API or a `TasksClient` (duck-typed).

Registers exactly the agent operations that name an MCP tool in `ops.py`. Approve, continue and
stop are never registered here. Targets the `mcp` 2.x SDK (`MCPServer`, formerly `FastMCP`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from typing import Annotated, Any, Literal, Protocol, TypeVar

import anyio.to_thread
import pydantic_core
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.request_state import RequestStateSecurity
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.exceptions import NoBackChannelError
from mcp_types import (
    CallToolResult,
    ElicitRequest,
    ElicitRequestFormParams,
    ElicitRequestURLParams,
    InputRequiredResult,
    TextContent,
)
from mcp_types.version import is_version_at_least
from pydantic import BaseModel, BeforeValidator, Field
from starlette.requests import Request
from starlette.responses import JSONResponse

from aiida_tasks.auth import OAuthVerifier, Tokens, identify
from aiida_tasks.guidance import render_guide
from aiida_tasks.models import (
    APPROVED_VIA_ELICITATION,
    CHAINS_DEFAULT_LIMIT,
    CHAINS_MAX_LIMIT,
    DEFAULT_APPROVER_NAME,
    EVENTS_DEFAULT_LIMIT,
    EVENTS_MAX_LIMIT,
    INVESTIGATION_SLUG_PATTERN,
    NOTE_MAX_LENGTH,
    TRANSCRIPT_MAX_LENGTH,
    Capabilities,
    ChainSummary,
    CheckResponse,
    Envelope,
    ErrorResponse,
    EventsResponse,
    Investigation,
    InvestigationSpec,
    InvestigationStatus,
    InvestigationUpdate,
    Issue,
    NodeDescriptor,
    PlanSpec,
    PlanState,
    ProposeResponse,
    Session,
    SessionStart,
    StepSpec,
    StepStatus,
    TaskDetail,
    TaskError,
    TaskInfo,
    ViewRef,
    WhatChanged,
)
from aiida_tasks.transports.mcp_apps import (
    PLOT_VIEWER_URI,
    STRUCTURE_VIEWER_URI,
    WORKFLOW_VIEWER_URI,
    build_apps,
    sign_view_url,
)
from aiida_tasks.transports.mcp_events import build_events_extension
from aiida_tasks.transports.mcp_tasks import build_tasks_extension

T = TypeVar("T")

log = logging.getLogger(__name__)

#: The most JSON text of a view or result that goes into the model's context. A bigger view
#: reaches the viewer through `structuredContent` and the text carries only its summary.
TEXT_LIMIT_BYTES = 8 * 1024
SUMMARY_LIMIT_BYTES = 2 * 1024
#: Views whose payload `get_result` hands to the result viewer for a node.
VIEWER_VIEWS = ("structure", "trajectory")

PLAN_ID_PATTERN = r"^plan_[0-9a-f]{12}$"
PlanId = Annotated[str, Field(pattern=PLAN_ID_PATTERN, description="e.g. plan_0a1b2c3d4e5f")]
URL_ELICITATION_VERSION = "2026-07-28"
ApprovalMode = Literal["elicitation", "url"]
RESERVED_APPROVER_NAMES = frozenset({"auto"})
APPROVER_NAME_MAX_LENGTH = 100
APPROVAL_INPUT = "approval"
REQUEST_STATE_TTL_S = 86400.0
REQUEST_STATE_KEY_LABEL = b"aiida-tasks-request-state-v1:"
VIEW_NAME_PATTERN = re.compile(r"[A-Za-z0-9_.\-]+")
# Plan states in which a person has approved the plan (it started, or ran and ended).
APPROVED_STATES = frozenset({"running", "paused", "finished", "failed"})
Slug = Annotated[
    str,
    Field(pattern=INVESTIGATION_SLUG_PATTERN, description="Investigation slug, e.g. cu-strain-1."),
]
SessionId = Annotated[str, Field(description="The session_id returned by session_start.")]
OptionalSessionId = Annotated[
    str | None,
    Field(description="Your session_id from session_start. Pass it on every call you can."),
]

# Declared as `str` rather than `str | None`: the SDK JSON-decodes a string argument whose
# annotation is not exactly `str`, which would turn a one-line JSONL transcript into a dict.
# An omitted or null transcript arrives as "".
TranscriptText = Annotated[
    str,
    BeforeValidator(lambda value: "" if value is None else value),
    Field(max_length=TRANSCRIPT_MAX_LENGTH, description="Transcript text: JSONL or text."),
]

INPUTS_HELP = (
    "Task inputs, as listed by search_tasks(detail='full'). A structure input takes exactly one "
    'of: {"mp_id": "mp-13"} (Materials Project ID), {"cif": "<CIF text>"}, or {"uuid": '
    '"<existing StructureData node>"}. To use an output of an earlier step in this plan, pass '
    '{"step": <0-based index of that step>, "output": "<output port name>"}, for example '
    '{"step": 0, "output": "traj_output"}. Do not invent values the task does not list.'
)


_VIEW_URL_FIELD = Field(
    default=None, description="Signed, expiring link to a page that shows this, to open in a tab."
)


class ViewRefReply(ViewRef):
    view_url: str | None = _VIEW_URL_FIELD


class EnvelopeReply(Envelope):
    """An envelope with the signed links of its page, its views and its output nodes."""

    view_url: str | None = _VIEW_URL_FIELD
    output_view_urls: dict[str, str] = Field(
        default_factory=dict, description="Output port to the signed link of that node's page."
    )
    views: list[ViewRefReply] = Field(default_factory=list)


class StepStatusReply(StepStatus):
    view_url: str | None = _VIEW_URL_FIELD
    structure_view_url: str | None = _VIEW_URL_FIELD
    envelope: EnvelopeReply | None = None


class CheckReply(CheckResponse):
    """`check` with the optional `view_url` of the plan's standalone page and of its steps."""

    view_url: str | None = Field(
        default=None, description="Signed, expiring link to a page that shows this plan."
    )
    steps: list[StepStatusReply]


class ProposalReply(ProposeResponse):
    """`get_proposal` with the optional `view_url` of the plan's standalone page."""

    view_url: str | None = Field(
        default=None, description="Signed, expiring link to a page that shows this plan."
    )


class ProposeStep(StepSpec):
    task_id: str = Field(description="Task ID from search_tasks, e.g. 'mlip.md.v1'.")
    version: int = Field(
        description="Task version from search_tasks. Required: a plan always names the exact "
        "version, and approval refuses a step whose task has changed since the proposal."
    )
    inputs: dict[str, Any] = Field(default_factory=dict, description=INPUTS_HELP)
    target: str | None = Field(
        default=None,
        description="Target name from search_tasks' targets. Omit for the task's default target.",
    )
    note: str | None = Field(
        default=None,
        max_length=NOTE_MAX_LENGTH,
        description=(
            "Why this step is run and why its inputs are set as they are, in a sentence or two. "
            "Always give one: it is stored on the step's process."
        ),
    )


class ProposePlan(PlanSpec):
    steps: list[ProposeStep] = Field(
        min_length=1,
        description=(
            "Ordered steps. Each step runs after the previous one finished and its flags "
            "passed. A step may reference an earlier step's output with {step, output}."
        ),
    )
    investigation: str = Field(
        pattern=INVESTIGATION_SLUG_PATTERN,
        description="Slug of an existing investigation that this plan belongs to.",
    )
    session_id: str | None = Field(
        default=None,
        description="Your session_id from session_start, an open session of this investigation.",
    )
    correlation_id: str | None = Field(
        default=None, description="Caller's own label for this run, echoed back in every reply."
    )
    supersedes: str | None = Field(
        default=None, description="plan_id of an earlier plan that this plan replaces."
    )


class TasksBackend(Protocol):
    """The methods the MCP tools call. Implemented by `AiidaTasks` and `TasksClient`."""

    def search_tasks(
        self, query: str | None = None, detail: TaskDetail = "summary"
    ) -> list[TaskInfo]: ...

    def propose_run(self, plan: PlanSpec) -> ProposeResponse: ...

    def check(self, plan_id: str) -> CheckResponse: ...

    def get_proposal(self, plan_id: str, include_cifs: bool = False) -> ProposeResponse: ...

    def plan_events(
        self, plan_id: str, after: int = 0, limit: int = EVENTS_DEFAULT_LIMIT
    ) -> EventsResponse: ...

    def events(self, after: int = 0, limit: int = EVENTS_DEFAULT_LIMIT) -> EventsResponse: ...

    def list_chains(
        self,
        states: Sequence[str] | None = None,
        task_id: str | None = None,
        since: str | None = None,
        active: bool = False,
        investigation: str | None = None,
        element: str | None = None,
        query: str | None = None,
        limit: int = CHAINS_DEFAULT_LIMIT,
    ) -> list[ChainSummary]: ...

    def get_result(self, uuid: str) -> Envelope | NodeDescriptor: ...

    def get_view(
        self, uuid: str, name: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]: ...

    def capabilities(self) -> Capabilities: ...

    def create_investigation(self, spec: InvestigationSpec) -> Investigation: ...

    def list_investigations(self) -> list[Investigation]: ...

    def get_investigation(self, slug: str) -> Investigation: ...

    def update_investigation(self, slug: str, update: InvestigationUpdate) -> Investigation: ...

    def session_start(self, start: SessionStart) -> Session: ...

    def session_end(self, session_id: str, transcript: str | None = None) -> Session: ...

    def what_changed(
        self,
        investigation: str,
        after_seq: int = 0,
        limit: int = EVENTS_DEFAULT_LIMIT,
        session_id: str | None = None,
    ) -> WhatChanged: ...


SEARCH_DESCRIPTION = (
    "List the available computational tasks. Defaults to detail='summary' (id, version, "
    "description, targets, unavailable, outputs) to keep the catalogue compact. Pass "
    "detail='full' (ideally with query naming a task) to read input_schema, usage and examples "
    "before proposing a plan. Optional query filters by text in the task ID or description. A "
    "task marked unavailable for a target cannot run there yet."
)

LINK_RULE = (
    "Always write an approve_url or view_url as a clickable Markdown link, for example "
    "[Open approval page](url) or [Open interactive viewer](url), never inside backticks or "
    "inline code."
)
VIEWER_RULE = (
    "To display a StructureData or TrajectoryData inline in the 3D viewer call get_result on "
    "it; use get_view for plots (series) or standalone links."
)
_PROPOSE_COMMON = (
    "Validate a plan and store it for approval. Nothing is submitted and no calculation runs "
    "until a person approves it. The plan names an existing investigation and, with it, your "
    "session_id. Every step names its task_id and exact version and carries a note saying why. "
    "The usage and examples of each task come from search_tasks(detail='full'). The reply "
    "contains plan_id and a list of resolved steps with predicted outputs and warnings. "
)
_PROPOSE_INPUTS = (
    "If the reply is an error, its errors list says what to change in the inputs; fix them and "
    "propose again. Inputs: see the plan schema for the structure forms ({mp_id}, {cif} or "
    '{uuid}) and for chaining with {"step": i, "output": "port"}.'
)
PROPOSE_DESCRIPTION_URL = (
    _PROPOSE_COMMON
    + "The reply also has approve_url. Show the approve_url to the user and tell them a person "
    "must open it and approve the plan. Do not treat the plan as running. " + LINK_RULE + " "
    + _PROPOSE_INPUTS
)
PROPOSE_DESCRIPTION_ELICITATION = (
    _PROPOSE_COMMON
    + "propose_run asks the user directly, through an inline confirmation form that shows the "
    "plan. When the reply has approved: true, the person confirmed and the plan is already "
    "approved and running: follow it with what_changed or check, and do not ask the user to "
    "open approve_url. Only when the reply's state is still awaiting_approval (the user "
    "declined, or the client cannot show the form) is the plan not running: then show the "
    "approve_url in the reply to the user and tell them a person must open it and approve the "
    "plan. " + LINK_RULE + " " + _PROPOSE_INPUTS
)

_INSTRUCTIONS_START = (
    "Plan and run AiiDA computational chains. Workflow: capabilities, then "
    "create_investigation (or get_investigation) and session_start, then search_tasks, "
    "propose_run with the investigation, your session_id and a note for every step "
    "saying why it is run"
)
_INSTRUCTIONS_END = (
    " Use what_changed (or events, check) to follow progress, get_result to "
    "read results, and cite every value with its [[aiida:<uuid>]] cite string. A view "
    "from get_view is for display and is not citable. " + VIEWER_RULE + " " + LINK_RULE + " "
    "At the end call session_end with your transcript. The aiida_tasks_guide prompt has the "
    "full guidance, including the task catalogue and what to do when a plan pauses."
)
INSTRUCTIONS_URL = (
    _INSTRUCTIONS_START
    + ", then show the approve_url to the user. A person approves; you never can."
    + _INSTRUCTIONS_END
)
INSTRUCTIONS_ELICITATION = (
    _INSTRUCTIONS_START
    + ". propose_run asks the user directly with an inline confirmation form. When it returns "
    "approved: true the plan is already approved and running: follow it with what_changed or "
    "check and do not ask the user to open approve_url. Only if the returned state is still "
    "awaiting_approval (the user declined, or the client cannot show the form) show the "
    "approve_url to the user: a person approves; you never can." + _INSTRUCTIONS_END
)

APPROVE_FROM_APP_DESCRIPTION = (
    "Approve a plan from the workflow viewer. Only the viewer's approval form calls it, after a "
    "person typed the confirmation; it is not for the model."
)

CHECK_DESCRIPTION = (
    "Return the status of a plan: its state, each step's state, input structure_uuid (set after "
    "approval, and for chained steps after the upstream step finishes), process_uuid, and the "
    "envelope (including outputs: port -> node uuid) of each finished step. Pass a structure_uuid "
    "or output node uuid directly to get_result to inspect or render it in the 3D viewer. Check "
    "only reads: the service moves plans on by itself, about every 30 seconds, so a step that "
    "just finished may still show as waiting for the next one. Use what_changed or events to see "
    "what changed. next_actions says what to do now for this state and pause, and it is the "
    "guidance to follow; the usage and examples of each task come from "
    "search_tasks(detail='full'). Quote every value from an envelope with its cite string, which "
    "carries the node's [[aiida:<uuid>]] link (for example 'mlip.md.v1 [[aiida:<uuid>]] "
    "(pk=1234)')."
)

GET_PROPOSAL_DESCRIPTION = (
    "Return the stored proposal of a plan: its resolved steps, predicted outputs, warnings and "
    "approve_url. Inline CIF text in step inputs is replaced by a compact summary by default; "
    "pass include_cifs=true to include raw CIF text. It reads only. Use it to show a person what "
    "they are asked to approve."
)

EVENTS_DESCRIPTION = (
    "Read the event log in seq order, a page at a time, across all plans. Each event has seq, "
    "plan_id, kind, at and detail. Pass the next_after of a reply as after to read the events "
    "that follow it; an empty page means you are up to date. A state_changed event says what "
    "moved a plan (from, to, the steps that changed, delayed, pause_code). Use the events tool "
    "to follow progress without polling check."
)

PLAN_EVENTS_DESCRIPTION = (
    "The same event log as events, for one plan only. Page with after and next_after as there."
)

LIST_CHAINS_DESCRIPTION = (
    "List past and current plans, newest first, including each plan's investigation and "
    "structure formulas. Filter by states (any of the plan states), task_id (plans containing "
    "that task), investigation (exact investigation slug), element (chemical element symbol in "
    "any structure formula resolved at propose time, e.g. 'Au' or 'Pb'), query "
    "(case-insensitive substring in plan_id, investigation, correlation_id, formulas, task_ids or "
    "step notes), since (ISO 8601 timestamp, plans created at or after it), active=true (only "
    "awaiting_approval, running or paused), and limit."
)

GET_RESULT_DESCRIPTION = (
    "Fetch one result by its AiiDA node or process UUID. A task process gives its envelope "
    "(headline values, flags, outputs, warnings: quote values with their cite string). "
    "The envelope's views list the named views of the result; read one with get_view. A view is "
    "for display: do not cite it, cite a stored output node by its uuid. Any other "
    "node gives a small descriptor (type, producer, array shapes, views); it never gives arrays. "
    "For a StructureData or TrajectoryData this call draws the structure or trajectory in the "
    "3D viewer at once: call it to show one. " + LINK_RULE
)

GET_VIEW_DESCRIPTION = (
    "Read one view of a result: a read-only, plot-ready or tabular rendering. Name it as listed "
    "in the result's views, and pass params as listed in that view's params_schema (scalar "
    "values only). The view is data for you to report, not a plan or a submission. It is "
    "computed on request and not stored: a value read from a view is not citable. Use it for "
    "plots (series; EXAFS series supports format='vega-lite', and the default format='series' "
    "also plots interactively in the viewer) and for the view_url, a link to open the view in "
    "its own tab; to show a StructureData or TrajectoryData in the 3D viewer call get_result "
    "instead. " + LINK_RULE
)

CAPABILITIES_DESCRIPTION = (
    "Read what this deployment lets you do: the workspace, the policy mode (set by the "
    "operator; you cannot change it), the action kinds you may take, the approval rule per "
    "transport ('plan' means a person approves the plan first) and the policy limits. Call it "
    "first."
)

CREATE_INVESTIGATION_DESCRIPTION = (
    "Create an investigation: the named, persistent record that groups your sessions, plans and "
    "results around one goal. Every plan belongs to one. The slug is lowercase letters, digits, "
    "'.', '_' or '-'. An existing slug is an error: use get_investigation to see it."
)

LIST_INVESTIGATIONS_DESCRIPTION = "List the investigations, oldest first, with goal and status."

GET_INVESTIGATION_DESCRIPTION = "Read one investigation by slug: goal, status and creation."

UPDATE_INVESTIGATION_DESCRIPTION = (
    "Change an investigation's goal and/or status (active, paused, done). The status is a "
    "label for people and agents to read, not a record of what happened; events are."
)

SESSION_START_DESCRIPTION = (
    "Start a session in an existing investigation and get its session_id. Declare your harness, "
    "model, and the versions of the skills and MCP tools you use. Pass the session_id on every "
    "later call. A session ends with session_end, or by itself after it has been idle too long."
)

SESSION_END_DESCRIPTION = (
    "End a session. Optionally upload your transcript: JSONL with one {role, content, tool?} "
    "per line, or plain text. Long tool output is shortened and known secrets are removed "
    "before it is stored. An ended session cannot be used again. A session closed by the idle "
    "timeout can still receive its transcript, once, through this call."
)

WHAT_CHANGED_DESCRIPTION = (
    "Read every event of one investigation after a cursor, in order: plan events and "
    "investigation and session events. Pass the next_after of a reply as after_seq to read what "
    "follows; an empty page means you are up to date. Use it to poll an investigation, and pass "
    "your session_id: polling with it keeps your session from being closed as idle."
)


def build_mcp(
    backend: TasksBackend,
    approve_base_url: str | None = None,
    approval_mode: ApprovalMode = "elicitation",
    request_state_key: bytes | None = None,
    view_secret: bytes | None = None,
) -> MCPServer:
    """Build the MCP server with the agent tools over `backend`. `approve_base_url` is where an
    approval link of an `events/poll` event or a refused `tasks/cancel` points.

    `request_state_key` (at least 32 bytes) seals the `requestState` of a pending approval so that
    any server built with the same key accepts it, which survives a restart. Without it the key is
    random per process. The state lasts 24 hours either way.

    `approval_mode` is how `propose_run` asks a person to approve a plan. `elicitation` shows the
    plan in a form-mode elicitation and approves it (as `approved_via="elicitation"`) when the
    person types the confirmation; it needs a backend with `approve` that the caller may use.
    `url` sends the person to the approval page and never approves from MCP.

    With `approve_base_url` and `view_secret` the results of `propose_run`, `check`,
    `get_proposal`, `get_result` and `get_view` carry a `view_url`: a signed, expiring link to the
    standalone page of the HTTP transport (`/ui/*`) that shows what the viewer app shows."""
    apps = build_apps()

    def view_url(path: str, query: Mapping[str, str] | None = None) -> str | None:
        if not approve_base_url or view_secret is None:
            return None
        return sign_view_url(approve_base_url, path, view_secret, query=query)

    def with_view_url(structured: dict[str, Any], url: str | None) -> dict[str, Any]:
        return structured if url is None else {**structured, "view_url": url}

    def with_node_links(node: dict[str, Any]) -> dict[str, Any]:
        """`node`, an envelope or a node descriptor, with the signed link of its page, of each of
        its views (`views[].view_url`) and of each output node (`output_view_urls`)."""
        uuid = node.get("uuid")
        if not isinstance(uuid, str):
            return node
        linked = with_view_url(node, view_url(f"/ui/results/{uuid}"))
        if node.get("views"):
            linked["views"] = [
                with_view_url(
                    ref,
                    view_url(f"/ui/views/{uuid}/{ref['name']}")
                    if VIEW_NAME_PATTERN.fullmatch(ref["name"])
                    else None,
                )
                for ref in node["views"]
            ]
        outputs = {
            port: url
            for port, out_uuid in (node.get("outputs") or {}).items()
            if (url := view_url(f"/ui/results/{out_uuid}")) is not None
        }
        if outputs:
            linked["output_view_urls"] = outputs
        return linked

    def with_step_links(checked: dict[str, Any]) -> dict[str, Any]:
        steps = []
        for step in checked.get("steps", []):
            uuid = step.get("process_uuid")
            if isinstance(uuid, str):
                step = with_view_url(step, view_url(f"/ui/results/{uuid}"))
            struct_uuid = step.get("structure_uuid")
            if isinstance(struct_uuid, str):
                struct_url = view_url(f"/ui/results/{struct_uuid}")
                if struct_url is not None:
                    step = {**step, "structure_view_url": struct_url}
            if isinstance(step.get("envelope"), dict):
                step = {**step, "envelope": with_node_links(step["envelope"])}
            steps.append(step)
        return {**checked, "steps": steps}

    @apps.tool(resource_uri=PLOT_VIEWER_URI, name="get_view", description=GET_VIEW_DESCRIPTION)
    def get_view(
        uuid: Annotated[str, Field(description="AiiDA node or process UUID of the result.")],
        name: Annotated[str, Field(description="View name, from the result's views list.")],
        params: Annotated[
            dict[str, Any] | None,
            Field(description="View parameters, as listed in its params_schema."),
        ] = None,
    ) -> CallToolResult:
        view = _guard(lambda: backend.get_view(uuid, name, params))
        query = _view_query(params)
        url = view_url(f"/ui/views/{uuid}/{name}", query) if query is not None else None
        return _bounded_result(
            with_view_url(view, url if VIEW_NAME_PATTERN.fullmatch(name) else None)
        )

    @apps.tool(resource_uri=WORKFLOW_VIEWER_URI, name="check", description=CHECK_DESCRIPTION)
    def check(plan_id: PlanId) -> Annotated[CallToolResult, CheckReply]:
        checked = _guard(lambda: backend.check(plan_id)).model_dump(mode="json")
        checked = with_step_links(checked)
        return _result(with_view_url(checked, view_url(f"/ui/plans/{plan_id}")))

    @apps.tool(
        resource_uri=WORKFLOW_VIEWER_URI,
        name="get_proposal",
        description=GET_PROPOSAL_DESCRIPTION,
    )
    def get_proposal(
        plan_id: PlanId,
        include_cifs: Annotated[
            bool,
            Field(description="True: include raw inline CIF text in step inputs (default false)."),
        ] = False,
    ) -> Annotated[CallToolResult, ProposalReply]:
        proposal = _guard(
            lambda: backend.get_proposal(plan_id, include_cifs=include_cifs)
        ).model_dump(mode="json")
        url = view_url(f"/ui/plans/{plan_id}", {"kind": "proposal"})
        return _result(with_view_url(proposal, url))

    @apps.tool(
        resource_uri=STRUCTURE_VIEWER_URI, name="get_result", description=GET_RESULT_DESCRIPTION
    )
    def get_result(
        uuid: Annotated[str, Field(description="AiiDA node or process UUID.")],
    ) -> CallToolResult:
        result = _guard(lambda: backend.get_result(uuid).model_dump(mode="json"))
        return _with_viewer_payload(backend, uuid, with_node_links(result))

    propose_description = (
        PROPOSE_DESCRIPTION_ELICITATION
        if approval_mode == "elicitation"
        else PROPOSE_DESCRIPTION_URL
    )

    @apps.tool(
        resource_uri=WORKFLOW_VIEWER_URI, name="propose_run", description=propose_description
    )
    async def propose_run(plan: ProposePlan, ctx: Context) -> CallToolResult | InputRequiredResult:
        outcome = await _propose_run(plan, ctx)
        if isinstance(outcome, CallToolResult) and isinstance(outcome.structured_content, dict):
            plan_id = outcome.structured_content.get("plan_id")
            url = view_url(f"/ui/plans/{plan_id}") if isinstance(plan_id, str) else None
            if url is not None:
                return _result(with_view_url(outcome.structured_content, url))
        return outcome

    async def _propose_run(plan: ProposePlan, ctx: Context) -> CallToolResult | InputRequiredResult:
        if ctx.request_state is not None:
            return _approval_outcome(backend, ctx)
        spec = PlanSpec.model_validate(plan.model_dump())
        proposal = _guard(lambda: backend.propose_run(spec))
        asks = "none"
        can_approve = approval_mode == "elicitation" and hasattr(backend, "approve")
        if proposal.state == "awaiting_approval":
            if can_approve and _client_supports_form(ctx):
                asks = "form"
            elif can_approve and _client_supports_legacy_form(ctx):
                asks = "legacy_form"
            elif approval_mode == "url" and _client_opens_urls(ctx):
                asks = "url"
        log.info(
            "propose_run: plan_id=%s state=%s protocol_version=%s approval_mode=%s elicit=%s",
            proposal.plan_id,
            proposal.state,
            ctx.protocol_version,
            approval_mode,
            asks,
        )
        if asks == "legacy_form":
            return await _legacy_approval(backend, ctx, proposal)
        if asks == "form":
            params: ElicitRequestFormParams | ElicitRequestURLParams = _form_params(proposal)
        elif asks == "url":
            params = ElicitRequestURLParams(
                message=(
                    f"Plan {proposal.plan_id} ({len(proposal.steps)} step(s)) needs a "
                    "person's approval before any compute runs. Open the approval page, "
                    "review the plan and approve it."
                ),
                url=proposal.approve_url,
            )
        else:
            return _result(proposal.model_dump(mode="json"))
        return InputRequiredResult(
            input_requests={APPROVAL_INPUT: ElicitRequest(params=params)},
            request_state=json.dumps(
                {"plan_id": proposal.plan_id, "mode": "form" if asks == "form" else "url"}
            ),
        )

    if approval_mode == "elicitation" and hasattr(backend, "approve"):

        @apps.tool(
            resource_uri=WORKFLOW_VIEWER_URI,
            visibility=["app"],
            name="approve_from_app",
            description=APPROVE_FROM_APP_DESCRIPTION,
        )
        async def approve_from_app(
            plan_id: PlanId, confirm: str, approver_name: str = ""
        ) -> CallToolResult:
            typed = confirm.strip()
            if typed.lower() != "approve" and typed != plan_id:
                raise ToolError('type "approve" or the plan_id to confirm the approval')
            name = approver_name.strip()[:APPROVER_NAME_MAX_LENGTH]
            if name.lower() in RESERVED_APPROVER_NAMES:
                raise ToolError(f"the approver name {name!r} is reserved: choose another")
            name = name or DEFAULT_APPROVER_NAME
            await anyio.to_thread.run_sync(
                lambda: _guard(
                    lambda: backend.approve(  # type: ignore[attr-defined]
                        plan_id, approver_name=name, approved_via=APPROVED_VIA_ELICITATION
                    )
                )
            )
            check = await anyio.to_thread.run_sync(lambda: _guard(lambda: backend.check(plan_id)))
            return _result(check.model_dump(mode="json"))

    server = MCPServer(
        name="aiida-tasks",
        extensions=[
            apps,
            build_events_extension(backend, approve_base_url),
            build_tasks_extension(backend, approve_base_url),
        ],
        instructions=(
            INSTRUCTIONS_ELICITATION if approval_mode == "elicitation" else INSTRUCTIONS_URL
        ),
        request_state_security=_request_state_security(request_state_key),
    )

    @server.prompt(
        name="aiida_tasks_guide",
        description=(
            "The aiida-tasks lifecycle, what to do next for each plan state and pause, and the "
            "current task catalogue with each task's usage and examples."
        ),
    )
    def aiida_tasks_guide() -> str:
        return render_guide(_guard(lambda: backend.search_tasks(None, detail="full")))

    @server.tool(name="search_tasks", description=SEARCH_DESCRIPTION)
    def search_tasks(
        query: Annotated[
            str | None, Field(description="Optional text to match in task IDs or descriptions.")
        ] = None,
        detail: Annotated[
            TaskDetail,
            Field(
                description=(
                    "'summary' (default) omits input_schema, usage and examples; 'full' includes "
                    "them."
                )
            ),
        ] = "summary",
    ) -> list[TaskInfo]:
        return _guard(lambda: backend.search_tasks(query, detail=detail))

    @server.tool(name="plan_events", description=PLAN_EVENTS_DESCRIPTION)
    def plan_events(
        plan_id: PlanId,
        after: Annotated[int, Field(ge=0, description="Read events with seq above this.")] = 0,
        limit: Annotated[
            int, Field(ge=1, le=EVENTS_MAX_LIMIT, description="Most events to return.")
        ] = EVENTS_DEFAULT_LIMIT,
    ) -> EventsResponse:
        return _guard(lambda: backend.plan_events(plan_id, after=after, limit=limit))

    @server.tool(name="events", description=EVENTS_DESCRIPTION)
    def events(
        after: Annotated[int, Field(ge=0, description="Read events with seq above this.")] = 0,
        limit: Annotated[
            int, Field(ge=1, le=EVENTS_MAX_LIMIT, description="Most events to return.")
        ] = EVENTS_DEFAULT_LIMIT,
    ) -> EventsResponse:
        return _guard(lambda: backend.events(after=after, limit=limit))

    @server.tool(name="list_chains", description=LIST_CHAINS_DESCRIPTION)
    def list_chains(
        states: Annotated[
            list[PlanState] | None, Field(description="Only plans in these states.")
        ] = None,
        task_id: Annotated[
            str | None, Field(description="Only plans that include this task ID.")
        ] = None,
        since: Annotated[
            str | None, Field(description="ISO 8601 timestamp; plans created at or after it.")
        ] = None,
        active: Annotated[
            bool, Field(description="True: only plans awaiting approval, running or paused.")
        ] = False,
        investigation: Annotated[
            str | None, Field(description="Only plans belonging to this investigation slug.")
        ] = None,
        element: Annotated[
            str | None,
            Field(description="Only plans whose structure formula contains this element, e.g. Au."),
        ] = None,
        query: Annotated[
            str | None,
            Field(
                description=(
                    "Case-insensitive substring matched against plan_id, investigation, "
                    "correlation_id, formulas, task_ids and step notes."
                )
            ),
        ] = None,
        limit: Annotated[
            int, Field(ge=1, le=CHAINS_MAX_LIMIT, description="Most plans to return.")
        ] = CHAINS_DEFAULT_LIMIT,
    ) -> list[ChainSummary]:
        return _guard(
            lambda: backend.list_chains(
                states=list(states) if states else None,
                task_id=task_id,
                since=since,
                active=active,
                investigation=investigation,
                element=element,
                query=query,
                limit=limit,
            )
        )

    @server.tool(name="capabilities", description=CAPABILITIES_DESCRIPTION)
    def capabilities() -> Capabilities:
        return _guard(backend.capabilities)

    @server.tool(name="create_investigation", description=CREATE_INVESTIGATION_DESCRIPTION)
    def create_investigation(
        slug: Slug,
        goal: Annotated[str, Field(description="What this investigation is for.")] = "",
        session_id: OptionalSessionId = None,
    ) -> Investigation:
        spec = InvestigationSpec(slug=slug, goal=goal, session_id=session_id)
        return _guard(lambda: backend.create_investigation(spec))

    @server.tool(name="list_investigations", description=LIST_INVESTIGATIONS_DESCRIPTION)
    def list_investigations() -> list[Investigation]:
        return _guard(backend.list_investigations)

    @server.tool(name="get_investigation", description=GET_INVESTIGATION_DESCRIPTION)
    def get_investigation(slug: Slug) -> Investigation:
        return _guard(lambda: backend.get_investigation(slug))

    @server.tool(name="update_investigation", description=UPDATE_INVESTIGATION_DESCRIPTION)
    def update_investigation(
        slug: Slug,
        goal: Annotated[str | None, Field(description="New goal; omit to keep it.")] = None,
        status: Annotated[
            InvestigationStatus | None, Field(description="New status; omit to keep it.")
        ] = None,
        session_id: OptionalSessionId = None,
    ) -> Investigation:
        update = InvestigationUpdate(goal=goal, status=status, session_id=session_id)
        return _guard(lambda: backend.update_investigation(slug, update))

    @server.tool(name="session_start", description=SESSION_START_DESCRIPTION)
    def session_start(
        investigation: Slug,
        harness: Annotated[str, Field(description="The agent harness, e.g. 'opencode'.")],
        harness_version: Annotated[str, Field(description="Harness version.")] = "",
        model: Annotated[str, Field(description="Model name or id.")] = "",
        skills: Annotated[
            dict[str, str] | None, Field(description="Skills in use: name to version.")
        ] = None,
        mcp: Annotated[
            dict[str, str] | None, Field(description="MCP servers in use: name to version.")
        ] = None,
        goal: Annotated[str | None, Field(description="What this session is for.")] = None,
    ) -> Session:
        start = SessionStart(
            investigation=investigation,
            harness=harness,
            harness_version=harness_version,
            model=model,
            skills=skills or {},
            mcp=mcp or {},
            goal=goal,
        )
        return _guard(lambda: backend.session_start(start))

    @server.tool(name="session_end", description=SESSION_END_DESCRIPTION)
    def session_end(
        session_id: SessionId,
        transcript: TranscriptText = "",
    ) -> Session:
        return _guard(lambda: backend.session_end(session_id, transcript or None))

    @server.tool(name="what_changed", description=WHAT_CHANGED_DESCRIPTION)
    def what_changed(
        investigation: Slug,
        after_seq: Annotated[int, Field(ge=0, description="Read events with seq above this.")] = 0,
        limit: Annotated[
            int, Field(ge=1, le=EVENTS_MAX_LIMIT, description="Most events to return.")
        ] = EVENTS_DEFAULT_LIMIT,
        session_id: OptionalSessionId = None,
    ) -> WhatChanged:
        return _guard(
            lambda: backend.what_changed(investigation, after_seq, limit, session_id=session_id)
        )

    return server


def _view_query(params: Mapping[str, Any] | None) -> dict[str, str] | None:
    """View parameters as URL query values, or None when one is not a scalar (no page link)."""
    query: dict[str, str] = {}
    for key, value in (params or {}).items():
        if value is None:
            continue
        if isinstance(value, bool):
            query[key] = "true" if value else "false"
        elif isinstance(value, str | int | float):
            query[key] = str(value)
        else:
            return None
    return query


def _is_modern(ctx: Context) -> bool:
    return ctx.protocol_version is not None and is_version_at_least(
        ctx.protocol_version, URL_ELICITATION_VERSION
    )


def _declares_form(ctx: Context) -> bool:
    """True when the client declared form elicitation (or an empty `elicitation` capability,
    which means form mode)."""
    capabilities = ctx.client_capabilities
    if capabilities is None or capabilities.elicitation is None:
        return False
    elicitation = capabilities.elicitation
    return elicitation.form is not None or elicitation.url is None


def _client_supports_form(ctx: Context) -> bool:
    """True when the call is on 2026-07-28 or later and the client declared form elicitation."""
    return _is_modern(ctx) and _declares_form(ctx)


def _client_supports_legacy_form(ctx: Context) -> bool:
    """True when the call is on a handshake-era version and the client declared form elicitation,
    which the server asks for over the request's back-channel."""
    return ctx.protocol_version is not None and not _is_modern(ctx) and _declares_form(ctx)


def _client_opens_urls(ctx: Context) -> bool:
    """True when the call is on 2026-07-28 or later and the client declared URL elicitation."""
    capabilities = ctx.client_capabilities
    return (
        ctx.protocol_version is not None
        and is_version_at_least(ctx.protocol_version, URL_ELICITATION_VERSION)
        and capabilities is not None
        and capabilities.elicitation is not None
        and capabilities.elicitation.url is not None
    )


def _result(structured: dict[str, Any]) -> CallToolResult:
    text = pydantic_core.to_json(structured, indent=2).decode()
    return CallToolResult(content=[TextContent(text=text)], structured_content=structured)


def _json_bytes(value: Any) -> int:
    return len(pydantic_core.to_json(value))


def _outline(value: Any) -> Any:
    """A value reduced to its kind and size, so a payload's text never carries its data."""
    if isinstance(value, list | tuple):
        return f"list of {len(value)}"
    if isinstance(value, dict):
        return f"object with {len(value)} keys"
    if isinstance(value, str) and len(value) > 80:
        return f"string of {len(value)} characters"
    return value


def _bounded_result(payload: dict[str, Any]) -> CallToolResult:
    """The payload as `structuredContent`, for the host's viewer. The text, which a model reads,
    is the whole payload when it is small, else the payload's `summary` and the outline of its
    keys."""
    text = pydantic_core.to_json(payload, indent=2)
    if len(text) <= TEXT_LIMIT_BYTES:
        return CallToolResult(content=[TextContent(text=text.decode())], structured_content=payload)
    summary = payload.get("summary")
    outline = {
        "summary": summary if _json_bytes(summary) <= SUMMARY_LIMIT_BYTES else None,
        **({"view_url": payload["view_url"]} if "view_url" in payload else {}),
        "outline": {
            key: _outline(value)
            for key, value in payload.items()
            if key not in ("summary", "view_url")
        },
        "note": (
            "The full view went to the viewer, not into this text. Report from the summary, and "
            "cite stored nodes by their uuid."
        ),
    }
    return CallToolResult(
        content=[TextContent(text=pydantic_core.to_json(outline, indent=2).decode())],
        structured_content=payload,
    )


def _with_viewer_payload(
    backend: TasksBackend, uuid: str, result: dict[str, Any]
) -> CallToolResult:
    """`result` for the model as text, and for the result viewer with the node's atoms added to
    `structuredContent` when the node has such a view. A view too large to draw adds its notice to
    the text and its `too_large` flag and `download_url` to the viewer."""
    text = TextContent(text=pydantic_core.to_json(result, indent=2).decode())
    name = next(
        (ref["name"] for ref in result.get("views", []) if ref["name"] in VIEWER_VIEWS), None
    )
    if name is None:
        return CallToolResult(content=[text], structured_content=result)
    try:
        payload = backend.get_view(uuid, name, None)
    except TaskError:
        return CallToolResult(content=[text], structured_content=result)
    drawn = {key: value for key, value in payload.items() if key != "summary"}
    if payload.get("too_large"):
        said = pydantic_core.to_json({**result, "notice": payload["notice"]}, indent=2).decode()
        text = TextContent(text=said)
    return CallToolResult(content=[text], structured_content={**result, **drawn})


class ApprovalForm(BaseModel):
    """The typed-confirmation form of a back-channel elicitation (handshake-era clients)."""

    confirm: str = Field(
        title="Confirmation",
        description='Type "approve" or the plan_id to run this plan.',
    )
    approver_name: str = Field(
        default="",
        title="Your name (optional)",
        description="Recorded as approved_by in AiiDA provenance.",
    )


def _approval_message(proposal: ProposeResponse) -> str:
    """A summary of the plan and the instruction to type `approve` or the plan_id."""
    lines = [f"Plan {proposal.plan_id} ({len(proposal.steps)} step(s)) is ready for approval:"]
    for step in proposal.steps:
        line = f"- step {step.index}: {step.task_id} on {step.target}"
        if step.transport:
            line += f" ({step.transport})"
        if step.note:
            line += f" \u2014 {step.note}"
        quantities = step.predicted.get("quantities", {})
        if quantities:
            line += "; predicted " + ", ".join(f"{k}={v:g}" for k, v in sorted(quantities.items()))
        if step.warnings:
            line += f"; {len(step.warnings)} warning(s)"
        lines.append(line)
    lines.append(f'Type "approve" or "{proposal.plan_id}" below to confirm and start this run.')
    return "\n".join(lines)


def _form_params(proposal: ProposeResponse) -> ElicitRequestFormParams:
    """The typed-confirmation form: a summary of the plan and a field to type `approve` or the
    plan_id into. The optional name defaults to "" so a client never holds a null for it."""
    return ElicitRequestFormParams(
        message=_approval_message(proposal),
        requested_schema={
            "type": "object",
            "properties": {
                "confirm": {
                    "type": "string",
                    "title": "Confirmation",
                    "description": f'Type "approve" or "{proposal.plan_id}" to run this plan.',
                },
                "approver_name": {
                    "type": "string",
                    "title": "Your name (optional)",
                    "description": "Recorded as approved_by in AiiDA provenance.",
                    "default": "",
                },
            },
            "required": ["confirm"],
        },
    )


async def _legacy_approval(
    backend: TasksBackend, ctx: Context, proposal: ProposeResponse
) -> CallToolResult:
    """Approve through a back-channel form elicitation, for a handshake-era (2025-11-25) client.
    A client that cannot be asked gets the plain proposal."""
    try:
        reply = await ctx.elicit(_approval_message(proposal), ApprovalForm)
    except NoBackChannelError:
        log.info(
            "propose_run: plan_id=%s no back-channel; replying with the proposal", proposal.plan_id
        )
        return _result(proposal.model_dump(mode="json"))
    except ValueError:
        return _finish_approval(backend, proposal.plan_id, "form", "accept", {})
    data = getattr(reply, "data", None)
    content = data.model_dump() if isinstance(data, ApprovalForm) else None
    return _finish_approval(backend, proposal.plan_id, "form", reply.action, content)


def _response_field(response: Any, name: str) -> Any:
    """A field of an elicitation response, which arrives as a model or as a plain dict."""
    if isinstance(response, Mapping):
        return response.get(name)
    return getattr(response, name, None)


def _approval_outcome(backend: TasksBackend, ctx: Context) -> CallToolResult:
    """The retry of `propose_run` after the approval elicitation. The plan is the one in the
    request state, which the SDK sealed; it is never proposed again.

    After a `url` elicitation the reply reports what the plan's state says: the client's `accept`
    only means the person opened the page, so approval is never inferred from it and `approve` is
    never called. After a `form` elicitation the plan is approved only when the person accepted and
    typed `approve` or the plan_id."""
    try:
        state = json.loads(ctx.request_state or "")
        plan_id = state["plan_id"]
        mode = state.get("mode", "url")
    except (ValueError, KeyError, TypeError, AttributeError):
        plan_id = mode = None
    if not isinstance(plan_id, str) or not re.fullmatch(PLAN_ID_PATTERN, plan_id):
        raise ToolError("the approval state is invalid: call propose_run again")
    response = (ctx.input_responses or {}).get(APPROVAL_INPUT)
    content = _response_field(response, "content")
    return _finish_approval(
        backend,
        plan_id,
        mode,
        _response_field(response, "action"),
        content if isinstance(content, Mapping) else None,
    )


def _finish_approval(
    backend: TasksBackend,
    plan_id: str,
    mode: str | None,
    action: str | None,
    content: Mapping[str, Any] | None,
) -> CallToolResult:
    """Approve when a form was accepted with the confirmation typed, then report the plan state."""
    confirmed = True
    if mode == "form" and action == "accept":
        content = content or {}
        confirm = str(content.get("confirm") or "").strip()
        confirmed = confirm.lower() == "approve" or confirm == plan_id
        if confirmed:
            name = str(content.get("approver_name") or "").strip()[:APPROVER_NAME_MAX_LENGTH]
            if not name or name.lower() in RESERVED_APPROVER_NAMES:
                name = DEFAULT_APPROVER_NAME
            _guard(
                lambda: backend.approve(  # type: ignore[attr-defined]
                    plan_id, approver_name=name, approved_via=APPROVED_VIA_ELICITATION
                )
            )
    check = _guard(lambda: backend.check(plan_id))
    proposal = _guard(lambda: backend.get_proposal(plan_id))
    approved = check.state in APPROVED_STATES
    log.info(
        "propose_run resumed: plan_id=%s mode=%s action=%s confirmed=%s approved=%s state=%s",
        plan_id,
        mode,
        action,
        confirmed,
        approved,
        check.state,
    )
    return _result(
        {
            "plan_id": plan_id,
            "approved": approved,
            "state": check.state,
            "elicitation_action": action,
            "guidance": _approval_guidance(
                check.state,
                action,
                approved,
                proposal.approve_url,
                form=mode == "form",
                confirmed=confirmed,
            ),
            "proposal": proposal.model_dump(mode="json"),
        }
    )


def _approval_guidance(
    state: str,
    action: str | None,
    approved: bool,
    approve_url: str,
    *,
    form: bool = False,
    confirmed: bool = True,
) -> str:
    if approved:
        who = "The person confirmed" if form else "A person approved"
        return (
            f"{who} the plan; it is {state}. Follow it with check, events or "
            "what_changed. Do not propose it again."
        )
    if state == "awaiting_approval":
        if form and not confirmed:
            return (
                'The plan was not approved: the confirmation text was not "approve" or the '
                f"plan_id. The plan still waits. Ask the person to confirm, or approve it at "
                f"{approve_url}. Do not propose it again unless the plan itself changes."
            )
        if form and action in ("decline", "cancel"):
            return (
                "The person declined to approve the plan. It still waits for approval. Ask them "
                f"whether to approve it at {approve_url} or change it. Do not propose it again "
                "unless the plan itself changes."
            )
        if action in ("decline", "cancel"):
            return (
                "The person did not open the approval page. The plan still waits for approval. "
                f"Ask them whether to approve it at {approve_url} or change it. Do not propose "
                "it again unless the plan itself changes."
            )
        return (
            "The plan is still awaiting approval: the person has not approved it on the page, "
            f"and your client's reply is not an approval. Ask them to approve at {approve_url}, "
            "then call check. Do not propose it again."
        )
    return (
        f"The plan is {state} and was not approved. Propose a new plan if the work is still wanted."
    )


def mcp_stdio_main(client: TasksBackend) -> None:
    """Serve the agent tools over stdio, backed by `client` (normally a `TasksClient`)."""
    build_mcp(client, approval_mode="url").run("stdio")


def _request_state_security(key: bytes | None) -> RequestStateSecurity:
    if key is None:
        return RequestStateSecurity.ephemeral(ttl=REQUEST_STATE_TTL_S)
    return RequestStateSecurity(keys=[key], ttl=REQUEST_STATE_TTL_S)


LOCAL_HOSTS = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
LOCAL_HOSTS_ORIGINS = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]


def mounted_app(
    backend: TasksBackend,
    tokens: Tokens,
    allowed_hosts: list[str] | None = None,
    verifier: OAuthVerifier | None = None,
    resource_metadata_url: str | None = None,
    approve_base_url: str | None = None,
    approval_mode: ApprovalMode = "elicitation",
    request_state_key: bytes | None = None,
    view_secret: bytes | None = None,
) -> Callable[..., Any]:
    """Streamable-HTTP ASGI app for the agent tools, guarded by the bearer token.

    The `requestState` of a pending approval is sealed under `request_state_key`, which defaults
    to a key derived from the agent token: a restart, or a person who takes longer than the
    MCP default of ten minutes, does not invalidate a pending approval form.

    `view_secret` signs the `view_url` of tool results (see `build_mcp`); the HTTP app must verify
    with the same secret.

    With a `verifier`, OAuth JWTs are accepted as well. A 401 then names the RFC 9728 protected
    resource metadata in `WWW-Authenticate` when `resource_metadata_url` is set.

    Mount it at /mcp. The MCP session manager runs in the app's lifespan, which a parent
    Starlette or FastAPI app does not run for a mounted sub-app. The parent must enter it.
    `allowed_hosts` extends the localhost Host allowlist (e.g. 'myvm.example:8765' or
    'myvm.example:*'); the same hosts are allowed as http/https Origins.
    """
    security = None
    if allowed_hosts is not None:
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[*LOCAL_HOSTS, *allowed_hosts],
            allowed_origins=[
                *LOCAL_HOSTS_ORIGINS,
                *(f"{scheme}://{host}" for host in allowed_hosts for scheme in ("http", "https")),
            ],
        )
    key = (
        request_state_key
        or hashlib.sha256(REQUEST_STATE_KEY_LABEL + tokens.agent.encode()).digest()
    )
    inner = build_mcp(
        backend, approve_base_url, approval_mode, key, view_secret
    ).streamable_http_app(streamable_http_path="/", transport_security=security)
    inner.add_middleware(
        _BearerGuard, tokens=tokens, verifier=verifier, resource_metadata_url=resource_metadata_url
    )
    return inner


class _BearerGuard:
    """ASGI middleware: HTTP requests need a valid agent or approver bearer token."""

    def __init__(
        self,
        app: Callable[..., Any],
        *,
        tokens: Tokens,
        verifier: OAuthVerifier | None = None,
        resource_metadata_url: str | None = None,
    ) -> None:
        self.app = app
        self.tokens = tokens
        self.verifier = verifier
        self.challenge = "Bearer"
        if resource_metadata_url is not None:
            self.challenge = (
                f'Bearer error="invalid_token", resource_metadata="{resource_metadata_url}"'
            )

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Callable[..., Any],
        send: Callable[..., Any],
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        header = Request(scope).headers.get("authorization")
        if self.verifier is not None:
            principal = await anyio.to_thread.run_sync(self.verifier.authenticate_header, header)
        else:
            principal = identify(header, self.tokens)
        if principal is None:
            body = ErrorResponse(
                errors=[
                    Issue(
                        code="unauthorized",
                        message="missing or invalid bearer token",
                        hint="send Authorization: Bearer <agent token>",
                    )
                ]
            )
            response = JSONResponse(
                body.model_dump(), status_code=401, headers={"WWW-Authenticate": self.challenge}
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def _guard(call: Callable[[], T]) -> T:
    """Run a backend call; turn a TaskError into a tool error carrying its issues as JSON."""
    try:
        return call()
    except TaskError as exc:
        raise ToolError(ErrorResponse(errors=exc.issues).model_dump_json()) from exc
