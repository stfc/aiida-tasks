"""A duck-typed stand-in for the API, so the transports are tested without the kernel.

Method names are the operation names of `aiida_tasks.ops`. Every call is recorded as
(name, args, kwargs), and plan states are kept in a dict so tests can assert on both.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from stubs import INVESTIGATION

from aiida_tasks.auth import Tokens, hash_token, load_tokens
from aiida_tasks.config import Settings
from aiida_tasks.models import (
    Capabilities,
    ChainSummary,
    CheckResponse,
    Envelope,
    EventsResponse,
    Investigation,
    InvestigationSpec,
    InvestigationUpdate,
    Issue,
    NodeDescriptor,
    PlanEvent,
    PlanSpec,
    ProposeResponse,
    ReloadResponse,
    ResolvedStep,
    Session,
    SessionStart,
    StepStatus,
    TaskError,
    TaskInfo,
    ViewRef,
    WhatChanged,
)

PLAN_ID = "plan_0123456789ab"
DONE_PLAN_ID = "plan_stopped00000"
SESSION_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
RESULT_UUID = "11111111-2222-3333-4444-555555555555"
DATA_UUID = "66666666-7777-8888-9999-000000000000"
VIEW_NAME = "chi_k"
VIEW_REF = ViewRef(
    name=VIEW_NAME,
    description="chi(k) of the ensemble",
    url=f"/results/{RESULT_UUID}/views/{VIEW_NAME}",
    params_schema={"type": "object", "properties": {"max_frames": {"type": "integer"}}},
)


EVENT = PlanEvent(
    seq=7,
    plan_id=PLAN_ID,
    kind="state_changed",
    at="2026-11-05T10:02:00.000000+00:00",
    detail={"from": "awaiting_approval", "to": "running", "steps": [], "delayed": False},
)


def _events_response(events: list[PlanEvent], after: int) -> EventsResponse:
    return EventsResponse(events=events, next_after=events[-1].seq if events else after)


def investigation(slug: str = INVESTIGATION, goal: str = "g", status: str = "active"):
    return Investigation(
        slug=slug,
        uuid="99999999-7777-8888-9999-000000000000",
        pk=3,
        goal=goal,
        status=status,
        workspace="test-workspace",
        created="2026-11-05T09:00:00+00:00",
    )


def session(state: str = "open", transcript_uuid: str | None = None) -> Session:
    return Session(
        session_id=SESSION_ID,
        investigation=INVESTIGATION,
        harness="opencode",
        harness_version="1",
        model="m",
        skills={},
        mcp={},
        goal=None,
        started_at="2026-11-05T09:30:00+00:00",
        state=state,
        transcript_uuid=transcript_uuid,
    )


def proposal(plan_id: str = PLAN_ID) -> ProposeResponse:
    return ProposeResponse(
        plan_id=plan_id,
        approve_url=f"http://testserver/approve/{plan_id}",
        state="awaiting_approval",
        steps=[
            ResolvedStep(
                index=0,
                task_id="mlip.md.v1",
                version=1,
                target="local",
                inputs={"steps": 100, "supercell": [1, 1, 1]},
                fingerprint="f" * 16,
                predicted={"natoms": 64},
            )
        ],
        structure={"formula": "Cu4", "natoms": 4, "cell": [[3.6, 0, 0], [0, 3.6, 0], [0, 0, 3.6]]},
        taskset_hash="abc123",
        correlation_id="corr-1",
        investigation=INVESTIGATION,
    )


@dataclass
class FakeApi:
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = field(default_factory=list)
    states: dict[str, str] = field(
        default_factory=lambda: {PLAN_ID: "awaiting_approval", DONE_PLAN_ID: "stopped"}
    )

    def _record(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.calls.append((name, args, kwargs))

    def _plan_state(self, plan_id: str) -> str:
        if plan_id not in self.states:
            raise TaskError([Issue(code="unknown_plan", message=f"no plan {plan_id}")], status=404)
        return self.states[plan_id]

    def _check(self, plan_id: str) -> CheckResponse:
        state = self._plan_state(plan_id)
        return CheckResponse(
            plan_id=plan_id,
            state=state,
            steps=[
                StepStatus(
                    index=0,
                    task_id="mlip.md.v1",
                    state="waiting",
                    failed_flags=["converged"] if state == "paused" else [],
                )
            ],
            pause_reason="flags failed" if state == "paused" else None,
            pause_code="flags" if state == "paused" else None,
            taskset_hash="abc123",
            correlation_id="corr-1",
        )

    def search_tasks(self, query: str | None = None, detail: str = "summary") -> list[TaskInfo]:
        self._record("search_tasks", query, detail=detail)
        full = detail == "full"
        return [
            TaskInfo(
                id="mlip.md.v1",
                version=1,
                description="MD with an MLIP",
                usage="Runs MD." if full else None,
                examples=[] if full else None,
                fingerprint="f" * 16,
                targets=["local"],
                unavailable={},
                input_schema={} if full else None,
                outputs={"traj_output": "TrajectoryData"},
            )
        ]

    def propose_run(self, plan: PlanSpec) -> ProposeResponse:
        self._record("propose_run", plan)
        if not plan.steps:
            raise TaskError([Issue(code="no_steps", message="plan has no steps")], status=422)
        self.states[PLAN_ID] = "awaiting_approval"
        return proposal()

    def get_proposal(self, plan_id: str, include_cifs: bool = False) -> ProposeResponse:
        self._record("get_proposal", plan_id, include_cifs=include_cifs)
        self._plan_state(plan_id)
        return proposal(plan_id)

    def check(self, plan_id: str) -> CheckResponse:
        self._record("check", plan_id)
        return self._check(plan_id)

    def advance(self, plan_id: str) -> CheckResponse:
        self._record("advance", plan_id)
        return self._check(plan_id)

    def plan_events(self, plan_id: str, after: int = 0, limit: int = 100) -> EventsResponse:
        self._record("plan_events", plan_id, after=after, limit=limit)
        self._plan_state(plan_id)
        return _events_response([EVENT], after)

    def events(self, after: int = 0, limit: int = 100) -> EventsResponse:
        self._record("events", after=after, limit=limit)
        return _events_response([EVENT], after)

    def list_chains(
        self,
        states: list[str] | None = None,
        task_id: str | None = None,
        since: str | None = None,
        active: bool = False,
        investigation: str | None = None,
        element: str | None = None,
        query: str | None = None,
        limit: int = 100,
    ) -> list[ChainSummary]:
        self._record(
            "list_chains",
            states=states,
            task_id=task_id,
            since=since,
            active=active,
            investigation=investigation,
            element=element,
            query=query,
            limit=limit,
        )
        return [
            ChainSummary(
                plan_id=PLAN_ID,
                state=self.states[PLAN_ID],
                created="2026-11-05T10:00:00+00:00",
                investigation=INVESTIGATION,
                formulas=["Cu4"],
                task_ids=["mlip.md.v1"],
                correlation_id="corr-1",
            )
        ]

    def get_result(self, uuid: str) -> Envelope | NodeDescriptor:
        self._record("get_result", uuid)
        if uuid == DATA_UUID:
            return NodeDescriptor(uuid=uuid, pk=8, type="data.core.int.Int", label="", views=[])
        if uuid != RESULT_UUID:
            raise TaskError([Issue(code="unknown_node", message=f"no node {uuid}")], status=404)
        return Envelope(
            task_id="mlip.md.v1",
            task_version=1,
            uuid=uuid,
            pk=7,
            status="finished",
            views=[VIEW_REF],
        )

    def get_view(
        self, uuid: str, name: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self._record("get_view", uuid, name, params)
        if uuid != RESULT_UUID:
            raise TaskError([Issue(code="unknown_node", message=f"no node {uuid}")], status=404)
        if name != VIEW_NAME:
            raise TaskError(
                [Issue(code="unknown_view", message=f"no view {name!r} on this result")],
                status=404,
            )
        return {"view": name, "params": params or {}, "data": {"k": [1.0], "chi": [0.5]}}

    def approve(
        self, plan_id: str, approver_name: str = "approver", approved_via: str = "http"
    ) -> CheckResponse:
        self._record("approve", plan_id, approver_name=approver_name, approved_via=approved_via)
        state = self._plan_state(plan_id)
        if state != "awaiting_approval":
            raise TaskError(
                [Issue(code="not_awaiting", message=f"plan is {state}, not awaiting approval")],
                status=409,
            )
        self.states[plan_id] = "running"
        return self._check(plan_id)

    def continue_(
        self,
        plan_id: str,
        override_flags: list[str] | None = None,
        approver_name: str = "approver",
        approved_via: str = "http",
    ) -> CheckResponse:
        self._record(
            "continue_",
            plan_id,
            override_flags=override_flags,
            approver_name=approver_name,
            approved_via=approved_via,
        )
        if self._plan_state(plan_id) != "paused":
            raise TaskError([Issue(code="not_paused", message="plan is not paused")], status=409)
        self.states[plan_id] = "running"
        return self._check(plan_id)

    def stop(self, plan_id: str) -> CheckResponse:
        self._record("stop", plan_id)
        self._plan_state(plan_id)
        self.states[plan_id] = "stopped"
        return self._check(plan_id)

    def reload(self) -> ReloadResponse:
        self._record("reload")
        return ReloadResponse(
            loaded=["mlip.md.v1@1"],
            skipped={},
            delisted={},
            taskset_hash="abc123",
            policy_problems=[],
        )

    def capabilities(self) -> Capabilities:
        self._record("capabilities")
        return Capabilities(
            workspace="test-workspace",
            policy_mode="locked",
            actions=["propose_registered_tasks"],
            approval={"*": "plan"},
        )

    def create_investigation(self, spec: InvestigationSpec) -> Investigation:
        self._record("create_investigation", spec)
        return investigation(spec.slug, spec.goal)

    def list_investigations(self) -> list[Investigation]:
        self._record("list_investigations")
        return [investigation()]

    def get_investigation(self, slug: str) -> Investigation:
        self._record("get_investigation", slug)
        if slug != INVESTIGATION:
            raise TaskError(
                [Issue(code="unknown_investigation", message=f"no investigation {slug}")],
                status=404,
            )
        return investigation()

    def update_investigation(self, slug: str, update: InvestigationUpdate) -> Investigation:
        self._record("update_investigation", slug, update)
        return investigation(slug, update.goal or "g", update.status or "active")

    def session_start(self, start: SessionStart) -> Session:
        self._record("session_start", start)
        return session()

    def session_end(self, session_id: str, transcript: str | None = None) -> Session:
        self._record("session_end", session_id, transcript)
        return session("ended")

    def what_changed(
        self,
        investigation: str,
        after_seq: int = 0,
        limit: int = 100,
        session_id: str | None = None,
    ) -> WhatChanged:
        self._record(
            "what_changed", investigation, after_seq=after_seq, limit=limit, session_id=session_id
        )
        return WhatChanged(investigation=investigation, events=[EVENT], next_after=EVENT.seq)

    def approver_calls(self) -> list[str]:
        approver = ("approve", "continue_", "stop", "reload")
        return [name for name, _, _ in self.calls if name in approver]


def make_tokens(tmp_path, agent: str = "agent-secret", approver: str = "approver-secret") -> Tokens:
    """Write the agent token file at mode 0600 and load both through the real code path."""
    agent_file = tmp_path / "agent.token"
    agent_file.write_text(agent + "\n")
    os.chmod(agent_file, 0o600)
    settings = Settings(
        profile="test",
        workspace="test-workspace",
        plan_db=tmp_path / "plans.sqlite",
        policy_path=tmp_path / "policy.yaml",
        agent_token_file=agent_file,
        approver_token_sha256=hash_token(approver),
    )
    return load_tokens(settings)
