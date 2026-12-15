"""The `AiidaTasks` facade: the one API the transports call.

Every AiiDA call and plan write runs on the AiiDA worker thread, so they are serialised there.
Only the redaction of a transcript, which needs no AiiDA, runs on the caller's thread. The
run-time operations (submit, advance, stop, reconcile) belong to the injected `Execution`, and
result reads to `Results`.
"""

from __future__ import annotations

import logging
import re
import secrets
from collections.abc import Callable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Protocol

from aiida_tasks import approvals, capabilities, investigations, lifecycle, sessions, transcripts
from aiida_tasks.config import Settings
from aiida_tasks.models import (
    ACTIVE_PLAN_STATES,
    APPROVED_VIA_HTTP,
    CHAINS_DEFAULT_LIMIT,
    CHAINS_MAX_LIMIT,
    DEFAULT_APPROVER_NAME,
    EVENTS_DEFAULT_LIMIT,
    EVENTS_MAX_LIMIT,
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
    PlanState,
    ProposeResponse,
    ReloadResponse,
    ResolvedStep,
    Session,
    SessionStart,
    TaskDetail,
    TaskError,
    TaskInfo,
    WhatChanged,
)
from aiida_tasks.planning import Availability, Planner
from aiida_tasks.plans import PlanRecord, PlanStore, new_plan_id
from aiida_tasks.policy import Policy
from aiida_tasks.provenance import environment_record
from aiida_tasks.registry import Registry, ViewRegistry, clear_entry_point_cache
from aiida_tasks.worker import AiiDAWorker

if TYPE_CHECKING:
    from aiida_tasks.results import Results

log = logging.getLogger(__name__)


class Execution(Protocol):
    """Run-time operations, implemented by `execution.py`. Each is called on the worker thread.

    `advance` submits what is due, then observes the plan (records a `state_changed` event if its
    derived state moved). `observe` does that observation alone. `check` reports the plan and
    writes nothing. `is_live` says whether any step process of the plan is still non-terminal.
    `registry`, `policy` and `environment` are replaced by `AiidaTasks.reload`.
    """

    registry: Registry
    policy: Policy
    environment: dict[str, Any] | None

    def advance(self, plan_id: str) -> None: ...

    def observe(self, plan_id: str) -> None: ...

    def check(self, plan_id: str) -> CheckResponse: ...

    def continue_(
        self,
        plan_id: str,
        override_flags: list[str] | None,
        approver_name: str,
        approved_via: str,
    ) -> CheckResponse: ...

    def stop(self, plan_id: str) -> CheckResponse: ...

    def is_live(self, plan: PlanRecord) -> bool: ...

    def reconcile(self) -> dict[str, Any]: ...


class AiidaTasks:
    """The facade. Construct once per service; every method is safe to call from any thread."""

    def __init__(
        self,
        settings: Settings,
        registry: Registry,
        policy: Policy,
        plans: PlanStore,
        worker: AiiDAWorker,
        execution: Execution,
        results: Results,
        *,
        availability: Availability | None = None,
        mp_fetcher: Callable[[str], Any] | None = None,
        uuid_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.policy = policy
        self.plans = plans
        self.worker = worker
        self.execution = execution
        self.results = results
        self.planner = Planner(
            settings,
            registry,
            policy,
            availability or Availability(),
            mp_fetcher=mp_fetcher,
            uuid_loader=uuid_loader,
        )

    # ---- tasks and proposals ----------------------------------------------------------

    def search_tasks(
        self, query: str | None = None, detail: TaskDetail = "summary"
    ) -> list[TaskInfo]:
        return self.worker.run(self.planner.search, query, detail)

    def propose_run(self, plan: PlanSpec) -> ProposeResponse:
        return self.worker.run(self._propose, plan)

    def get_proposal(self, plan_id: str, include_cifs: bool = False) -> ProposeResponse:
        return self.worker.run(self._get_proposal, plan_id, include_cifs)

    def approve(
        self,
        plan_id: str,
        approver_name: str = DEFAULT_APPROVER_NAME,
        approved_via: str = APPROVED_VIA_HTTP,
    ) -> CheckResponse:
        """Approve a plan. `approver_name` is stored as `approved_by`; `approved_via` is how the
        request arrived (set by the transport, see `models.APPROVED_VIA_*`)."""
        return self.worker.run(self._approve, plan_id, approver_name, approved_via)

    # ---- running plans ----------------------------------------------------------------

    def check(self, plan_id: str) -> CheckResponse:
        return self.worker.run(self.execution.check, plan_id)

    def advance(self, plan_id: str) -> CheckResponse:
        return self.worker.run(self._advance, plan_id)

    def continue_(
        self,
        plan_id: str,
        override_flags: list[str] | None = None,
        approver_name: str = DEFAULT_APPROVER_NAME,
        approved_via: str = APPROVED_VIA_HTTP,
    ) -> CheckResponse:
        return self.worker.run(
            self.execution.continue_, plan_id, override_flags, approver_name, approved_via
        )

    def stop(self, plan_id: str) -> CheckResponse:
        return self.worker.run(self.execution.stop, plan_id)

    def plan_events(
        self, plan_id: str, after: int = 0, limit: int = EVENTS_DEFAULT_LIMIT
    ) -> EventsResponse:
        return self.worker.run(self._plan_events, plan_id, after, limit)

    def events(self, after: int = 0, limit: int = EVENTS_DEFAULT_LIMIT) -> EventsResponse:
        return self.worker.run(self._events, after, limit)

    def list_chains(
        self,
        states: list[PlanState] | None = None,
        task_id: str | None = None,
        since: str | None = None,
        active: bool = False,
        investigation: str | None = None,
        element: str | None = None,
        query: str | None = None,
        limit: int = CHAINS_DEFAULT_LIMIT,
    ) -> list[ChainSummary]:
        return self.worker.run(
            self._list_chains, states, task_id, since, active, investigation, element, query, limit
        )

    def reconcile(self) -> dict[str, Any]:
        return self.worker.run(self._reconcile)

    def reload(self) -> ReloadResponse:
        """Load the tasks, views and policy again, so a newly installed plugin, an edited manifest
        in `tasks_dir` or an edited `policy.yaml` takes effect without a restart. A policy that
        does not load, or that names a target missing from the config, changes nothing. The
        operator config and the plan database are not re-read. Plans already approved pause with
        `fingerprint_changed` at their next advance when their task changed."""
        return self.worker.run(self._reload)

    # ---- investigations, sessions and polling -------------------------------------------

    def capabilities(self) -> Capabilities:
        return self.worker.run(capabilities.describe, self.settings, self.policy)

    def create_investigation(self, spec: InvestigationSpec) -> Investigation:
        return self.worker.run(self._create_investigation, spec)

    def list_investigations(self) -> list[Investigation]:
        return self.worker.run(investigations.list_all)

    def get_investigation(self, slug: str) -> Investigation:
        return self.worker.run(investigations.get, slug)

    def update_investigation(self, slug: str, update: InvestigationUpdate) -> Investigation:
        return self.worker.run(self._update_investigation, slug, update)

    def session_start(self, start: SessionStart) -> Session:
        return self.worker.run(self._session_start, start)

    def session_end(self, session_id: str, transcript: str | None = None) -> Session:
        """End a session, or give a timed-out one its transcript. The session is checked on the
        worker, the transcript is size-checked and redacted here, and the worker stores it."""
        redacted = None
        if transcript is not None:
            self.worker.run(sessions.require_for_end, session_id, True)
            transcripts.check_size(transcript)
            redacted = transcripts.redact(
                transcript,
                transcripts.known_secrets(self.settings),
                self.settings.transcript_max_tool_output,
                self.settings.approver_token_sha256,
            )
        return self.worker.run(self._session_end, session_id, redacted)

    def what_changed(
        self,
        investigation: str,
        after_seq: int = 0,
        limit: int = EVENTS_DEFAULT_LIMIT,
        session_id: str | None = None,
    ) -> WhatChanged:
        """Events of one investigation after a cursor. A `session_id` of an open session of this
        investigation counts as activity (`last_seen`), so a polling agent is not timed out. An
        ended session (a timed-out agent still polling) gets the events and is not touched; an
        unknown session is a 404 and one of another investigation a 409."""
        return self.worker.run(self._what_changed, investigation, after_seq, limit, session_id)

    # ---- results ----------------------------------------------------------------------

    def get_result(self, uuid: str) -> Envelope | NodeDescriptor:
        return self.worker.run(self.results.get_result, uuid)

    def get_view(
        self, uuid: str, name: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self.worker.run(self.results.get_view, uuid, name, params)

    # ---- implementation (worker thread only) ------------------------------------------

    def _propose(self, spec: PlanSpec) -> ProposeResponse:
        checked = self.planner.check(spec)
        try:
            investigations.get_group(spec.investigation)
        except TaskError as exc:
            checked.issues.extend(exc.issues)
        session = None
        if spec.session_id is not None:
            session, issue = sessions.check(spec.session_id, spec.investigation)
            if issue is not None:
                checked.issues.append(issue)
        if spec.supersedes is not None and self.plans.get(spec.supersedes) is None:
            checked.issues.append(
                Issue(
                    code="unknown_plan",
                    message=f"no plan {spec.supersedes!r} to supersede",
                    field="supersedes",
                    hint="use the plan_id of an existing plan, or leave supersedes empty",
                )
            )
        if checked.errors():
            raise TaskError(checked.issues, status=422)

        n = len(spec.steps)
        plan_id = new_plan_id()
        correlation_id = spec.correlation_id or f"corr_{secrets.token_hex(6)}"
        pinned = PlanSpec(
            steps=[checked.pinned[i] for i in range(n)],
            correlation_id=correlation_id,
            supersedes=spec.supersedes,
            investigation=spec.investigation,
            session_id=spec.session_id,
        )
        self.plans.create(
            lifecycle.proposed(
                plan_id,
                correlation_id=correlation_id,
                spec=pinned,
                resolved=[checked.resolved[i] for i in range(n)],
                structures=checked.structures,
                taskset_hash=self.registry.taskset_hash,
                supersedes=spec.supersedes,
            )
        )
        self.plans.add_event(plan_id, "proposed", {"steps": n, "correlation_id": correlation_id})
        if session is not None:
            sessions.touch(session)
        return self._proposal_view(self._plan(plan_id))

    def _get_proposal(self, plan_id: str, include_cifs: bool = False) -> ProposeResponse:
        return self._proposal_view(self._plan(plan_id), include_cifs=include_cifs)

    def _proposal_view(self, plan: PlanRecord, *, include_cifs: bool = False) -> ProposeResponse:
        structure = None
        for key, entry in plan.structures.items():
            if entry["summary"] is not None:
                structure = {"step": int(key), **entry["summary"]}
                break
        approve_base = self.settings.approve_base_url or self.settings.base_url
        steps = [
            ResolvedStep.model_validate(
                r if include_cifs else _redacted_step(r, plan.structures)
            )
            for r in plan.resolved
        ]
        return ProposeResponse(
            plan_id=plan.plan_id,
            approve_url=f"{approve_base.rstrip('/')}/approve/{plan.plan_id}",
            state=plan.state,
            steps=steps,
            structure=structure,
            policy=self.policy.describe(),
            taskset_hash=plan.taskset_hash,
            correlation_id=plan.correlation_id,
            investigation=plan.investigation,
            session_id=plan.session_id,
        )

    def _approve(self, plan_id: str, approver_name: str, approved_via: str) -> CheckResponse:
        plan = self._plan(plan_id)
        lifecycle.check_approvable(plan)
        issues = self.planner.approval_issues(plan)
        if issues:
            raise TaskError(issues, status=409)
        old = None
        if plan.supersedes is not None:
            old = self.plans.get(plan.supersedes)
            live = old is not None and self.execution.is_live(old)
            lifecycle.check_supersedable(plan.supersedes, old, live=live)

        investigations.get_group(plan.investigation)
        node_uuids = self.planner.materialise(plan)
        at = lifecycle.now()
        approval = approvals.store(
            self.settings,
            self.policy,
            plan,
            covers=list(range(len(plan.resolved))),
            approved_by=approver_name,
            approved_via=approved_via,
            at=at,
            structure_nodes=node_uuids,
        )
        self.plans.update(
            plan_id,
            **lifecycle.approved_updates(plan, at=at, node_uuids=node_uuids, approval=approval),
        )
        self.plans.add_event(
            plan_id,
            "approved",
            {
                "structure_nodes": node_uuids,
                "approval": approval.approval_uuid,
                "approved_by": approval.approved_by,
                "approved_via": approval.approved_via,
            },
        )
        if old is not None:
            self.plans.update(old.plan_id, **lifecycle.superseded_updates(plan_id))
            self.plans.add_event(old.plan_id, "superseded", {"by": plan_id})
        self.execution.advance(plan_id)
        if old is not None:
            self.execution.observe(old.plan_id)
        return self.execution.check(plan_id)

    def _advance(self, plan_id: str) -> CheckResponse:
        self._plan(plan_id)
        self.execution.advance(plan_id)
        return self.execution.check(plan_id)

    def _reconcile(self) -> dict[str, Any]:
        summary = self.execution.reconcile()
        try:
            summary["sessions_closed"] = self._close_idle_sessions()
        except Exception as exc:
            log.exception("closing idle sessions failed")
            summary.setdefault("errors", {})["sessions"] = str(exc)
        return summary

    def _reload(self) -> ReloadResponse:
        try:
            clear_entry_point_cache()
            registry = Registry(tasks_dir=self.settings.tasks_dir)
            views = ViewRegistry()
            policy = Policy.load(self.settings.policy_path)
            policy.check_targets(self.settings.targets)
            environment = self.execution.environment
            if environment is not None:
                environment = environment_record(self.settings, registry)
        except Exception as exc:
            log.warning("reload failed; keeping the loaded tasks and policy: %s", exc)
            raise TaskError([Issue(code="reload_failed", message=str(exc))], status=422) from exc
        self.registry = registry
        self.policy = policy
        self.planner.registry = registry
        self.planner.policy = policy
        self.planner.availability.clear()
        self.execution.registry = registry
        self.execution.policy = policy
        self.execution.environment = environment
        self.results.registry = registry
        self.results.views = views
        problems = policy.problems(registry)
        for problem in problems:
            log.warning("policy: %s", problem)
        log.info("reloaded %d task version(s)", len(registry.list()))
        return ReloadResponse(
            loaded=sorted(f"{task.id}@{task.version}" for task in registry.list()),
            skipped=dict(registry.skipped),
            delisted=dict(registry.delisted),
            taskset_hash=registry.taskset_hash,
            policy_problems=problems,
        )

    def _close_idle_sessions(self) -> list[str]:
        at = datetime.now(timezone.utc)
        closed = []
        for node in sessions.idle(self.settings.session_idle_timeout, at):
            sessions.end(node, "timeout")
            self.plans.add_event(
                None,
                "session_ended",
                {"session_id": node.uuid, "ended_by": "timeout", "transcript": None},
                investigation=node.base.extras.get("investigation", None),
            )
            closed.append(node.uuid)
        return closed

    def _create_investigation(self, spec: InvestigationSpec) -> Investigation:
        session = None
        if spec.session_id is not None:
            session = sessions.require(spec.session_id)
        created = investigations.create(spec, workspace=self.settings.workspace)
        self.plans.add_event(
            None,
            "investigation_created",
            {"slug": created.slug, "goal": created.goal, "session_id": spec.session_id},
            investigation=created.slug,
        )
        if session is not None:
            sessions.touch(session)
        return created

    def _update_investigation(self, slug: str, update: InvestigationUpdate) -> Investigation:
        investigations.get_group(slug)
        session = None
        if update.session_id is not None:
            session = sessions.require(update.session_id, slug)
        updated, changes = investigations.update(slug, update)
        if changes:
            self.plans.add_event(
                None,
                "investigation_updated",
                {"slug": slug, "changes": changes, "session_id": update.session_id},
                investigation=slug,
            )
        if session is not None:
            sessions.touch(session)
        return updated

    def _session_start(self, start: SessionStart) -> Session:
        session = sessions.start(start, workspace=self.settings.workspace)
        self.plans.add_event(
            None,
            "session_started",
            {
                "session_id": session.session_id,
                "harness": session.harness,
                "model": session.model,
                "goal": session.goal,
            },
            investigation=session.investigation,
        )
        return session

    def _session_end(self, session_id: str, redacted: str | None) -> Session:
        node, late = sessions.require_for_end(session_id, redacted is not None)
        slug = node.base.extras.get("investigation", None)
        transcript_uuid = None
        if redacted is not None:
            stored = transcripts.store(
                redacted,
                session=node,
                investigation=slug,
                group=investigations.get_group(slug),
            )
            transcript_uuid = stored.uuid
        ended_by = "timeout" if late else "client"
        if late:
            assert transcript_uuid is not None
            sessions.attach_transcript(node, transcript_uuid)
        else:
            sessions.end(node, "client", transcript_uuid)
            sessions.touch(node)
        self.plans.add_event(
            None,
            "session_ended",
            {"session_id": session_id, "ended_by": ended_by, "transcript": transcript_uuid},
            investigation=slug,
        )
        return sessions.describe(node)

    def _what_changed(
        self, investigation: str, after_seq: int, limit: int, session_id: str | None
    ) -> WhatChanged:
        investigations.get_group(investigation)
        session = None
        if session_id is not None:
            session = sessions.require_for_poll(session_id, investigation)
        page = _events_page(
            self.plans, after_seq, limit, investigation=investigation, cursor="after_seq"
        )
        if session is not None and session.base.extras.get("state", None) == "open":
            sessions.touch(session)
        return WhatChanged(
            investigation=investigation, events=page.events, next_after=page.next_after
        )

    def _plan_events(self, plan_id: str, after: int, limit: int) -> EventsResponse:
        self._plan(plan_id)
        return _events_page(self.plans, after, limit, plan_id=plan_id)

    def _events(self, after: int, limit: int) -> EventsResponse:
        return _events_page(self.plans, after, limit)

    def _list_chains(
        self,
        states: list[PlanState] | None,
        task_id: str | None,
        since: str | None,
        active: bool,
        investigation: str | None,
        element: str | None,
        query: str | None,
        limit: int,
    ) -> list[ChainSummary]:
        if not 1 <= limit <= CHAINS_MAX_LIMIT:
            raise TaskError(
                [
                    Issue(
                        code="invalid_limit",
                        message=f"limit must be between 1 and {CHAINS_MAX_LIMIT}",
                        field="limit",
                    )
                ],
                status=422,
            )
        if active:
            wanted = states if states is not None else list(ACTIVE_PLAN_STATES)
            states = [s for s in wanted if s in ACTIVE_PLAN_STATES]
        target_element = element.strip().lower() if element and element.strip() else None
        needle = query.strip().lower() if query and query.strip() else None
        out: list[ChainSummary] = []
        for p in self.plans.list(
            states=states,
            task_id=task_id,
            since=since,
            investigation=investigation,
            newest_first=True,
        ):
            formulas = _plan_formulas(p)
            if target_element is not None and not _matches_element(formulas, target_element):
                continue
            task_ids = [s["task_id"] for s in p.spec["steps"]]
            if needle is not None and not _matches_query(p, formulas, task_ids, needle):
                continue
            out.append(
                ChainSummary(
                    plan_id=p.plan_id,
                    state=p.state,
                    created=p.created,
                    investigation=p.investigation,
                    formulas=formulas,
                    task_ids=task_ids,
                    correlation_id=p.correlation_id,
                    superseded_by=p.superseded_by,
                )
            )
            if len(out) >= limit:
                break
        return out

    def _plan(self, plan_id: str) -> PlanRecord:
        plan = self.plans.get(plan_id)
        if plan is None:
            raise TaskError(
                [
                    Issue(
                        code="unknown_plan",
                        message=f"no plan {plan_id!r}",
                        field="plan_id",
                        hint="call list_chains to find plan ids",
                    )
                ],
                status=404,
            )
        return plan


def _events_page(
    plans: PlanStore,
    after: int,
    limit: int,
    plan_id: str | None = None,
    investigation: str | None = None,
    cursor: str = "after",
) -> EventsResponse:
    """One page of the event log after the cursor `after`, validated here for every transport.
    `cursor` names the cursor parameter in errors."""
    if after < 0:
        raise TaskError(
            [Issue(code="invalid_cursor", message=f"{cursor} must be 0 or more", field=cursor)],
            status=422,
        )
    if not 1 <= limit <= EVENTS_MAX_LIMIT:
        raise TaskError(
            [
                Issue(
                    code="invalid_limit",
                    message=f"limit must be between 1 and {EVENTS_MAX_LIMIT}",
                    field="limit",
                )
            ],
            status=422,
        )
    events = [
        PlanEvent.model_validate(row)
        for row in plans.events_after(
            after=after, limit=limit, plan_id=plan_id, investigation=investigation
        )
    ]
    return EventsResponse(events=events, next_after=events[-1].seq if events else after)


_ELEMENT_PATTERN = re.compile(r"[A-Z][a-z]?")


def _redacted_step(raw: dict[str, Any], structures: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Return a copy of a resolved step with inline CIF text replaced by a compact summary."""
    inputs = raw.get("inputs")
    if not isinstance(inputs, dict):
        return raw
    entry = structures.get(str(raw.get("index")))
    summary = entry.get("summary") if isinstance(entry, dict) else None
    cleaned = {key: _redact_cif(value, summary) for key, value in inputs.items()}
    return {**raw, "inputs": cleaned}


def _redact_cif(value: Any, summary: dict[str, Any] | None) -> Any:
    if isinstance(value, dict) and set(value) == {"cif"} and isinstance(value["cif"], str):
        out: dict[str, Any] = {
            "cif_omitted": True,
            "cif_bytes": len(value["cif"].encode("utf-8")),
        }
        if isinstance(summary, dict):
            if "formula" in summary:
                out["formula"] = summary["formula"]
            if "natoms" in summary:
                out["natoms"] = summary["natoms"]
        return out
    return value


def _plan_formulas(plan: PlanRecord) -> list[str]:
    """Unique structure formulas recorded on `plan`, ordered by step index."""
    seen: list[str] = []
    for key in sorted(plan.structures, key=lambda k: int(k) if k.isdigit() else -1):
        entry = plan.structures[key]
        summary = entry.get("summary") if isinstance(entry, dict) else None
        formula = summary.get("formula") if isinstance(summary, dict) else None
        if isinstance(formula, str) and formula and formula not in seen:
            seen.append(formula)
    return seen


def _matches_element(formulas: list[str], element_lower: str) -> bool:
    return any(
        element_lower in {sym.lower() for sym in _ELEMENT_PATTERN.findall(formula)}
        for formula in formulas
    )


def _matches_query(
    plan: PlanRecord, formulas: list[str], task_ids: list[str], needle: str
) -> bool:
    fields: list[str] = [plan.plan_id, plan.investigation, plan.correlation_id or "", *formulas]
    fields.extend(task_ids)
    for step in plan.spec.get("steps", []):
        note = step.get("note")
        if isinstance(note, str):
            fields.append(note)
    return any(needle in text.lower() for text in fields)
