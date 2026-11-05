"""Periodic reconciliation of active plans (handoff sections 5 and 13).

Each pass advances every active plan, oldest approval first, so a freed compute slot goes to the
plan that queued first. `advance` finds a step's process by its extras before
it submits anything, so a crash between submit and record is repaired here without a second
submission. Processes that are waiting or running while the daemon is down are reported as
delayed. Processes older than `revive_after_seconds` are revived only while the daemon runs.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from aiida.engine.processes.control import revive_processes

from aiida_tasks.models import ACTIVE_PLAN_STATES
from aiida_tasks.status import derive_status

if TYPE_CHECKING:
    from aiida_tasks.core import AiidaTasks

log = logging.getLogger(__name__)


class Reconciler:
    """Runs `reconcile()` on the core's worker, and optionally every `interval_seconds`."""

    def __init__(
        self,
        core: AiidaTasks,
        interval_seconds: float = 60.0,
        *,
        reviver: Callable[[list[Any]], None] | None = None,
        revive_after_seconds: float = 3600.0,
    ):
        self._core = core
        self._interval = interval_seconds
        self._reviver = reviver or revive_processes
        self._revive_after = revive_after_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the background loop. Calling it while running has no effect."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="reconciler", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def reconcile(self) -> dict[str, Any]:
        """One pass. Returns a summary: advanced, errors, delayed, revived, daemon_running."""
        return self._core.worker.run(self._reconcile)

    def _loop(self) -> None:
        while not self._stop_event.wait(self._interval):
            try:
                self._core.reconcile()
            except Exception:
                log.exception("reconcile pass failed")

    def _reconcile(self) -> dict[str, Any]:
        core = self._core
        summary: dict[str, Any] = {
            "advanced": [],
            "errors": {},
            "delayed": [],
            "revived": [],
            "daemon_running": None,
        }
        active = sorted(
            core.store.list(states=list(ACTIVE_PLAN_STATES)), key=lambda p: p.approved_at or ""
        )
        for plan in active:
            try:
                core._advance(plan.plan_id)
            except Exception as exc:
                log.exception("advance failed for plan %s", plan.plan_id)
                summary["errors"][plan.plan_id] = str(exc)
            else:
                summary["advanced"].append(plan.plan_id)

        running = core._daemon_running()
        summary["daemon_running"] = running
        if running is None:
            return summary
        for plan in core.store.list(states=list(ACTIVE_PLAN_STATES)):
            try:
                steps = core._snapshot(plan)
            except Exception as exc:
                log.exception("snapshot failed for plan %s", plan.plan_id)
                summary["errors"][plan.plan_id] = str(exc)
                continue
            live = [s.node for s in steps if s.raw in ("waiting", "running", "needs_attention")]
            if not live:
                continue
            if not running:
                summary["delayed"].append(plan.plan_id)
                continue
            old = [
                node
                for node in live
                if derive_status(node) in ("waiting", "running")
                and _age_seconds(node) >= self._revive_after
            ]
            if old:
                try:
                    self._reviver(old)
                except Exception:
                    log.exception("revive failed for plan %s", plan.plan_id)
                else:
                    summary["revived"].extend(node.uuid for node in old)
        return summary


def _age_seconds(node: Any) -> float:
    ctime = node.ctime
    if ctime.tzinfo is None:
        ctime = ctime.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - ctime).total_seconds()
