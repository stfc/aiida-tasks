"""Background reconciliation of active plans (handoff sections 8 and 13).

The pass itself is `Execution.reconcile`, reached through the facade so it runs on the worker
thread. This module only runs it periodically. A step whose submission was lost in a crash is
found by its extras and recorded, never submitted twice.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aiida_tasks.api import AiidaTasks

log = logging.getLogger(__name__)


class Reconciler:
    """Calls `core.reconcile()` every `interval_seconds` on a daemon thread, until stopped."""

    def __init__(self, core: AiidaTasks, interval_seconds: float = 60.0) -> None:
        self._core = core
        self._interval = interval_seconds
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
        """One pass now. Returns the summary of `Execution.reconcile`."""
        return self._core.reconcile()

    def _loop(self) -> None:
        while not self._stop_event.wait(self._interval):
            try:
                self.reconcile()
            except Exception:
                log.exception("reconcile pass failed")
