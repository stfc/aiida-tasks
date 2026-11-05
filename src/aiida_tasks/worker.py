"""The one thread that makes every AiiDA call (AiiDA storage is thread-bound, handoff s.13)."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

_STOP = object()


class AiiDAWorker:
    """Runs callables in order on a single daemon thread and returns their results.

    Exceptions raised by a callable are re-raised in the caller. A call made from the worker
    thread itself runs inline, so nested calls cannot deadlock.
    """

    def __init__(self) -> None:
        self._queue: queue.Queue[Any] = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="aiida-worker", daemon=True)
        self._thread.start()

    def run(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if threading.current_thread() is self._thread:
            return fn(*args, **kwargs)
        future: Future[Any] = Future()
        self._queue.put((fn, args, kwargs, future))
        return future.result()

    def load_profile(self, profile: str) -> Any:
        return self.run(_load_aiida_profile, profile)

    def close(self) -> None:
        self._queue.put(_STOP)
        self._thread.join()

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            fn, args, kwargs, future = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(result)


def _load_aiida_profile(profile: str) -> Any:
    from aiida import load_profile

    return load_profile(profile)
