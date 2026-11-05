import threading
import time

import pytest

from aiida_tasks.worker import AiiDAWorker


@pytest.fixture
def worker():
    w = AiiDAWorker()
    yield w
    w.close()


def test_all_calls_run_on_one_non_main_thread(worker):
    idents = {worker.run(threading.get_ident) for _ in range(20)}
    assert len(idents) == 1
    assert idents != {threading.get_ident()}


def test_returns_value_and_passes_arguments(worker):
    assert worker.run(lambda a, b=0: a + b, 2, b=3) == 5


def test_exceptions_propagate_and_worker_survives(worker):
    def boom():
        raise ValueError("bad node")

    with pytest.raises(ValueError, match="bad node"):
        worker.run(boom)
    assert worker.run(lambda: "still alive") == "still alive"


def test_concurrent_callers_are_serialised(worker):
    in_flight = 0
    max_in_flight = 0
    lock = threading.Lock()

    def slow():
        nonlocal in_flight, max_in_flight
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        time.sleep(0.01)
        with lock:
            in_flight -= 1

    callers = [threading.Thread(target=worker.run, args=(slow,)) for _ in range(8)]
    for t in callers:
        t.start()
    for t in callers:
        t.join()
    assert max_in_flight == 1


def test_nested_call_from_worker_thread_does_not_deadlock(worker):
    assert worker.run(lambda: worker.run(lambda: 7) + 1) == 8


def test_load_profile_runs_on_worker_thread(worker, monkeypatch):
    import aiida

    seen = {}

    def fake_load_profile(name):
        seen["name"] = name
        seen["thread"] = threading.get_ident()
        return "profile-object"

    monkeypatch.setattr(aiida, "load_profile", fake_load_profile)
    assert worker.load_profile("aiida-tasks") == "profile-object"
    assert seen == {"name": "aiida-tasks", "thread": worker.run(threading.get_ident)}
