"""Execution: submission with extras, pauses and overrides, fingerprints, slots, stop, recovery."""

from __future__ import annotations

import threading

import pytest
from aiida import orm
from aiida.engine import ProcessState
from stubs import (
    INVESTIGATION,
    PARTIAL_EXIT,
    POLICY,
    FlagsTask,
    NoopTask,
    StructureConsumer,
    StructureProducer,
    TrajectoryConsumer,
    TrajectoryProducer,
    build_execution_harness,
    close_harness,
    finish,
    make_policy,
    make_registry,
    make_trajectory,
    si_cubic,
)

from aiida_tasks.models import Envelope, PlanSpec, StepSpec, TaskError
from aiida_tasks.plans import PlanRecord

MP = {"mp-1": si_cubic()}
WORKER = "aiida-worker"
ONE_SLOT = {"targets": {"local": {"computer": "localhost", "max_concurrent": 1}}}


@pytest.fixture
def harness_factory(aiida_profile, tmp_path):
    made = []

    def factory(classes, **kwargs):
        subdir = tmp_path / f"exec{len(made)}"
        subdir.mkdir()
        kwargs.setdefault("mp", MP)
        harness = build_execution_harness(subdir, classes, **kwargs)
        made.append(harness)
        return harness

    yield factory
    for harness in made:
        close_harness(harness)


def noop(value: int = 1, **extra) -> StepSpec:
    return StepSpec(task_id="stub.noop.v1", version=1, inputs={"value": value, **extra})


def one_step(correlation_id: str | None = None) -> PlanSpec:
    return PlanSpec(investigation=INVESTIGATION, steps=[noop()], correlation_id=correlation_id)


def two_steps() -> PlanSpec:
    return PlanSpec(
        investigation=INVESTIGATION,
        steps=[
            noop(1),
            StepSpec(
                task_id="stub.noop.v1",
                version=1,
                inputs={"value": 2, "reference": {"step": 0, "output": "result"}},
            ),
        ],
    )


def propose_and_approve(harness, spec: PlanSpec):
    proposed = harness.api.propose_run(spec)
    return proposed, harness.api.approve(proposed.plan_id)


def pid(harness, plan_id: str, index: int = 0) -> str:
    return harness.plans.get(plan_id).step_refs[index]


def finish_step(harness, uuid: str, *, outputs=None, **kwargs) -> None:
    def go():
        finish(orm.load_node(uuid=uuid), outputs=outputs() if outputs else {}, **kwargs)

    harness.run(go)


def int_output():
    return {"result": orm.Int(2)}


def node_extras(harness, uuid: str) -> dict:
    """Our extras only: AiiDA adds `_aiida_*` keys when it stores a node."""
    extras = harness.run(lambda: dict(orm.load_node(uuid=uuid).base.extras.all))
    return {k: v for k, v in extras.items() if not k.startswith("_aiida")}


def kinds(harness, plan_id: str) -> list[str]:
    return [e["kind"] for e in harness.plans.events(plan_id)]


def states(response) -> list[str]:
    return [s.state for s in response.steps]


# ---- submission ------------------------------------------------------------------------


def test_submitted_process_carries_plan_extras_and_task_version(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, response = propose_and_approve(harness, one_step("corr-xyz"))

    call = harness.submitter.calls[0]
    assert response.steps[0].process_uuid == call.uuid
    extras = node_extras(harness, call.uuid)
    assert {key: extras[key] for key in ("plan_id", "step", "correlation_id")} == {
        "plan_id": proposed.plan_id,
        "step": 0,
        "correlation_id": "corr-xyz",
    }
    assert (extras["task_id"], extras["task_version"]) == ("stub.noop.v1", 1)
    assert response.correlation_id == "corr-xyz"


def test_every_aiida_call_from_execution_runs_on_the_worker_thread(harness_factory):
    harness = harness_factory([NoopTask])
    _, response = propose_and_approve(harness, one_step())
    finish_step(harness, harness.submitter.calls[0].uuid)
    harness.api.check(response.plan_id)

    assert {c.thread for c in harness.submitter.calls} == {WORKER}


def test_concurrent_approve_and_advance_submit_the_first_step_once(harness_factory):
    harness = harness_factory([NoopTask])
    proposed = harness.api.propose_run(one_step())
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def approve():
        barrier.wait()
        try:
            harness.api.approve(proposed.plan_id)
        except BaseException as exc:
            errors.append(exc)

    def advance():
        barrier.wait()
        for _ in range(20):
            harness.api.advance(proposed.plan_id)

    threads = [threading.Thread(target=approve), threading.Thread(target=advance)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)

    assert errors == []
    assert len(harness.submitter.calls) == 1
    for _ in range(5):
        harness.api.advance(proposed.plan_id)
    assert len(harness.submitter.calls) == 1


def test_a_step_is_submitted_only_after_the_previous_one_finishes(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, _ = propose_and_approve(harness, two_steps())
    assert len(harness.submitter.calls) == 1

    finish_step(harness, pid(harness, proposed.plan_id), outputs=int_output)
    response = harness.api.advance(proposed.plan_id)

    assert states(response) == ["finished", "waiting"]
    assert len(harness.submitter.calls) == 2


def test_check_reports_without_submitting_or_writing_and_advance_submits(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, _ = propose_and_approve(harness, two_steps())
    finish_step(harness, pid(harness, proposed.plan_id), outputs=int_output)
    plan_before = harness.plans.get(proposed.plan_id)
    events_before = harness.plans.events(proposed.plan_id)

    response = harness.api.check(proposed.plan_id)

    assert states(response) == ["finished", "created"]
    assert harness.plans.get(proposed.plan_id) == plan_before
    assert harness.plans.events(proposed.plan_id) == events_before
    assert len(harness.submitter.calls) == 1

    harness.api.advance(proposed.plan_id)
    assert len(harness.submitter.calls) == 2
    assert kinds(harness, proposed.plan_id).count("submitted") == 2
    assert pid(harness, proposed.plan_id, 1) == harness.submitter.calls[1].uuid


def test_finished_step_reports_an_envelope(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, response = propose_and_approve(harness, one_step())
    finish_step(harness, response.steps[0].process_uuid)

    status = harness.api.check(proposed.plan_id)

    assert status.state == "finished"
    envelope = status.steps[0].envelope
    assert isinstance(envelope, Envelope)
    assert envelope.task_id == "stub.noop.v1"
    assert envelope.flags["value_ok"] is True


# ---- pauses, overrides and failures ----------------------------------------------------


def test_false_flag_pauses_and_continue_with_the_override_submits_the_next_step(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, _ = propose_and_approve(harness, two_steps())
    finish_step(harness, pid(harness, proposed.plan_id), flag_ok=False, outputs=int_output)

    paused = harness.api.advance(proposed.plan_id)
    assert paused.state == "paused"
    assert paused.pause_code == "flags"
    assert "value_ok" in paused.pause_reason
    assert states(paused) == ["finished", "created"]
    assert paused.steps[0].failed_flags == ["value_ok"]
    assert len(harness.submitter.calls) == 1

    with pytest.raises(TaskError) as missing:
        harness.api.continue_(proposed.plan_id)
    assert missing.value.status == 409
    assert missing.value.issues[0].code == "flags_not_overridden"

    with pytest.raises(TaskError) as bogus:
        harness.api.continue_(proposed.plan_id, ["completed"])
    assert bogus.value.status == 422

    resumed = harness.api.continue_(proposed.plan_id, ["value_ok"])
    assert resumed.pause_reason is None
    assert resumed.pause_code is None
    assert states(resumed) == ["finished", "waiting"]
    assert len(harness.submitter.calls) == 2
    assert harness.plans.get(proposed.plan_id).approved_flags_overridden == [
        {"step": 0, "flag": "value_ok"}
    ]


def partial_chain(harness, **finish_kwargs):
    proposed, _ = propose_and_approve(
        harness,
        PlanSpec(
            investigation=INVESTIGATION,
            steps=[StepSpec(task_id="stub.flags.v1", version=1, inputs={"value": 1}), noop(2)],
        ),
    )
    finish_step(harness, pid(harness, proposed.plan_id), exit_status=PARTIAL_EXIT, **finish_kwargs)
    harness.api.advance(proposed.plan_id)
    return proposed.plan_id


def test_partial_exit_pauses_and_continue_with_the_partial_override_resumes(harness_factory):
    harness = harness_factory([FlagsTask, NoopTask])
    plan_id = partial_chain(harness)

    paused = harness.api.check(plan_id)
    assert paused.state == "paused"
    assert paused.pause_code == "flags"
    assert "partial failure" in paused.pause_reason
    assert "['partial_outcome']" in paused.pause_reason
    assert paused.steps[0].failed_flags == ["partial_outcome"]
    assert len(harness.submitter.calls) == 1

    with pytest.raises(TaskError) as excinfo:
        harness.api.continue_(plan_id)
    assert excinfo.value.status == 409
    assert excinfo.value.issues[0].code == "flags_not_overridden"
    assert len(harness.submitter.calls) == 1

    resumed = harness.api.continue_(plan_id, ["partial_outcome"])
    assert resumed.pause_reason is None
    assert states(resumed) == ["finished", "waiting"]
    assert len(harness.submitter.calls) == 2
    assert harness.plans.get(plan_id).approved_flags_overridden == [
        {"step": 0, "flag": "partial_outcome"}
    ]


def test_a_partial_exit_with_a_false_flag_needs_both_overrides(harness_factory):
    harness = harness_factory([FlagsTask, NoopTask])
    plan_id = partial_chain(harness, flag_ok=False)

    paused = harness.api.check(plan_id)
    assert paused.state == "paused"
    assert "['partial_outcome', 'value_ok']" in paused.pause_reason

    with pytest.raises(TaskError) as partial_only:
        harness.api.continue_(plan_id, ["partial_outcome"])
    assert partial_only.value.status == 409
    assert partial_only.value.issues[0].code == "flags_not_overridden"

    resumed = harness.api.continue_(plan_id, ["partial_outcome", "value_ok"])
    assert states(resumed) == ["finished", "waiting"]
    assert len(harness.submitter.calls) == 2


def test_failed_step_without_a_partial_exit_fails_the_plan(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, _ = propose_and_approve(harness, two_steps())
    finish_step(harness, pid(harness, proposed.plan_id), exit_status=1)

    response = harness.api.check(proposed.plan_id)
    assert response.state == "failed"
    assert response.pause_reason is None
    assert len(harness.submitter.calls) == 1
    with pytest.raises(TaskError) as excinfo:
        harness.api.continue_(proposed.plan_id, [])
    assert excinfo.value.status == 409


def test_a_killed_step_fails_the_plan(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, _ = propose_and_approve(harness, two_steps())
    uuid = pid(harness, proposed.plan_id)
    harness.run(lambda: orm.load_node(uuid=uuid).set_process_state(ProcessState.KILLED))

    assert harness.api.check(proposed.plan_id).state == "failed"
    assert len(harness.submitter.calls) == 1


# ---- fingerprints ----------------------------------------------------------------------


def test_fingerprint_change_after_approval_pauses_at_advance_and_submits_nothing(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, _ = propose_and_approve(harness, two_steps())
    finish_step(harness, pid(harness, proposed.plan_id), outputs=int_output)

    harness.execution.registry = make_registry(NoopTask, dist_version="2.0")
    response = harness.api.advance(proposed.plan_id)

    assert response.state == "paused"
    assert response.pause_code == "fingerprint_changed"
    assert "propose_run again" in response.pause_reason
    assert len(harness.submitter.calls) == 1


# ---- per-target concurrency ------------------------------------------------------------


def test_a_second_plan_on_a_busy_target_is_held_then_released(harness_factory):
    harness = harness_factory([NoopTask], settings_overrides=ONE_SLOT)
    first_proposed, first = propose_and_approve(harness, one_step())
    second_proposed, second = propose_and_approve(harness, one_step())

    assert first.queued is False
    assert first.steps[0].state == "waiting"
    assert second.state == "running"
    assert second.steps[0].state == "created"
    assert second.steps[0].process_uuid is None
    assert second.queued is True
    assert second.queued_reason == "waiting for a free local compute slot (1/1 busy)"
    assert second.pause_reason is None
    assert len(harness.submitter.calls) == 1

    finish_step(harness, pid(harness, first_proposed.plan_id))
    summary = harness.api.reconcile()
    assert summary["errors"] == {}
    assert [c.extras["plan_id"] for c in harness.submitter.calls] == [
        first_proposed.plan_id,
        second_proposed.plan_id,
    ]
    released = harness.api.check(second_proposed.plan_id)
    assert released.queued is False
    assert released.steps[0].state == "waiting"


def test_the_queued_event_is_recorded_once(harness_factory):
    harness = harness_factory([NoopTask], settings_overrides=ONE_SLOT)
    propose_and_approve(harness, one_step())
    second_proposed, _ = propose_and_approve(harness, one_step())
    for _ in range(3):
        harness.api.check(second_proposed.plan_id)
        harness.api.reconcile()
    assert kinds(harness, second_proposed.plan_id).count("queued") == 1


def test_an_unlimited_target_never_holds_a_step(harness_factory):
    unlimited = {"targets": {"local": {"computer": "localhost"}}}
    harness = harness_factory([NoopTask], settings_overrides=unlimited)
    responses = [propose_and_approve(harness, one_step())[1] for _ in range(4)]
    assert all(r.queued is False for r in responses)
    assert len(harness.submitter.calls) == 4


def test_a_stopped_queued_plan_submits_nothing_more(harness_factory):
    harness = harness_factory([NoopTask], settings_overrides=ONE_SLOT)
    first_proposed, _ = propose_and_approve(harness, one_step())
    second_proposed, _ = propose_and_approve(harness, one_step())

    stopped = harness.api.stop(second_proposed.plan_id)
    assert stopped.state == "stopped"
    assert stopped.queued is False
    assert harness.killed == []

    finish_step(harness, pid(harness, first_proposed.plan_id))
    harness.api.reconcile()
    assert len(harness.submitter.calls) == 1


# ---- stop ------------------------------------------------------------------------------


def test_stop_kills_the_running_step_and_nothing_more_is_submitted(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, _ = propose_and_approve(harness, two_steps())
    step0 = pid(harness, proposed.plan_id)

    stopped = harness.api.stop(proposed.plan_id)
    assert stopped.state == "stopped"
    assert harness.killed == [[step0]]
    assert harness.plans.get(proposed.plan_id).stop_requested is True

    finish_step(harness, step0, outputs=int_output)
    harness.api.advance(proposed.plan_id)
    assert len(harness.submitter.calls) == 1
    assert harness.api.check(proposed.plan_id).state == "stopped"


def test_stop_on_a_finished_plan_is_refused(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, _ = propose_and_approve(harness, one_step())
    finish_step(harness, pid(harness, proposed.plan_id))
    assert harness.api.check(proposed.plan_id).state == "finished"

    with pytest.raises(TaskError) as excinfo:
        harness.api.stop(proposed.plan_id)
    assert excinfo.value.status == 409
    assert harness.killed == []


def test_stop_survives_a_failing_killer_and_is_recorded(harness_factory):
    def broken(processes):
        raise RuntimeError("broker unreachable")

    harness = harness_factory([NoopTask], killer=broken)
    proposed, _ = propose_and_approve(harness, one_step())

    stopped = harness.api.stop(proposed.plan_id)
    assert stopped.state == "stopped"
    assert "kill_failed" in kinds(harness, proposed.plan_id)


# ---- daemon ----------------------------------------------------------------------------


def test_a_stopped_daemon_marks_live_processes_as_delayed(harness_factory):
    harness = harness_factory(
        [NoopTask],
        settings_overrides={"daemon_check": True},
        daemon_probe=lambda: False,
    )
    proposed, _ = propose_and_approve(harness, one_step())

    assert harness.api.check(proposed.plan_id).delayed is True


def test_daemon_check_off_reports_nothing_delayed(harness_factory):
    harness = harness_factory([NoopTask], daemon_probe=lambda: False)
    proposed, _ = propose_and_approve(harness, one_step())

    assert harness.api.check(proposed.plan_id).delayed is False


# ---- crash recovery --------------------------------------------------------------------


def test_crash_between_submit_and_record_is_recovered_without_a_second_submit(
    harness_factory, monkeypatch
):
    harness = harness_factory([NoopTask])
    proposed = harness.api.propose_run(one_step())

    original_update = harness.plans.update
    lost = {"armed": True}

    def losing_update(plan_id, /, **changes):
        if lost["armed"] and "step_refs" in changes:
            lost["armed"] = False
            raise RuntimeError("plan store lost the write")
        return original_update(plan_id, **changes)

    monkeypatch.setattr(harness.plans, "update", losing_update)
    with pytest.raises(RuntimeError, match="lost the write"):
        harness.api.approve(proposed.plan_id)
    assert len(harness.submitter.calls) == 1
    assert harness.plans.get(proposed.plan_id).step_refs == [None]

    summary = harness.api.reconcile()
    assert summary["errors"] == {}
    assert len(harness.submitter.calls) == 1
    assert harness.plans.get(proposed.plan_id).step_refs == [harness.submitter.calls[0].uuid]
    assert "recovered" in kinds(harness, proposed.plan_id)


# ---- supersession and results ----------------------------------------------------------


def test_a_superseded_plan_keeps_its_state_when_checked_again(harness_factory):
    harness = harness_factory([NoopTask])
    old, _ = propose_and_approve(harness, one_step())
    finish_step(harness, pid(harness, old.plan_id))
    harness.api.check(old.plan_id)
    new = harness.api.propose_run(
        PlanSpec(investigation=INVESTIGATION, steps=[noop(4)], supersedes=old.plan_id),
    )
    harness.api.approve(new.plan_id)

    assert harness.api.check(old.plan_id).state == "superseded"
    assert harness.plans.get(old.plan_id).state == "superseded"


def test_an_unknown_plan_is_404_for_every_run_operation(harness_factory):
    harness = harness_factory([NoopTask])
    for call in (
        lambda: harness.api.check("plan_000000000000"),
        lambda: harness.api.advance("plan_000000000000"),
        lambda: harness.api.continue_("plan_000000000000", None),
        lambda: harness.api.stop("plan_000000000000"),
    ):
        with pytest.raises(TaskError) as excinfo:
            call()
        assert excinfo.value.status == 404
        assert excinfo.value.issues[0].code == "unknown_plan"


def test_is_live_follows_the_recorded_step_processes(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, _ = propose_and_approve(harness, one_step())
    plan: PlanRecord = harness.plans.get(proposed.plan_id)

    assert harness.run(harness.execution.is_live, plan) is True
    finish_step(harness, pid(harness, proposed.plan_id))
    plan = harness.plans.get(proposed.plan_id)
    assert harness.run(harness.execution.is_live, plan) is False


# ---- chained structures (Stage E) ------------------------------------------------------


def produce_structure(harness, uuid: str) -> str:
    """Finish a producer step with a StructureData output; returns that output's uuid."""

    def go():
        node = orm.StructureData(ase=si_cubic())
        finish(orm.load_node(uuid=uuid), outputs={"structure": node})
        return node.uuid

    return harness.run(go)


def test_a_structure_chained_from_an_earlier_step_runs_on_the_derived_supercell(harness_factory):
    harness = harness_factory([StructureProducer, StructureConsumer])
    spec = PlanSpec(
        investigation=INVESTIGATION,
        steps=[
            StepSpec(
                task_id="stub.structure.v1", version=1, inputs={"structure": {"mp_id": "mp-1"}}
            ),
            StepSpec(
                task_id="stub.consume.v1",
                version=1,
                inputs={"structure": {"step": 0, "output": "structure"}, "supercell": [2, 1, 1]},
            ),
        ],
    )
    proposed, approved = propose_and_approve(harness, spec)
    assert states(approved) == ["waiting", "created"]
    assert harness.plans.get(proposed.plan_id).structures["1"]["node_uuid"] is None

    produced = produce_structure(harness, pid(harness, proposed.plan_id))
    response = harness.api.advance(proposed.plan_id)

    assert states(response) == ["finished", "waiting"]
    consumer = harness.submitter.calls[1]
    derived = harness.plans.get(proposed.plan_id).structures["1"]["node_uuid"]
    assert consumer.builder["structure"].uuid == derived
    assert derived != produced

    def provenance(uuid: str):
        node = orm.load_node(uuid=uuid)
        return len(node.get_ase()), node.creator.inputs.structure.uuid

    assert harness.run(provenance, derived) == (16, produced)
    assert consumer.extras["task_version"] == 1


def test_upstream_outputs_that_grow_past_the_approved_count_pause_the_plan_as_differs(
    harness_factory,
):
    policy = make_policy(
        {
            **POLICY["tasks"],
            "stub.trajectory.v1@1": {"targets": ["local"], "default_target": "local"},
            "stub.jobs.v1@1": {"targets": ["local"], "default_target": "local"},
        }
    )
    harness = harness_factory([TrajectoryProducer, TrajectoryConsumer], policy=policy)
    proposed, _ = propose_and_approve(
        harness,
        PlanSpec(
            investigation=INVESTIGATION,
            steps=[
                StepSpec(task_id="stub.trajectory.v1", version=1, inputs={"frames": 2}),
                StepSpec(
                    task_id="stub.jobs.v1",
                    version=1,
                    inputs={"trajectory": {"step": 0, "output": "traj_output"}},
                ),
            ],
        ),
    )
    assert harness.plans.get(proposed.plan_id).resolved[1]["predicted"]["quantities"] == {
        "jobs": 2.0,
        "calcjobs": 2.0,
    }
    finish_step(
        harness,
        pid(harness, proposed.plan_id),
        outputs=lambda: {"traj_output": make_trajectory(5)},
    )

    paused = harness.api.advance(proposed.plan_id)

    assert paused.state == "paused"
    assert paused.pause_code == "differs"
    assert "predicted.jobs" in paused.pause_reason
    assert len(harness.submitter.calls) == 1


def test_a_chained_structure_is_derived_once_across_repeated_advances(harness_factory):
    harness = harness_factory([StructureProducer, StructureConsumer])
    spec = PlanSpec(
        investigation=INVESTIGATION,
        steps=[
            StepSpec(
                task_id="stub.structure.v1", version=1, inputs={"structure": {"mp_id": "mp-1"}}
            ),
            StepSpec(
                task_id="stub.consume.v1",
                version=1,
                inputs={"structure": {"step": 0, "output": "structure"}, "supercell": [2, 1, 1]},
            ),
        ],
    )
    proposed = harness.api.propose_run(spec)
    before = harness.api.check(proposed.plan_id)
    assert [s.structure_uuid for s in before.steps] == [None, None]

    harness.api.approve(proposed.plan_id)
    after_approve = harness.api.check(proposed.plan_id)
    assert after_approve.steps[0].structure_uuid is not None
    assert after_approve.steps[1].structure_uuid is None
    assert isinstance(orm.load_node(uuid=after_approve.steps[0].structure_uuid), orm.StructureData)

    produce_structure(harness, pid(harness, proposed.plan_id))
    harness.api.advance(proposed.plan_id)
    harness.api.advance(proposed.plan_id)
    assert len(harness.submitter.calls) == 2

    after_advance = harness.api.check(proposed.plan_id)
    assert after_advance.steps[1].structure_uuid is not None
    assert isinstance(orm.load_node(uuid=after_advance.steps[1].structure_uuid), orm.StructureData)
