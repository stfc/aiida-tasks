"""approve, advance, check, continue, stop, results, chain listing and supersession."""

from __future__ import annotations

import threading

import pytest
from aiida import orm
from core_stubs import (
    MakeTask,
    MakeTaskV2,
    UseTask,
    build_core,
    close_harness,
    finish,
    install_registry,
    make_trajectory,
    si_cubic,
)

from aiida_tasks.models import Envelope, NodeDescriptor, PlanSpec, StepSpec, TaskError
from aiida_tasks.registry import Registry

MP = {"mp-1": si_cubic()}


@pytest.fixture
def harness_factory(aiida_profile, tmp_path, monkeypatch):
    made = []

    def factory(classes, **kwargs):
        harness = build_core(tmp_path, monkeypatch, classes, mp=kwargs.pop("mp", MP), **kwargs)
        made.append(harness)
        return harness

    yield factory
    for harness in made:
        close_harness(harness)


def two_step(frames: int = 2, **make_inputs) -> PlanSpec:
    inputs = {"structure": {"mp_id": "mp-1"}, "frames": frames, **make_inputs}
    return PlanSpec(
        steps=[
            StepSpec(task_id="stub.make.v1", inputs=inputs),
            StepSpec(
                task_id="stub.use.v1",
                inputs={"trajectory": {"from_step": 0, "output": "traj_output"}},
            ),
        ]
    )


def one_step(**make_inputs) -> PlanSpec:
    return PlanSpec(
        steps=[
            StepSpec(
                task_id="stub.make.v1",
                inputs={"structure": {"mp_id": "mp-1"}, **make_inputs},
            )
        ]
    )


def finish_step(harness, uuid, *, n_frames: int = 2, **kwargs) -> None:
    def go():
        outputs = {"traj_output": make_trajectory(n_frames)} if n_frames else {}
        finish(orm.load_node(uuid=uuid), outputs=outputs, **kwargs)

    harness.run(go)


def node_extras(harness, uuid) -> dict:
    """Our extras only: AiiDA adds `_aiida_*` keys when it stores a node."""
    extras = harness.run(lambda: dict(orm.load_node(uuid=uuid).base.extras.all))
    return {k: v for k, v in extras.items() if not k.startswith("_aiida")}


def states(response) -> list[str]:
    return [s.state for s in response.steps]


def test_approve_refused_when_a_pinned_version_changed(harness_factory, monkeypatch):
    harness = harness_factory([MakeTask])
    proposed = harness.core.propose_run(one_step())

    install_registry(monkeypatch, MakeTask, MakeTaskV2)
    harness.core.registry = Registry()

    with pytest.raises(TaskError) as excinfo:
        harness.core.approve(proposed.plan_id)
    assert excinfo.value.status == 409
    assert excinfo.value.issues[0].code == "task_version_changed"
    assert harness.core.store.get(proposed.plan_id).state == "awaiting_approval"
    assert harness.submitter.calls == []


def test_approve_twice_is_refused(harness_factory):
    harness = harness_factory([MakeTask])
    proposed = harness.core.propose_run(one_step())
    harness.core.approve(proposed.plan_id)
    with pytest.raises(TaskError) as excinfo:
        harness.core.approve(proposed.plan_id)
    assert excinfo.value.status == 409


def test_approve_creates_structure_node_and_submits_with_it(harness_factory):
    harness = harness_factory([MakeTask])
    proposed = harness.core.propose_run(one_step())
    assert harness.core.store.get(proposed.plan_id).structure["0"].get("node_uuid") is None

    response = harness.core.approve(proposed.plan_id)

    stored = harness.core.store.get(proposed.plan_id)
    node_uuid = stored.structure["0"]["node_uuid"]
    assert stored.structure["0"]["source"] == {"mp_id": "mp-1"}
    assert response.state == "running"
    assert states(response) == ["waiting"]

    assert len(harness.submitter.calls) == 1
    call = harness.submitter.calls[0]
    assert call.builder["structure"].uuid == node_uuid
    assert call.thread == "aiida-worker"
    assert harness.mp_threads and set(harness.mp_threads) == {"aiida-worker"}

    def describe(uuid):
        node = orm.load_node(uuid=uuid)
        return (
            isinstance(node, orm.StructureData),
            len(node.get_ase()),
            node.base.extras.get("plan_id"),
        )

    assert harness.run(describe, node_uuid) == (True, 8, proposed.plan_id)


def test_approve_reuses_a_uuid_structure_at_default_supercell(harness_factory):
    harness = harness_factory([MakeTask])
    node_uuid = harness.run(lambda: _stored(orm.StructureData(ase=si_cubic())).uuid)
    proposed = harness.core.propose_run(
        PlanSpec(
            steps=[StepSpec(task_id="stub.make.v1", inputs={"structure": {"uuid": node_uuid}})]
        )
    )
    harness.core.approve(proposed.plan_id)
    assert harness.core.store.get(proposed.plan_id).structure["0"]["node_uuid"] == node_uuid


def test_approve_creates_a_new_node_for_a_uuid_structure_with_a_supercell(harness_factory):
    big = {"tasks": {"stub.make.v1": {"targets": ["local"], "default": "local", "max_natoms": 64}}}
    harness = harness_factory([MakeTask], policy=big)
    node_uuid = harness.run(lambda: _stored(orm.StructureData(ase=si_cubic())).uuid)
    proposed = harness.core.propose_run(
        PlanSpec(
            steps=[
                StepSpec(
                    task_id="stub.make.v1",
                    inputs={"structure": {"uuid": node_uuid}, "supercell": [2, 1, 1]},
                )
            ]
        )
    )
    harness.core.approve(proposed.plan_id)
    new_uuid = harness.core.store.get(proposed.plan_id).structure["0"]["node_uuid"]
    assert new_uuid != node_uuid
    assert harness.run(lambda: len(orm.load_node(uuid=new_uuid).get_ase())) == 16


def test_concurrent_approve_and_advance_submit_the_first_step_once(harness_factory):
    harness = harness_factory([MakeTask])
    proposed = harness.core.propose_run(one_step())
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def approve():
        barrier.wait()
        try:
            harness.core.approve(proposed.plan_id)
        except BaseException as exc:
            errors.append(exc)

    def advance():
        barrier.wait()
        for _ in range(20):
            harness.core.advance(proposed.plan_id)

    threads = [threading.Thread(target=approve), threading.Thread(target=advance)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)

    assert errors == []
    assert len(harness.submitter.calls) == 1
    for _ in range(5):
        harness.core.advance(proposed.plan_id)
    assert len(harness.submitter.calls) == 1


def test_submitted_node_has_plan_extras_and_correlation_id(harness_factory):
    harness = harness_factory([MakeTask])
    proposed = harness.core.propose_run(
        PlanSpec(
            steps=[StepSpec(task_id="stub.make.v1", inputs={"structure": {"mp_id": "mp-1"}})],
            correlation_id="corr-xyz",
        )
    )
    response = harness.core.approve(proposed.plan_id)

    uuid = harness.submitter.calls[0].uuid
    assert response.steps[0].process_uuid == uuid
    assert node_extras(harness, uuid) == {
        "plan_id": proposed.plan_id,
        "step": 0,
        "correlation_id": "corr-xyz",
        "task_id": "stub.make.v1",
    }
    assert response.correlation_id == "corr-xyz"


def test_pause_on_false_flag_then_continue_submits_the_next_step(harness_factory):
    harness = harness_factory([MakeTask, UseTask])
    proposed = harness.core.propose_run(two_step())
    harness.core.approve(proposed.plan_id)
    step0_uuid = harness.core.store.get(proposed.plan_id).step_pids[0]
    finish_step(harness, step0_uuid, flag_ok=False)

    paused = harness.core.check(proposed.plan_id)
    assert paused.state == "paused"
    assert "value_ok" in paused.pause_reason
    assert states(paused) == ["finished", "created"]
    assert paused.steps[0].failed_flags == ["value_ok"]
    assert paused.steps[0].envelope.task_id == "stub.make.v1"
    assert len(harness.submitter.calls) == 1

    with pytest.raises(TaskError) as missing:
        harness.core.continue_(proposed.plan_id)
    assert missing.value.status == 409
    assert missing.value.issues[0].code == "flags_not_overridden"

    with pytest.raises(TaskError) as bogus:
        harness.core.continue_(proposed.plan_id, ["completed"])
    assert bogus.value.status == 422

    resumed = harness.core.continue_(proposed.plan_id, ["value_ok"])
    assert resumed.pause_reason is None
    assert states(resumed) == ["finished", "waiting"]
    assert len(harness.submitter.calls) == 2
    traj_uuid = harness.run(lambda: orm.load_node(uuid=step0_uuid).outputs.traj_output.uuid)
    assert harness.submitter.calls[1].builder["trajectory"].uuid == traj_uuid
    assert harness.core.store.get(proposed.plan_id).approved_flags_overridden == [
        {"step": 0, "flag": "value_ok"}
    ]


def test_partial_failure_pauses_and_needs_the_override_to_continue(harness_factory):
    harness = harness_factory([MakeTask, UseTask])
    proposed = harness.core.propose_run(two_step())
    harness.core.approve(proposed.plan_id)
    step0_uuid = harness.core.store.get(proposed.plan_id).step_pids[0]
    finish_step(harness, step0_uuid, exit_status=301)

    paused = harness.core.check(proposed.plan_id)
    assert paused.state == "paused"
    assert "partial failure" in paused.pause_reason
    assert paused.steps[0].state == "failed"
    assert paused.steps[0].failed_flags == ["no_partial_failure"]

    with pytest.raises(TaskError) as excinfo:
        harness.core.continue_(proposed.plan_id)
    assert excinfo.value.issues[0].code == "flags_not_overridden"

    resumed = harness.core.continue_(proposed.plan_id, ["no_partial_failure"])
    assert states(resumed) == ["finished", "waiting"]
    assert len(harness.submitter.calls) == 2


def test_failed_step_without_partial_exit_fails_the_plan(harness_factory):
    harness = harness_factory([MakeTask, UseTask])
    proposed = harness.core.propose_run(two_step())
    harness.core.approve(proposed.plan_id)
    finish_step(harness, harness.core.store.get(proposed.plan_id).step_pids[0], exit_status=1)

    response = harness.core.check(proposed.plan_id)
    assert response.state == "failed"
    assert response.pause_reason is None
    assert len(harness.submitter.calls) == 1
    with pytest.raises(TaskError) as excinfo:
        harness.core.continue_(proposed.plan_id, [])
    assert excinfo.value.status == 409


def test_real_feff_job_count_above_the_approved_count_pauses(harness_factory):
    harness = harness_factory([MakeTask, UseTask])
    proposed = harness.core.propose_run(two_step(frames=2))
    harness.core.approve(proposed.plan_id)
    assert harness.core.store.get(proposed.plan_id).resolved[1]["predicted"]["n_feff_jobs"] == 2
    finish_step(harness, harness.core.store.get(proposed.plan_id).step_pids[0], n_frames=5)

    response = harness.core.check(proposed.plan_id)
    assert response.state == "paused"
    assert "5 FEFF jobs" in response.pause_reason
    assert "2 were approved" in response.pause_reason
    assert states(response) == ["finished", "created"]
    assert len(harness.submitter.calls) == 1


def test_stop_kills_the_running_step_and_nothing_more_is_submitted(harness_factory):
    harness = harness_factory([MakeTask, UseTask])
    proposed = harness.core.propose_run(two_step())
    harness.core.approve(proposed.plan_id)
    step0_uuid = harness.core.store.get(proposed.plan_id).step_pids[0]

    stopped = harness.core.stop(proposed.plan_id)
    assert stopped.state == "stopped"
    assert harness.killed == [[step0_uuid]]
    assert harness.core.store.get(proposed.plan_id).stop_requested is True

    finish_step(harness, step0_uuid)
    harness.core.advance(proposed.plan_id)
    assert len(harness.submitter.calls) == 1
    assert harness.core.check(proposed.plan_id).state == "stopped"


def test_stop_on_a_finished_plan_is_refused(harness_factory):
    harness = harness_factory([MakeTask])
    proposed = harness.core.propose_run(one_step())
    harness.core.approve(proposed.plan_id)
    finish_step(harness, harness.core.store.get(proposed.plan_id).step_pids[0])
    assert harness.core.check(proposed.plan_id).state == "finished"

    with pytest.raises(TaskError) as excinfo:
        harness.core.stop(proposed.plan_id)
    assert excinfo.value.status == 409
    assert harness.killed == []


def test_stop_survives_a_failing_killer_and_is_recorded(harness_factory):
    def broken(processes):
        raise RuntimeError("broker unreachable")

    harness = harness_factory([MakeTask], killer=broken)
    proposed = harness.core.propose_run(one_step())
    harness.core.approve(proposed.plan_id)

    stopped = harness.core.stop(proposed.plan_id)
    assert stopped.state == "stopped"
    kinds = [e["kind"] for e in harness.core.store.events(proposed.plan_id)]
    assert "kill_failed" in kinds


def test_crash_between_submit_and_record_is_recovered_without_a_second_submit(
    harness_factory, monkeypatch
):
    harness = harness_factory([MakeTask])
    proposed = harness.core.propose_run(one_step())

    original_update = harness.core.store.update
    lost = {"armed": True}

    def losing_update(plan_id, /, **changes):
        if lost["armed"] and "step_pids" in changes:
            lost["armed"] = False
            raise RuntimeError("plan store lost the write")
        return original_update(plan_id, **changes)

    monkeypatch.setattr(harness.core.store, "update", losing_update)
    with pytest.raises(RuntimeError, match="lost the write"):
        harness.core.approve(proposed.plan_id)
    assert len(harness.submitter.calls) == 1
    assert harness.core.store.get(proposed.plan_id).step_pids == [None]

    summary = harness.core.reconcile()
    assert summary["errors"] == {}
    assert len(harness.submitter.calls) == 1
    recorded = harness.core.store.get(proposed.plan_id).step_pids
    assert recorded == [harness.submitter.calls[0].uuid]
    assert "recovered" in [e["kind"] for e in harness.core.store.events(proposed.plan_id)]


def test_get_result_for_a_task_node_returns_its_envelope(harness_factory):
    harness = harness_factory([MakeTask])
    proposed = harness.core.propose_run(one_step())
    harness.core.approve(proposed.plan_id)
    uuid = harness.submitter.calls[0].uuid
    finish_step(harness, uuid)

    envelope = harness.core.get_result(uuid)
    assert isinstance(envelope, Envelope)
    assert envelope.task_id == "stub.make.v1"
    assert envelope.status == "finished"
    assert envelope.pk == harness.run(lambda: orm.load_node(uuid=uuid).pk)
    assert envelope.flags["value_ok"] is True


def test_get_result_for_a_hand_built_finished_node(harness_factory):
    harness = harness_factory([MakeTask])

    def build():
        node = orm.CalcJobNode()
        node.base.extras.set("task_id", "stub.make.v1")
        node.store()
        finish(node)
        return node.uuid

    uuid = harness.run(build)
    envelope = harness.core.get_result(uuid)
    assert isinstance(envelope, Envelope)
    assert envelope.exit["code"] == 0
    assert envelope.task_version == 1


def test_get_result_for_other_nodes_is_a_descriptor(harness_factory):
    harness = harness_factory([MakeTask])
    uuid = harness.run(lambda: _stored(orm.Int(7)).uuid)
    result = harness.core.get_result(uuid)
    assert isinstance(result, NodeDescriptor)
    assert result.uuid == uuid
    assert result.type == "data.core.int.Int"
    assert result.producer is None


def test_get_result_unknown_uuid_is_404(harness_factory):
    harness = harness_factory([MakeTask])
    with pytest.raises(TaskError) as excinfo:
        harness.core.get_result("00000000-0000-0000-0000-000000000000")
    assert excinfo.value.status == 404


def test_list_chains_filters_by_state_task_active_and_since(harness_factory):
    harness = harness_factory([MakeTask, UseTask])
    awaiting = harness.core.propose_run(one_step(frames=3))
    running = harness.core.propose_run(two_step())
    harness.core.approve(running.plan_id)
    done = harness.core.propose_run(one_step())
    harness.core.approve(done.plan_id)
    finish_step(harness, harness.core.store.get(done.plan_id).step_pids[0])
    harness.core.check(done.plan_id)

    everything = {c.plan_id for c in harness.core.list_chains()}
    assert everything == {awaiting.plan_id, running.plan_id, done.plan_id}
    assert [c.plan_id for c in harness.core.list_chains(states=["finished"])] == [done.plan_id]
    assert {c.plan_id for c in harness.core.list_chains(active=True)} == {
        awaiting.plan_id,
        running.plan_id,
    }
    assert [c.plan_id for c in harness.core.list_chains(task_id="stub.use.v1")] == [running.plan_id]
    since = harness.core.store.get(running.plan_id).created
    assert {c.plan_id for c in harness.core.list_chains(since=since)} == {
        running.plan_id,
        done.plan_id,
    }
    summary = next(c for c in harness.core.list_chains() if c.plan_id == running.plan_id)
    assert summary.task_ids == ["stub.make.v1", "stub.use.v1"]


def test_supersede_is_refused_while_the_old_plan_runs_then_closes_it(harness_factory):
    harness = harness_factory([MakeTask])
    old = harness.core.propose_run(one_step())
    harness.core.approve(old.plan_id)

    new = harness.core.propose_run(
        PlanSpec(
            steps=[
                StepSpec(
                    task_id="stub.make.v1", inputs={"structure": {"mp_id": "mp-1"}, "frames": 4}
                )
            ],
            supersedes=old.plan_id,
        )
    )
    with pytest.raises(TaskError) as excinfo:
        harness.core.approve(new.plan_id)
    assert excinfo.value.status == 409
    assert harness.core.store.get(new.plan_id).state == "awaiting_approval"

    finish_step(harness, harness.core.store.get(old.plan_id).step_pids[0])
    harness.core.approve(new.plan_id)

    closed = harness.core.store.get(old.plan_id)
    assert closed.state == "superseded"
    assert closed.superseded_by == new.plan_id
    assert harness.core.store.get(new.plan_id).supersedes == old.plan_id
    listed = {c.plan_id: c for c in harness.core.list_chains()}
    assert listed[old.plan_id].superseded_by == new.plan_id
    assert harness.core.check(new.plan_id).state == "running"


def test_every_aiida_call_from_the_core_runs_on_the_worker_thread(harness_factory):
    harness = harness_factory([MakeTask, UseTask])
    proposed = harness.core.propose_run(two_step())
    harness.core.approve(proposed.plan_id)
    finish_step(harness, harness.core.store.get(proposed.plan_id).step_pids[0])
    harness.core.check(proposed.plan_id)

    assert {c.thread for c in harness.submitter.calls} == {"aiida-worker"}
    assert set(harness.mp_threads) == {"aiida-worker"}


def _stored(node):
    node.store()
    return node
