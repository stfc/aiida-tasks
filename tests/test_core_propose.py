"""propose_run and get_proposal: validation, policy, references, and nothing stored on rejection."""

from __future__ import annotations

import pytest
from aiida import orm
from ase.build import bulk
from core_stubs import (
    MakeTask,
    NoopTask,
    UseTask,
    build_core,
    close_harness,
    make_trajectory,
    si_cubic,
)
from pymatgen.core import Lattice, Structure

from aiida_tasks.models import PlanSpec, StepSpec, TaskError
from aiida_tasks.tasks.exafs_ensemble import ExafsEnsembleTask
from aiida_tasks.tasks.md_mlip import MdMlipTask

MP_OK = {"mp-1": si_cubic()}
MAKE = {"task_id": "stub.make.v1", "inputs": {"structure": {"mp_id": "mp-1"}, "frames": 2}}


@pytest.fixture
def harness_factory(aiida_profile, tmp_path, monkeypatch):
    made = []

    def factory(classes, **kwargs):
        harness = build_core(tmp_path, monkeypatch, classes, **kwargs)
        made.append(harness)
        return harness

    yield factory
    for harness in made:
        close_harness(harness)


def _counts(harness):
    def count():
        return orm.QueryBuilder().append(orm.Node).count()

    return harness.run(count), len(harness.core.store.list())


def _issue_codes(error: TaskError) -> set[str]:
    return {issue.code for issue in error.issues}


def test_search_lists_tasks_with_schemas_and_hides_blocked(harness_factory):
    harness = harness_factory([MakeTask, UseTask])
    core = harness.core

    found = {t.id: t for t in core.search_tasks()}
    assert set(found) == {"stub.make.v1", "stub.use.v1"}
    assert found["stub.make.v1"].input_schema["properties"]["frames"]["default"] == 2
    assert found["stub.make.v1"].outputs["traj_output"] == "TrajectoryData"
    assert [t.id for t in core.search_tasks("USE")] == ["stub.use.v1"]

    core.block_task("stub.use.v1", "janus version mismatch")
    assert [t.id for t in core.search_tasks()] == ["stub.make.v1"]


def test_propose_returns_resolved_plan_and_stores_it(harness_factory):
    harness = harness_factory([MakeTask], mp=MP_OK)
    response = harness.core.propose_run(PlanSpec(steps=[StepSpec(**MAKE)]))

    assert response.state == "awaiting_approval"
    assert response.approve_url == f"http://test.invalid/approve/{response.plan_id}"
    assert response.correlation_id.startswith("corr_")
    step = response.steps[0]
    assert step.version == 1 and step.target == "local"
    assert step.predicted["shapes"]["traj_output"]["n_frames"] == 2
    assert step.predicted["structure"]["natoms"] == 8
    assert response.structure["formula"] == "Si8" and response.structure["step"] == 0
    assert response.taskset_hash == harness.core.registry.taskset_hash

    stored = harness.core.store.get(response.plan_id)
    assert stored.spec["steps"][0]["version"] == 1
    assert stored.structure["0"]["source"] == {"mp_id": "mp-1"}
    assert stored.step_pids == [None]
    assert harness.mp_threads == ["aiida-worker"]


def test_get_proposal_rebuilds_the_view_for_any_state(harness_factory):
    harness = harness_factory([MakeTask], mp=MP_OK)
    proposed = harness.core.propose_run(PlanSpec(steps=[StepSpec(**MAKE)]))

    view = harness.core.get_proposal(proposed.plan_id)
    assert view.plan_id == proposed.plan_id
    assert view.state == "awaiting_approval"
    assert view.steps == proposed.steps
    assert view.structure == proposed.structure
    assert view.policy == harness.core.policy.describe()
    assert view.taskset_hash == proposed.taskset_hash
    assert view.correlation_id == proposed.correlation_id
    assert view.approve_url == proposed.approve_url

    harness.core.store.update(proposed.plan_id, state="stopped")
    assert harness.core.get_proposal(proposed.plan_id).state == "stopped"


def test_get_proposal_unknown_plan_is_404(harness_factory):
    harness = harness_factory([MakeTask])
    with pytest.raises(TaskError) as excinfo:
        harness.core.get_proposal("plan_000000000000")
    assert excinfo.value.status == 404
    assert _issue_codes(excinfo.value) == {"unknown_plan"}


def test_propose_rejects_bad_input_and_stores_nothing(harness_factory):
    harness = harness_factory([MakeTask], mp=MP_OK)
    before = _counts(harness)
    bad = StepSpec(
        task_id="stub.make.v1", inputs={"structure": {"mp_id": "mp-1"}, "frames": "many"}
    )

    with pytest.raises(TaskError) as excinfo:
        harness.core.propose_run(PlanSpec(steps=[bad]))

    assert excinfo.value.status == 422
    assert excinfo.value.issues[0].code == "invalid_input"
    assert excinfo.value.issues[0].field == "steps[0].frames"
    assert _counts(harness) == before


def test_propose_rejects_unknown_task_and_version_with_available_list(harness_factory):
    harness = harness_factory([MakeTask], mp=MP_OK)
    with pytest.raises(TaskError) as unknown:
        harness.core.propose_run(PlanSpec(steps=[StepSpec(task_id="nope.v1", inputs={})]))
    assert _issue_codes(unknown.value) == {"unknown_task"}

    with pytest.raises(TaskError) as version:
        harness.core.propose_run(PlanSpec(steps=[StepSpec(**MAKE, version=9)]))
    assert _issue_codes(version.value) == {"unknown_task_version"}
    assert "[1]" in version.value.issues[0].hint


def test_propose_rejects_policy_violation(harness_factory):
    policy = {
        "tasks": {"stub.make.v1": {"targets": ["local"], "default": "local", "max_natoms": 4}}
    }
    harness = harness_factory([MakeTask], mp=MP_OK, policy=policy)
    before = _counts(harness)

    with pytest.raises(TaskError) as excinfo:
        harness.core.propose_run(PlanSpec(steps=[StepSpec(**MAKE)]))

    assert _issue_codes(excinfo.value) == {"max_natoms_exceeded"}
    assert _counts(harness) == before


def test_propose_rejects_target_the_task_does_not_support(harness_factory):
    harness = harness_factory([MakeTask], mp=MP_OK)
    with pytest.raises(TaskError) as excinfo:
        harness.core.propose_run(PlanSpec(steps=[StepSpec(**MAKE, target="scarf")]))
    assert "target_unsupported" in _issue_codes(excinfo.value)


def test_propose_rejects_partial_occupancy(harness_factory):
    disordered = Structure(Lattice.cubic(4.0), [{"Fe": 0.5, "Co": 0.5}], [[0, 0, 0]])
    harness = harness_factory([MakeTask], mp={"mp-99": disordered})
    before = _counts(harness)

    with pytest.raises(TaskError) as excinfo:
        harness.core.propose_run(
            PlanSpec(
                steps=[StepSpec(task_id="stub.make.v1", inputs={"structure": {"mp_id": "mp-99"}})]
            )
        )

    assert _issue_codes(excinfo.value) == {"partial_occupancy"}
    assert _counts(harness) == before


def test_propose_rejects_zero_cells_from_a_non_periodic_md_run(harness_factory):
    non_periodic = bulk("Si", "diamond", a=5.43, cubic=True)
    non_periodic.pbc = False
    harness = harness_factory(
        [MdMlipTask, ExafsEnsembleTask],
        mp={"mp-98": non_periodic},
        policy={
            "tasks": {
                "md.mlip.v1": {"targets": ["local"], "default": "local"},
                "exafs.ensemble.v1": {"targets": ["local"], "default": "local"},
            },
            "models": {
                "mace-mp-0-medium": {"family": "mace", "licence": "MIT", "hosted_use_allowed": True}
            },
        },
    )
    before = _counts(harness)
    plan = PlanSpec(
        steps=[
            StepSpec(task_id="md.mlip.v1", inputs={"structure": {"mp_id": "mp-98"}}),
            StepSpec(
                task_id="exafs.ensemble.v1",
                inputs={
                    "trajectory": {"from_step": 0, "output": "traj_output"},
                    "absorber": "Si",
                    "edge": "K",
                },
            ),
        ]
    )

    with pytest.raises(TaskError) as excinfo:
        harness.core.propose_run(plan)

    assert "zero_cells" in _issue_codes(excinfo.value)
    assert _counts(harness) == before


def test_propose_rejects_wrong_type_step_reference(harness_factory):
    harness = harness_factory([MakeTask, UseTask], mp=MP_OK)
    wrong_type = PlanSpec(
        steps=[
            StepSpec(**MAKE),
            StepSpec(
                task_id="stub.use.v1", inputs={"trajectory": {"from_step": 0, "output": "result"}}
            ),
        ]
    )
    with pytest.raises(TaskError) as excinfo:
        harness.core.propose_run(wrong_type)
    assert _issue_codes(excinfo.value) == {"wrong_output_type"}
    assert "traj_output" in excinfo.value.issues[0].hint


def test_propose_rejects_unknown_port_and_forward_reference(harness_factory):
    harness = harness_factory([MakeTask, UseTask], mp=MP_OK)
    unknown_port = PlanSpec(
        steps=[
            StepSpec(**MAKE),
            StepSpec(
                task_id="stub.use.v1", inputs={"trajectory": {"from_step": 0, "output": "nope"}}
            ),
        ]
    )
    with pytest.raises(TaskError) as excinfo:
        harness.core.propose_run(unknown_port)
    assert _issue_codes(excinfo.value) == {"unknown_output_port"}
    assert "traj_output" in excinfo.value.issues[0].hint

    forward = PlanSpec(
        steps=[
            StepSpec(
                task_id="stub.use.v1",
                inputs={"trajectory": {"from_step": 1, "output": "traj_output"}},
            ),
            StepSpec(**MAKE),
        ]
    )
    with pytest.raises(TaskError) as excinfo:
        harness.core.propose_run(forward)
    assert _issue_codes(excinfo.value) == {"step_ref_not_earlier"}


def test_propose_accepts_a_node_uuid_reference_and_checks_its_type(harness_factory):
    harness = harness_factory([UseTask])
    traj_uuid = harness.run(lambda: _stored(make_trajectory(2)).uuid)
    ok = PlanSpec(
        steps=[StepSpec(task_id="stub.use.v1", inputs={"trajectory": {"uuid": traj_uuid}})]
    )
    response = harness.core.propose_run(ok)
    assert response.steps[0].predicted["n_feff_jobs"] == 2

    wrong_uuid = harness.run(lambda: _stored(orm.Int(3)).uuid)
    with pytest.raises(TaskError) as excinfo:
        harness.core.propose_run(
            PlanSpec(
                steps=[StepSpec(task_id="stub.use.v1", inputs={"trajectory": {"uuid": wrong_uuid}})]
            )
        )
    assert _issue_codes(excinfo.value) == {"wrong_node_type"}


def test_propose_warnings_are_returned_not_rejected(harness_factory):
    harness = harness_factory([MakeTask], mp=MP_OK)
    inputs = {**MAKE["inputs"], "tag": "unusual"}
    response = harness.core.propose_run(
        PlanSpec(steps=[StepSpec(task_id="stub.make.v1", inputs=inputs)])
    )
    assert [w.code for w in response.steps[0].warnings] == ["unusual_tag"]


def test_propose_refused_for_blocked_task(harness_factory):
    harness = harness_factory([MakeTask], mp=MP_OK)
    harness.core.block_task("stub.make.v1", "janus version mismatch")
    with pytest.raises(TaskError) as excinfo:
        harness.core.propose_run(PlanSpec(steps=[StepSpec(**MAKE)]))
    assert _issue_codes(excinfo.value) == {"task_blocked"}


def test_propose_supersedes_must_name_an_existing_plan(harness_factory):
    harness = harness_factory([MakeTask], mp=MP_OK)
    with pytest.raises(TaskError) as excinfo:
        harness.core.propose_run(PlanSpec(steps=[StepSpec(**MAKE)], supersedes="plan_000000000000"))
    assert _issue_codes(excinfo.value) == {"unknown_plan"}


def test_propose_uses_the_supplied_correlation_id(harness_factory):
    harness = harness_factory([NoopTask])
    response = harness.core.propose_run(
        PlanSpec(
            steps=[StepSpec(task_id="stub.noop.v1", inputs={"value": 1})], correlation_id="corr-abc"
        )
    )
    assert response.correlation_id == "corr-abc"


def _stored(node):
    node.store()
    return node
