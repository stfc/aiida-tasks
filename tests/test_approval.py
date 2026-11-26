"""Approval evidence and re-approval: the approval node, transport and options at propose, the
`differs` pause and the superseding approval, approver identity and how an approval arrived."""

from __future__ import annotations

import uuid
from typing import ClassVar

import anyio
import pytest
from aiida import orm
from aiida.common.exceptions import NotExistent
from fastapi.testclient import TestClient
from stubs import (
    POLICY,
    NoopTask,
    OptionsTask,
    StructureConsumer,
    TrajectoryConsumer,
    TrajectoryProducer,
    build_execution_harness,
    close_harness,
    ensure_code,
    ensure_investigation_group,
    finish,
    make_policy,
    make_trajectory,
    si_cubic,
)
from test_oauth_and_elicitation import Typist, mcp_over_http
from transport_fakes import make_tokens

from aiida_tasks import approvals
from aiida_tasks.investigations import get_group, group_label
from aiida_tasks.models import ApprovalRecord, Issue, PlanSpec, ResolvedStep, StepSpec, TaskError
from aiida_tasks.transports.http import create_app

TRAJECTORY_POLICY = {
    **POLICY["tasks"],
    "stub.trajectory.v1@1": {"targets": ["local"], "default_target": "local"},
    "stub.jobs.v1@1": {
        "targets": ["local"],
        "default_target": "local",
        "limits": {"jobs": 3},
    },
}
APPROVER = {"Authorization": "Bearer approver-secret"}


@pytest.fixture
def slug():
    """An investigation slug no other test has a Group for: the profile is shared by the session."""
    return f"inv-{uuid.uuid4().hex[:8]}"


@pytest.fixture
def harness_factory(aiida_profile, tmp_path, slug):
    made = []

    def factory(classes, **kwargs):
        subdir = tmp_path / f"approval{len(made)}"
        subdir.mkdir()
        harness = build_execution_harness(subdir, classes, **kwargs)
        harness.run(ensure_investigation_group, slug)
        harness.slug = slug
        made.append(harness)
        return harness

    yield factory
    for harness in made:
        close_harness(harness)


def options_step(value: int = 1, **extra) -> StepSpec:
    return StepSpec(task_id="stub.options.v1", version=1, inputs={"value": value, **extra})


def plan_of(harness, *steps: StepSpec, **kwargs) -> PlanSpec:
    return PlanSpec(investigation=harness.slug, steps=list(steps), **kwargs)


def options_chain(harness) -> PlanSpec:
    return PlanSpec(
        investigation=harness.slug,
        steps=[
            options_step(1),
            options_step(2, reference={"step": 0, "output": "result"}),
            options_step(3, reference={"step": 1, "output": "result"}),
        ],
    )


def propose_and_approve(harness, spec: PlanSpec, **who):
    proposed = harness.api.propose_run(spec)
    return proposed, harness.api.approve(proposed.plan_id, **who)


def pid(harness, plan_id: str, index: int = 0) -> str:
    return harness.plans.get(plan_id).step_refs[index]


def finish_step(harness, uuid: str, *, outputs=None, **kwargs) -> None:
    def go():
        finish(orm.load_node(uuid=uuid), outputs=outputs() if outputs else {}, **kwargs)

    harness.run(go)


def int_output():
    return {"result": orm.Int(2)}


def node_extras(harness, uuid: str) -> dict:
    extras = harness.run(lambda: dict(orm.load_node(uuid=uuid).base.extras.all))
    return {k: v for k, v in extras.items() if not k.startswith("_aiida")}


def node_content(harness, uuid: str) -> dict:
    return harness.run(lambda: orm.load_node(uuid=uuid).get_dict())


def group_members(harness) -> set[str]:
    group = group_label(harness.slug)
    return harness.run(lambda: {n.uuid for n in orm.load_group(label=group).nodes})


def approval_nodes(harness) -> list[str]:
    def query():
        qb = orm.QueryBuilder()
        qb.append(
            orm.Dict,
            filters={
                "extras.aiida_tasks_kind": "approval",
                "extras.investigation": harness.slug,
            },
        )
        return [node.uuid for node in qb.all(flat=True)]

    return harness.run(query)


def events(harness, plan_id: str, kind: str) -> list[dict]:
    return [e for e in harness.plans.events(plan_id) if e["kind"] == kind]


def local_resources(harness, **resources) -> None:
    """Change the operator's scheduler resources for every role of the `local` target."""
    harness.settings.targets["local"].resources = {"default": resources}


# ---- transport and options at propose --------------------------------------------------


def test_propose_stores_the_computer_transport_and_the_options_per_role(harness_factory):
    harness = harness_factory([OptionsTask])
    proposed = harness.api.propose_run(
        plan_of(harness, options_step(2))
    )

    step = proposed.steps[0]
    assert step.transport == "core.local"
    assert step.options == {
        "janus": {
            "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            "max_wallclock_seconds": 120,
        }
    }
    stored = ResolvedStep.model_validate(harness.plans.get(proposed.plan_id).resolved[0])
    assert stored.transport == step.transport
    assert stored.options == step.options


def test_the_proposal_carries_each_steps_note_into_the_approval(harness_factory):
    harness = harness_factory([NoopTask])
    step = StepSpec(task_id="stub.noop.v1", version=1, note="because of the thing")
    proposed = harness.api.propose_run(plan_of(harness, step))
    assert proposed.steps[0].note == "because of the thing"
    assert harness.api.get_proposal(proposed.plan_id).steps[0].note == "because of the thing"

    harness.api.approve(proposed.plan_id)

    content = node_content(harness, harness.plans.get(proposed.plan_id).approval_uuid)
    assert content["resolved"][0]["note"] == "because of the thing"


def test_a_task_without_scheduler_options_stores_none(harness_factory):
    harness = harness_factory([NoopTask])
    proposed = harness.api.propose_run(
        plan_of(harness, StepSpec(task_id="stub.noop.v1", version=1))
    )
    assert proposed.steps[0].options == {}
    assert proposed.steps[0].transport == "core.local"


def test_a_remote_computer_is_recorded_as_its_transport(harness_factory):
    harness = harness_factory(
        [OptionsTask], settings_overrides={"targets": {"local": {"computer": "scarf"}}}
    )
    proposed = harness.api.propose_run(
        plan_of(harness, options_step())
    )
    assert proposed.steps[0].transport == "core.ssh"


def test_a_target_whose_computer_is_not_in_the_profile_is_an_issue(harness_factory):
    harness = harness_factory(
        [OptionsTask], settings_overrides={"targets": {"local": {"computer": "ghost"}}}
    )
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(plan_of(harness, options_step()))
    assert excinfo.value.status == 422
    issue = excinfo.value.issues[0]
    assert issue.code == "unknown_computer"
    assert issue.field == "steps[0].target"
    assert harness.plans.list() == []


# ---- the approval node -----------------------------------------------------------------


def test_approve_stores_an_immutable_node_with_everything_the_approver_saw(harness_factory):
    harness = harness_factory([OptionsTask], environment=None)
    proposed, response = propose_and_approve(
        harness,
        plan_of(harness, options_step(2), correlation_id="corr-1"),
        approver_name="Ada",
        approved_via="cli",
    )
    plan = harness.plans.get(proposed.plan_id)
    content = node_content(harness, plan.approval_uuid)

    assert content == {
        "plan_id": proposed.plan_id,
        "investigation": harness.slug,
        "correlation_id": "corr-1",
        "session_id": None,
        "workspace": "test-workspace",
        "spec": plan.spec,
        "steps": [0],
        "resolved": plan.resolved,
        "fingerprints": {"0": plan.resolved[0]["fingerprint"]},
        "taskset_hash": plan.taskset_hash,
        "structure_nodes": {},
        "policy": harness.policy.describe(),
        "policy_mode": "locked",
        "differences": [],
        "approved_by": "Ada",
        "approved_via": "cli",
        "at": plan.approved_at,
        "supersedes_approval": None,
    }
    assert content["resolved"][0]["transport"] == "core.local"
    assert content["resolved"][0]["options"]["janus"]["max_wallclock_seconds"] == 120
    assert node_extras(harness, plan.approval_uuid) == {
        "aiida_tasks_kind": "approval",
        "plan_id": proposed.plan_id,
        "investigation": harness.slug,
    }
    stored = harness.run(lambda: orm.load_node(uuid=plan.approval_uuid).is_stored)
    assert stored is True
    assert plan.approval_uuid in group_members(harness)
    assert response.state == "running"


def test_a_typed_confirmation_stores_the_approval_node_as_elicitation(harness_factory, tmp_path):
    harness = harness_factory([OptionsTask], environment=None)
    args = {
        "plan": {
            "investigation": harness.slug,
            "steps": [
                {"task_id": "stub.options.v1", "version": 1, "inputs": {"value": 2}, "note": "why"}
            ],
        }
    }
    typist = Typist(confirm="approve", approver_name="Ada")

    async def body():
        async with mcp_over_http(
            harness.api,
            tmp_path,
            approval_mode="elicitation",
            mode="2026-07-28",
            elicitation_callback=typist,
        ) as client:
            return await client.call_tool("propose_run", args)

    result = anyio.run(body)
    plan_id = result.structured_content["plan_id"]
    plan = harness.plans.get(plan_id)
    content = node_content(harness, plan.approval_uuid)

    assert result.structured_content["approved"] is True
    assert (content["approved_by"], content["approved_via"]) == ("Ada", "elicitation")
    assert content["plan_id"] == plan_id
    assert harness.run(lambda: orm.load_node(uuid=plan.approval_uuid).is_stored) is True
    assert plan.approval_uuid in group_members(harness)
    assert (plan.approved_by, plan.state) == ("Ada", "running")


def test_the_plan_and_the_approved_event_name_the_approval_and_the_approver(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, _ = propose_and_approve(
        harness,
        plan_of(harness, StepSpec(task_id="stub.noop.v1", version=1)),
        approver_name="Ada",
        approved_via="approve_page",
    )
    plan = harness.plans.get(proposed.plan_id)

    assert plan.approved_by == "Ada"
    assert plan.approval_uuid in approval_nodes(harness)
    [event] = events(harness, proposed.plan_id, "approved")
    assert event["detail"]["approval"] == plan.approval_uuid
    assert event["detail"]["approved_by"] == "Ada"
    assert event["detail"]["approved_via"] == "approve_page"


def test_the_defaults_are_the_approver_name_and_plain_http(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, _ = propose_and_approve(
        harness,
        plan_of(harness, StepSpec(task_id="stub.noop.v1", version=1)),
    )
    plan = harness.plans.get(proposed.plan_id)
    content = node_content(harness, plan.approval_uuid)
    assert (plan.approved_by, content["approved_by"], content["approved_via"]) == (
        "approver",
        "approver",
        "http",
    )


def test_the_process_is_stamped_with_the_approval_and_joins_the_group_with_it(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, _ = propose_and_approve(
        harness,
        plan_of(harness, StepSpec(task_id="stub.noop.v1", version=1)),
    )
    plan = harness.plans.get(proposed.plan_id)
    extras = node_extras(harness, plan.step_refs[0])
    assert extras["approval"] == plan.approval_uuid
    assert {plan.step_refs[0], plan.approval_uuid} <= group_members(harness)


def test_a_failure_to_store_the_approval_fails_the_approval(harness_factory, monkeypatch):
    harness = harness_factory([NoopTask])
    proposed = harness.api.propose_run(
        plan_of(harness, StepSpec(task_id="stub.noop.v1", version=1))
    )

    def broken(*args, **kwargs):
        raise RuntimeError("the database is down")

    monkeypatch.setattr(approvals, "store", broken)
    with pytest.raises(RuntimeError):
        harness.api.approve(proposed.plan_id)

    plan = harness.plans.get(proposed.plan_id)
    assert plan.state == "awaiting_approval"
    assert plan.approved_at is None
    assert plan.approval_uuid is None
    assert plan.approved_by is None
    assert events(harness, proposed.plan_id, "approved") == []
    assert harness.submitter.calls == []

    monkeypatch.undo()
    approved = harness.api.approve(proposed.plan_id)
    assert approved.state == "running"


def test_a_missing_investigation_group_fails_the_approval_and_stores_nothing(harness_factory):
    harness = harness_factory([NoopTask])
    proposed = harness.api.propose_run(
        plan_of(harness, StepSpec(task_id="stub.noop.v1", version=1))
    )
    harness.run(lambda: orm.Group.collection.delete(get_group(harness.slug).pk))

    with pytest.raises(TaskError) as excinfo:
        harness.api.approve(proposed.plan_id)

    assert excinfo.value.issues[0].code == "unknown_investigation"
    assert harness.plans.get(proposed.plan_id).state == "awaiting_approval"
    assert approval_nodes(harness) == []


def structures_of_plan(harness, plan_id: str) -> list[str]:
    def query():
        qb = orm.QueryBuilder()
        qb.append(orm.StructureData, filters={"extras.plan_id": plan_id})
        return [node.uuid for node in qb.all(flat=True)]

    return harness.run(query)


def structure_plan(harness) -> PlanSpec:
    step = StepSpec(
        task_id="stub.consume.v1", version=1, inputs={"structure": {"mp_id": "mp-1"}}
    )
    return plan_of(harness, step)


def test_a_missing_group_leaves_no_orphan_structure_nodes(harness_factory):
    harness = harness_factory([StructureConsumer], mp={"mp-1": si_cubic()})
    proposed = harness.api.propose_run(structure_plan(harness))
    harness.run(lambda: orm.Group.collection.delete(get_group(harness.slug).pk))

    with pytest.raises(TaskError):
        harness.api.approve(proposed.plan_id)

    assert structures_of_plan(harness, proposed.plan_id) == []


def test_a_changed_later_structure_stores_no_structure_at_all(harness_factory):
    harness = harness_factory([StructureConsumer], mp={"mp-1": si_cubic(), "mp-2": si_cubic()})
    steps = [
        StepSpec(task_id="stub.consume.v1", version=1, inputs={"structure": {"mp_id": mp}})
        for mp in ("mp-1", "mp-2")
    ]
    proposed = harness.api.propose_run(plan_of(harness, *steps))
    harness.mp["mp-2"] = si_cubic().repeat(2)

    with pytest.raises(TaskError) as excinfo:
        harness.api.approve(proposed.plan_id)

    assert excinfo.value.issues[0].code == "structure_changed"
    assert structures_of_plan(harness, proposed.plan_id) == []
    assert harness.plans.get(proposed.plan_id).state == "awaiting_approval"


def test_the_structures_stored_at_approval_join_the_investigation_group(harness_factory):
    harness = harness_factory([StructureConsumer], mp={"mp-1": si_cubic()})
    proposed = harness.api.propose_run(structure_plan(harness))
    harness.api.approve(proposed.plan_id)

    plan = harness.plans.get(proposed.plan_id)
    stored = plan.structures["0"]["node_uuid"]
    assert stored is not None
    assert stored in group_members(harness)
    assert stored in node_content(harness, plan.approval_uuid)["structure_nodes"].values()


# ---- the comparison --------------------------------------------------------------------


def approved_step(**changes) -> ResolvedStep:
    values = {
        "index": 1,
        "task_id": "t",
        "version": 1,
        "target": "local",
        "inputs": {},
        "fingerprint": "f",
        "predicted": {"quantities": {"jobs": 4.0, "calcjobs": 4.0}},
        "transport": "core.local",
        "computer": {"label": "localhost", "uuid": "c-1"},
        "codes": {"role": "code-1"},
        "options": {"role": {"max_wallclock_seconds": 60}},
    }
    return ResolvedStep(**{**values, **changes})


def compare(approved=None, **now):
    values = {
        "transport": "core.local",
        "computer": {"label": "localhost", "uuid": "c-1"},
        "codes": {"role": "code-1"},
        "options": {"role": {"max_wallclock_seconds": 60}},
        "quantities": {"jobs": 4.0, "calcjobs": 4.0},
        "limit_issues": [],
    }
    return approvals.differences(approved or approved_step(), **{**values, **now})


def test_identical_values_do_not_differ():
    assert compare() == []


def test_a_smaller_or_a_new_quantity_does_not_differ():
    assert compare(quantities={"jobs": 1.0, "calcjobs": 4.0, "natoms": 99.0}) == []


def test_a_larger_quantity_differs_with_both_values():
    assert compare(quantities={"jobs": 5.0, "calcjobs": 4.0}) == [
        {"field": "predicted.jobs", "approved": 4.0, "now": 5.0}
    ]


def test_another_transport_or_other_options_differ():
    [moved] = compare(transport="core.ssh")
    assert moved == {"field": "transport", "approved": "core.local", "now": "core.ssh"}
    [changed] = compare(options={"role": {"max_wallclock_seconds": 120}})
    assert changed["field"] == "options"
    assert changed["now"] == {"role": {"max_wallclock_seconds": 120}}


def test_a_repointed_computer_differs_even_with_the_same_label():
    [moved] = compare(computer={"label": "localhost", "uuid": "c-2"})
    assert moved == {
        "field": "computer",
        "approved": {"label": "localhost", "uuid": "c-1"},
        "now": {"label": "localhost", "uuid": "c-2"},
    }


def test_a_changed_gained_or_lost_code_differs():
    [changed] = compare(codes={"role": "code-2"})
    assert changed == {"field": "codes", "approved": {"role": "code-1"}, "now": {"role": "code-2"}}
    assert [d["field"] for d in compare(codes={"role": "code-1", "other": "code-3"})] == ["codes"]
    assert [d["field"] for d in compare(codes={})] == ["codes"]


def test_an_exceeded_limit_differs():
    issue = Issue(code="limit_exceeded", message="jobs is 9", field="jobs")
    assert compare(quantities={"jobs": 9.0, "calcjobs": 4.0}, limit_issues=[issue]) == [
        {"field": "predicted.jobs", "approved": 4.0, "now": 9.0},
        {"field": "limit.jobs", "approved": 4.0, "now": 9.0},
    ]


# ---- the differs pause -----------------------------------------------------------------


def paused_differs(harness, plan_id: str, step: int):
    """Finish steps before `step` and advance: the plan is paused with the `differs` code."""
    for index in range(step):
        finish_step(harness, pid(harness, plan_id, index), outputs=int_output)
    paused = harness.api.advance(plan_id)
    assert paused.state == "paused"
    assert paused.pause_code == "differs"
    return paused


def differences_of(harness, plan_id: str) -> dict[str, dict]:
    [event] = events(harness, plan_id, "paused")[-1:]
    assert event["detail"]["code"] == "differs"
    return {d["field"]: d for d in event["detail"]["differences"]}


def test_filling_a_reference_is_not_a_difference(harness_factory):
    harness = harness_factory([OptionsTask])
    proposed, _ = propose_and_approve(harness, options_chain(harness))
    finish_step(harness, pid(harness, proposed.plan_id), outputs=int_output)

    advanced = harness.api.advance(proposed.plan_id)

    assert advanced.pause_code is None
    assert len(harness.submitter.calls) == 2
    assert events(harness, proposed.plan_id, "paused") == []
    plan = harness.plans.get(proposed.plan_id)
    assert node_extras(harness, plan.step_refs[1])["approval"] == plan.approval_uuid


def test_a_changed_scheduler_option_pauses_the_step_with_what_differs(harness_factory):
    harness = harness_factory([OptionsTask])
    proposed, _ = propose_and_approve(harness, options_chain(harness))
    local_resources(harness, num_machines=2, num_mpiprocs_per_machine=4)

    paused = paused_differs(harness, proposed.plan_id, 1)

    assert len(harness.submitter.calls) == 1
    assert "options" in paused.pause_reason
    found = differences_of(harness, proposed.plan_id)
    assert set(found) == {"options"}
    assert found["options"]["approved"]["janus"]["resources"] == {
        "num_machines": 1,
        "num_mpiprocs_per_machine": 1,
    }
    assert found["options"]["now"]["janus"]["resources"] == {
        "num_machines": 2,
        "num_mpiprocs_per_machine": 4,
    }
    assert events(harness, proposed.plan_id, "paused")[-1]["detail"]["step"] == 1


def test_a_target_on_another_computer_pauses_the_step(harness_factory):
    harness = harness_factory([OptionsTask])
    proposed, _ = propose_and_approve(harness, options_chain(harness))
    harness.settings.targets["local"].computer = "scarf"

    paused_differs(harness, proposed.plan_id, 1)

    found = differences_of(harness, proposed.plan_id)
    assert found["transport"]["approved"] == "core.local"
    assert found["transport"]["now"] == "core.ssh"
    assert len(harness.submitter.calls) == 1


class CodedTask(OptionsTask):
    """The options stub with a code role, so a step pins the code its target maps `janus` to."""

    id: ClassVar[str] = "stub.coded.v1"
    code_roles: ClassVar[tuple[str, ...]] = ("janus",)


CODED_POLICY = {
    **POLICY["tasks"],
    "stub.coded.v1@1": {"targets": ["local"], "default_target": "local"},
}


def coded_chain(harness) -> PlanSpec:
    step = StepSpec(task_id="stub.coded.v1", version=1, inputs={"value": 1})
    later = StepSpec(
        task_id="stub.coded.v1",
        version=1,
        inputs={"value": 2, "reference": {"step": 0, "output": "result"}},
    )
    return plan_of(harness, step, later)


def test_a_step_records_the_computer_and_the_code_it_was_approved_with(harness_factory):
    harness = harness_factory([CodedTask], policy=make_policy(CODED_POLICY))
    proposed = harness.api.propose_run(coded_chain(harness))

    def identities():
        computer = orm.load_computer("localhost")
        return (
            {
                "label": "localhost",
                "uuid": computer.uuid,
                "hostname": computer.hostname,
                "scheduler_type": computer.scheduler_type,
                "workdir": computer.get_workdir(),
            },
            orm.load_code("janus@localhost").uuid,
        )

    computer, code = harness.run(identities)
    for step in proposed.steps:
        assert step.computer == computer
        assert step.codes == {"janus": code}
    harness.api.approve(proposed.plan_id)
    content = node_content(harness, harness.plans.get(proposed.plan_id).approval_uuid)
    assert content["resolved"][0]["computer"] == computer
    assert content["resolved"][0]["codes"] == {"janus": code}


def test_a_target_pointed_at_another_code_pauses_the_step(harness_factory):
    harness = harness_factory([CodedTask], policy=make_policy(CODED_POLICY))
    proposed, _ = propose_and_approve(harness, coded_chain(harness))
    harness.run(ensure_code, "janus-2", "localhost")
    harness.settings.targets["local"].codes["janus"] = "janus-2@localhost"

    paused_differs(harness, proposed.plan_id, 1)

    found = differences_of(harness, proposed.plan_id)
    assert set(found) == {"codes"}
    new = harness.run(lambda: orm.load_code("janus-2@localhost").uuid)
    assert found["codes"]["now"] == {"janus": new}
    assert len(harness.submitter.calls) == 1


def test_a_target_pointed_at_another_computer_of_the_same_kind_pauses_the_step(harness_factory):
    harness = harness_factory([OptionsTask])
    proposed, _ = propose_and_approve(harness, options_chain(harness))

    def second_local():
        orm.Computer(
            label="localhost-2",
            hostname="localhost-2",
            transport_type="core.local",
            scheduler_type="core.direct",
            workdir="/tmp/aiida-tasks-test",
        ).store()

    harness.run(second_local)
    harness.settings.targets["local"].computer = "localhost-2"

    paused_differs(harness, proposed.plan_id, 1)

    assert set(differences_of(harness, proposed.plan_id)) == {"computer"}


@pytest.mark.parametrize(
    "edit",
    [
        lambda c: setattr(c, "hostname", "elsewhere.invalid"),
        lambda c: setattr(c, "scheduler_type", "core.slurm"),
        lambda c: c.set_workdir("/scratch/elsewhere"),
    ],
    ids=["hostname", "scheduler_type", "workdir"],
)
def test_a_computer_edited_in_place_pauses_the_step(harness_factory, edit):
    harness = harness_factory([OptionsTask])

    def reset_computer():
        try:
            computer = orm.load_computer("localhost-edit")
        except NotExistent:
            orm.Computer(
                label="localhost-edit",
                hostname="localhost-edit",
                transport_type="core.local",
                scheduler_type="core.direct",
                workdir="/tmp/aiida-tasks-test",
            ).store()
            return
        computer.hostname = "localhost-edit"
        computer.scheduler_type = "core.direct"
        computer.set_workdir("/tmp/aiida-tasks-test")

    harness.run(reset_computer)
    harness.settings.targets["local"].computer = "localhost-edit"
    proposed, _ = propose_and_approve(harness, options_chain(harness))

    harness.run(lambda: edit(orm.load_computer("localhost-edit")))

    paused_differs(harness, proposed.plan_id, 1)
    found = differences_of(harness, proposed.plan_id)
    assert set(found) == {"computer"}
    assert found["computer"]["approved"]["uuid"] == found["computer"]["now"]["uuid"]
    assert found["computer"]["approved"] != found["computer"]["now"]


def trajectory_chain(harness, frames: int = 2) -> PlanSpec:
    return PlanSpec(
        investigation=harness.slug,
        steps=[
            StepSpec(task_id="stub.trajectory.v1", version=1, inputs={"frames": frames}),
            StepSpec(
                task_id="stub.jobs.v1",
                version=1,
                inputs={"trajectory": {"step": 0, "output": "traj_output"}},
            ),
        ],
    )


def trajectory_harness(harness_factory):
    return harness_factory(
        [TrajectoryProducer, TrajectoryConsumer], policy=make_policy(TRAJECTORY_POLICY)
    )


def test_a_larger_predicted_quantity_pauses_the_step(harness_factory):
    harness = trajectory_harness(harness_factory)
    proposed, _ = propose_and_approve(harness, trajectory_chain(harness))

    paused = paused_differs_with(harness, proposed.plan_id, 3)

    assert differences_of(harness, proposed.plan_id) == {
        "predicted.jobs": {"field": "predicted.jobs", "approved": 2.0, "now": 3.0},
        "predicted.calcjobs": {"field": "predicted.calcjobs", "approved": 2.0, "now": 3.0},
    }
    assert "predicted.jobs" in paused.pause_reason
    assert len(harness.submitter.calls) == 1


def test_a_smaller_predicted_quantity_does_not_pause(harness_factory):
    harness = trajectory_harness(harness_factory)
    proposed, _ = propose_and_approve(harness, trajectory_chain(harness, frames=3))
    finish_step(
        harness, pid(harness, proposed.plan_id), outputs=lambda: {"traj_output": make_trajectory(1)}
    )

    advanced = harness.api.advance(proposed.plan_id)

    assert advanced.pause_code is None
    assert len(harness.submitter.calls) == 2


def test_an_exceeded_policy_limit_pauses_and_an_approver_cannot_lift_it(harness_factory):
    harness = trajectory_harness(harness_factory)
    proposed, _ = propose_and_approve(harness, trajectory_chain(harness))
    paused = paused_differs_with(harness, proposed.plan_id, 5)

    found = differences_of(harness, proposed.plan_id)
    assert found["predicted.jobs"] == {"field": "predicted.jobs", "approved": 2.0, "now": 5.0}
    assert found["limit.jobs"]["now"] == 5.0
    assert "limit.jobs" in paused.pause_reason

    with pytest.raises(TaskError) as excinfo:
        harness.api.continue_(proposed.plan_id, approver_name="Ada")
    assert excinfo.value.status == 409
    assert excinfo.value.issues[0].code == "limit_exceeded"
    assert harness.plans.get(proposed.plan_id).pause_code == "differs"
    assert approval_nodes(harness) == [harness.plans.get(proposed.plan_id).approval_uuid]

    harness.policy.tasks["stub.jobs.v1@1"].limits["jobs"] = 10
    with pytest.raises(TaskError) as changed:
        harness.api.continue_(proposed.plan_id, approver_name="Ada")
    assert changed.value.issues[0].code == "differences_changed"
    assert "limit.jobs" not in differences_of(harness, proposed.plan_id)
    resumed = harness.api.continue_(proposed.plan_id, approver_name="Ada")
    assert resumed.pause_code is None
    assert len(harness.submitter.calls) == 2


def paused_differs_with(harness, plan_id: str, frames: int):
    finish_step(
        harness,
        pid(harness, plan_id),
        outputs=lambda: {"traj_output": make_trajectory(frames)},
    )
    paused = harness.api.advance(plan_id)
    assert paused.pause_code == "differs"
    return paused


def test_a_step_that_cannot_be_evaluated_stays_a_block_not_a_difference(harness_factory):
    harness = harness_factory([OptionsTask])
    proposed, _ = propose_and_approve(harness, options_chain(harness))
    finish_step(harness, pid(harness, proposed.plan_id), outputs=int_output)
    harness.settings.targets["local"].computer = "ghost"

    paused = harness.api.advance(proposed.plan_id)

    assert paused.pause_code == "step_blocked"


# ---- re-approval ------------------------------------------------------------------------


def test_continue_on_a_differing_step_stores_a_superseding_approval(harness_factory):
    harness = harness_factory([OptionsTask])
    proposed, _ = propose_and_approve(harness, options_chain(harness), approver_name="Ada")
    first = harness.plans.get(proposed.plan_id).approval_uuid
    local_resources(harness, num_machines=2, num_mpiprocs_per_machine=4)
    paused_differs(harness, proposed.plan_id, 1)

    resumed = harness.api.continue_(
        proposed.plan_id, approver_name="Grace", approved_via="approve_page"
    )

    plan = harness.plans.get(proposed.plan_id)
    second = plan.approval_uuid
    assert second != first
    assert plan.approved_by == "Grace"
    assert resumed.pause_code is None
    assert len(harness.submitter.calls) == 2

    content = node_content(harness, second)
    assert content["steps"] == [1, 2]
    assert [r["index"] for r in content["resolved"]] == [1, 2]
    assert content["supersedes_approval"] == first
    assert (content["approved_by"], content["approved_via"]) == ("Grace", "approve_page")
    assert content["resolved"][0]["options"]["janus"]["resources"] == {
        "num_machines": 2,
        "num_mpiprocs_per_machine": 4,
    }
    assert node_extras(harness, second)["supersedes_approval"] == first
    assert node_content(harness, first)["steps"] == [0, 1, 2]
    assert {first, second} <= group_members(harness)

    assert plan.resolved[1]["options"]["janus"]["resources"]["num_machines"] == 2
    assert plan.resolved[0]["options"]["janus"]["resources"]["num_machines"] == 1
    [event] = events(harness, proposed.plan_id, "continued")
    assert event["detail"]["approval"] == second
    assert event["detail"]["approved_by"] == "Grace"
    assert event["detail"]["supersedes_approval"] == first
    assert event["detail"]["step"] == 1
    shown = events(harness, proposed.plan_id, "paused")[-1]["detail"]["differences"]
    assert [d["field"] for d in shown] == ["options"]
    assert event["detail"]["differences"] == shown
    assert content["differences"] == shown
    assert node_content(harness, first)["differences"] == []


def test_later_steps_are_stamped_with_the_new_approval(harness_factory):
    harness = harness_factory([OptionsTask])
    proposed, _ = propose_and_approve(harness, options_chain(harness))
    first = harness.plans.get(proposed.plan_id).approval_uuid
    local_resources(harness, num_machines=2, num_mpiprocs_per_machine=4)
    paused_differs(harness, proposed.plan_id, 1)
    harness.api.continue_(proposed.plan_id)
    second = harness.plans.get(proposed.plan_id).approval_uuid

    plan = harness.plans.get(proposed.plan_id)
    assert node_extras(harness, plan.step_refs[0])["approval"] == first
    assert node_extras(harness, plan.step_refs[1])["approval"] == second
    assert {plan.step_refs[1], second} <= group_members(harness)


def test_a_later_step_that_differs_pauses_on_its_own_when_it_is_due(harness_factory):
    harness = harness_factory([OptionsTask])
    proposed, _ = propose_and_approve(harness, options_chain(harness))
    local_resources(harness, num_machines=2, num_mpiprocs_per_machine=4)
    paused_differs(harness, proposed.plan_id, 1)
    harness.api.continue_(proposed.plan_id, approver_name="Ada")
    second = harness.plans.get(proposed.plan_id).approval_uuid
    finish_step(harness, pid(harness, proposed.plan_id, 1), outputs=int_output)

    advanced = harness.api.advance(proposed.plan_id)

    assert advanced.pause_code == "differs"
    assert len(harness.submitter.calls) == 2
    plan = harness.plans.get(proposed.plan_id)
    assert plan.resolved[2]["options"]["janus"]["resources"]["num_machines"] == 1
    assert plan.resolved[1]["options"]["janus"]["resources"]["num_machines"] == 2
    found = differences_of(harness, proposed.plan_id)
    assert found["options"]["approved"]["janus"]["resources"]["num_machines"] == 1
    assert found["options"]["now"]["janus"]["resources"]["num_machines"] == 2
    assert events(harness, proposed.plan_id, "paused")[-1]["detail"]["step"] == 2

    harness.api.continue_(proposed.plan_id, approver_name="Grace")

    plan = harness.plans.get(proposed.plan_id)
    assert len(harness.submitter.calls) == 3
    assert plan.approval_uuid != second
    assert node_content(harness, plan.approval_uuid)["supersedes_approval"] == second
    assert node_content(harness, plan.approval_uuid)["steps"] == [2]
    assert plan.resolved[2]["options"]["janus"]["resources"]["num_machines"] == 2
    assert node_extras(harness, plan.step_refs[2])["approval"] == plan.approval_uuid
    assert len(events(harness, proposed.plan_id, "paused")) == 2


def test_continue_refuses_when_the_differences_are_not_the_ones_the_approver_saw(harness_factory):
    harness = harness_factory([OptionsTask])
    proposed, _ = propose_and_approve(harness, options_chain(harness))
    first = harness.plans.get(proposed.plan_id).approval_uuid
    local_resources(harness, num_machines=2, num_mpiprocs_per_machine=4)
    paused_differs(harness, proposed.plan_id, 1)
    local_resources(harness, num_machines=9, num_mpiprocs_per_machine=4)

    with pytest.raises(TaskError) as excinfo:
        harness.api.continue_(proposed.plan_id, approver_name="Ada")

    assert excinfo.value.status == 409
    assert excinfo.value.issues[0].code == "differences_changed"
    assert "check" in excinfo.value.issues[0].hint
    plan = harness.plans.get(proposed.plan_id)
    assert plan.pause_code == "differs"
    assert plan.approval_uuid == first
    assert approval_nodes(harness) == [first]
    assert len(harness.submitter.calls) == 1
    shown = harness.api.check(proposed.plan_id)
    assert "num_machines" in shown.pause_reason
    assert differences_of(harness, proposed.plan_id)["options"]["now"]["janus"]["resources"][
        "num_machines"
    ] == 9
    assert len(events(harness, proposed.plan_id, "paused")) == 2

    resumed = harness.api.continue_(proposed.plan_id, approver_name="Ada")

    assert resumed.pause_code is None
    assert len(harness.submitter.calls) == 2
    plan = harness.plans.get(proposed.plan_id)
    assert plan.resolved[1]["options"]["janus"]["resources"]["num_machines"] == 9
    assert plan.approval_uuid != first


def test_continue_refuses_when_the_differences_have_gone(harness_factory):
    harness = harness_factory([OptionsTask])
    proposed, _ = propose_and_approve(harness, options_chain(harness))
    local_resources(harness, num_machines=2, num_mpiprocs_per_machine=4)
    paused_differs(harness, proposed.plan_id, 1)
    local_resources(harness, num_machines=1, num_mpiprocs_per_machine=1)

    with pytest.raises(TaskError) as excinfo:
        harness.api.continue_(proposed.plan_id)

    assert excinfo.value.issues[0].code == "differences_changed"
    assert harness.plans.get(proposed.plan_id).pause_code == "differs"


def test_a_grown_prediction_continues_with_the_values_the_approver_saw(harness_factory):
    harness = trajectory_harness(harness_factory)
    proposed, _ = propose_and_approve(harness, trajectory_chain(harness))
    first = harness.plans.get(proposed.plan_id).approval_uuid
    finish_step(
        harness, pid(harness, proposed.plan_id), outputs=lambda: {"traj_output": make_trajectory(3)}
    )
    paused = harness.api.advance(proposed.plan_id)
    assert paused.pause_code == "differs"
    assert "predicted.jobs" in differences_of(harness, proposed.plan_id)

    harness.api.continue_(proposed.plan_id, approver_name="Ada")

    plan = harness.plans.get(proposed.plan_id)
    assert plan.resolved[1]["predicted"]["quantities"]["jobs"] == 3.0
    assert plan.approval_uuid != first
    assert node_content(harness, plan.approval_uuid)["supersedes_approval"] == first
    assert node_extras(harness, plan.step_refs[1])["approval"] == plan.approval_uuid


def test_a_first_step_that_differs_by_approval_time_can_be_continued(harness_factory):
    harness = harness_factory([OptionsTask])
    proposed = harness.api.propose_run(options_chain(harness))
    local_resources(harness, num_machines=3, num_mpiprocs_per_machine=1)

    approved = harness.api.approve(proposed.plan_id, approver_name="Ada")

    assert approved.pause_code == "differs"
    assert harness.submitter.calls == []
    first = harness.plans.get(proposed.plan_id).approval_uuid
    assert node_content(harness, first)["steps"] == [0, 1, 2]

    harness.api.continue_(proposed.plan_id, approver_name="Grace")

    plan = harness.plans.get(proposed.plan_id)
    assert len(harness.submitter.calls) == 1
    assert plan.approval_uuid != first
    assert node_content(harness, plan.approval_uuid)["steps"] == [0, 1, 2]
    assert node_extras(harness, plan.step_refs[0])["approval"] == plan.approval_uuid


def test_continue_on_another_pause_stores_no_approval(harness_factory):
    harness = harness_factory([NoopTask])
    proposed, _ = propose_and_approve(
        harness,
        plan_of(
            harness,
            StepSpec(task_id="stub.noop.v1", version=1),
            StepSpec(
                task_id="stub.noop.v1",
                version=1,
                inputs={"reference": {"step": 0, "output": "result"}},
            ),
        ),
        approver_name="Ada",
    )
    first = harness.plans.get(proposed.plan_id).approval_uuid
    finish_step(harness, pid(harness, proposed.plan_id), flag_ok=False, outputs=int_output)
    assert harness.api.advance(proposed.plan_id).pause_code == "flags"

    harness.api.continue_(proposed.plan_id, ["value_ok"], approver_name="Grace")

    plan = harness.plans.get(proposed.plan_id)
    assert plan.approval_uuid == first
    assert plan.approved_by == "Ada"
    assert approval_nodes(harness) == [first]
    [event] = events(harness, proposed.plan_id, "continued")
    assert "approval" not in event["detail"]


def test_the_approval_record_is_what_store_returns(harness_factory):
    harness = harness_factory([OptionsTask])
    proposed = harness.api.propose_run(
        plan_of(harness, options_step())
    )
    plan = harness.plans.get(proposed.plan_id)

    record = harness.run(
        lambda: approvals.store(
            harness.settings,
            harness.policy,
            plan,
            covers=[0],
            approved_by="Ada",
            approved_via="cli",
            at="2026-11-19T10:00:00+00:00",
        )
    )

    assert record == ApprovalRecord(
        approval_uuid=record.approval_uuid,
        plan_id=proposed.plan_id,
        approved_by="Ada",
        approved_via="cli",
        at="2026-11-19T10:00:00+00:00",
        steps=[0],
    )


# ---- how an approval arrived ------------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "via"),
    [(None, "http"), ("cli", "cli"), ("approve_page", "approve_page"), ("curl", "http")],
)
def test_the_http_route_records_the_client_and_the_name(harness_factory, tmp_path, header, via):
    harness = harness_factory([NoopTask])
    client = TestClient(create_app(harness.api, make_tokens(tmp_path)))
    proposed = harness.api.propose_run(
        plan_of(harness, StepSpec(task_id="stub.noop.v1", version=1))
    )
    headers = dict(APPROVER)
    if header is not None:
        headers["X-Aiida-Tasks-Client"] = header

    response = client.post(
        f"/plans/{proposed.plan_id}/approve", headers=headers, json={"approver_name": "Ada"}
    )

    assert response.status_code == 200, response.text
    plan = harness.plans.get(proposed.plan_id)
    content = node_content(harness, plan.approval_uuid)
    assert (content["approved_by"], content["approved_via"]) == ("Ada", via)
    assert plan.approved_by == "Ada"


def test_the_http_route_without_a_body_uses_the_default_name(harness_factory, tmp_path):
    harness = harness_factory([NoopTask])
    client = TestClient(create_app(harness.api, make_tokens(tmp_path)))
    proposed = harness.api.propose_run(
        plan_of(harness, StepSpec(task_id="stub.noop.v1", version=1))
    )

    assert client.post(f"/plans/{proposed.plan_id}/approve", headers=APPROVER).status_code == 200
    assert harness.plans.get(proposed.plan_id).approved_by == "approver"
