"""`AiidaTasks.reload`: tasks, views and policy are loaded again without a restart, and a bad
policy leaves the live state alone."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml
from aiida import orm
from stubs import (
    INVESTIGATION,
    NoopTask,
    NoopWorkChain,
    build_execution_harness,
    close_harness,
    finish,
)

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import PlanSpec, StepSpec, TaskError
from aiida_tasks.planning import Availability
from aiida_tasks.tasks import declarative

TASK_KEY = "yaml.noop.v1@1"


def manifest(pins=None, **changes) -> dict:
    return {
        "id": "yaml.noop.v1",
        "version": 1,
        "description": "Adds one (a YAML task over a stub workchain).",
        "process": "stub.noop",
        "builder": "direct",
        "targets": ["local"],
        "inputs": {"value": {"type": "int", "port": "value"}},
        "pins": pins or {},
        **changes,
    }


def policy(*keys: str) -> dict:
    entry = {"targets": ["local"], "default_target": "local", "limits": {"calcjobs": 1}}
    return {"tasks": {key: dict(entry) for key in keys}}


class Service:
    """A real `Execution` behind the facade, with a `tasks_dir` and a policy file to edit."""

    def __init__(self, harness, tasks_dir):
        self.harness = harness
        self.api = harness.api
        self.tasks_dir = tasks_dir

    def write_manifest(self, name="noop.yaml", **kwargs) -> None:
        (self.tasks_dir / name).write_text(yaml.safe_dump(manifest(**kwargs)))

    def write_policy(self, data) -> None:
        text = data if isinstance(data, str) else yaml.safe_dump(data)
        self.harness.settings.policy_path.write_text(text)

    def task_ids(self) -> list[str]:
        return [task.id for task in self.api.search_tasks()]


@pytest.fixture
def service(aiida_profile, tmp_path, monkeypatch):
    entry_point, factory = declarative._process_entry_point, declarative._FACTORIES["workflow"]
    monkeypatch.setattr(
        declarative,
        "_process_entry_point",
        lambda m: SimpleNamespace(dist=None) if m.process == "stub.noop" else entry_point(m),
    )
    available = declarative.entry_point_available
    monkeypatch.setattr(
        declarative,
        "entry_point_available",
        lambda group, name: name == "stub.noop" or available(group, name),
    )
    monkeypatch.setitem(
        declarative._FACTORIES,
        "workflow",
        lambda name: NoopWorkChain if name == "stub.noop" else factory(name),
    )
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    base = tmp_path / "service"
    base.mkdir()
    harness = build_execution_harness(
        base,
        [NoopTask],
        settings_overrides={"tasks_dir": tasks_dir},
        environment={"taskset_hash": "before"},
    )
    yield Service(harness, tasks_dir)
    close_harness(harness)


def two_steps() -> PlanSpec:
    return PlanSpec(
        investigation=INVESTIGATION,
        steps=[
            StepSpec(task_id="yaml.noop.v1", version=1, inputs={"value": value})
            for value in (1, 2)
        ],
    )


def finish_first_step(service: Service, plan_id: str) -> None:
    uuid = service.harness.plans.get(plan_id).step_refs[0]
    service.harness.run(
        lambda: finish(orm.load_node(uuid=uuid), outputs={"result": orm.Int(2)})
    )


def test_reload_picks_up_a_new_yaml_task_and_the_policy(service):
    api = service.api
    old_hash = api.registry.taskset_hash
    assert service.task_ids() == ["stub.noop.v1"]

    service.write_manifest()
    service.write_policy(policy(TASK_KEY))
    response = api.reload()

    assert TASK_KEY in response.loaded
    assert response.loaded == sorted(response.loaded)
    assert "stub.noop.v1@1" not in response.loaded
    assert response.taskset_hash == api.registry.taskset_hash != old_hash
    assert response.policy_problems == []
    assert response.delisted == {}
    assert "yaml.noop.v1" in service.task_ids()
    assert set(api.policy.tasks) == {TASK_KEY}


def test_reload_replaces_the_registry_and_policy_everywhere(service):
    api, execution = service.api, service.harness.execution
    service.write_manifest()
    service.write_policy(policy(TASK_KEY))
    api.reload()

    assert api.planner.registry is execution.registry is api.registry
    assert api.planner.policy is execution.policy is api.policy
    assert execution.results.registry is api.registry
    assert execution.environment["taskset_hash"] == api.registry.taskset_hash


class CountingTask:
    id, version = "t", 1

    def __init__(self):
        self.calls: list[str] = []

    def preflight(self, target):
        self.calls.append(target.name)
        return []


def test_reload_clears_the_availability_cache(service):
    task, target = CountingTask(), TargetConfig(name="local", computer="localhost")
    availability = service.api.planner.availability
    availability.issues(task, target)
    service.write_policy(policy())
    service.api.reload()
    availability.issues(task, target)
    assert task.calls == ["local", "local"]


def test_availability_clear_forgets_cached_preflights():
    task, target = CountingTask(), TargetConfig(name="local", computer="localhost")
    availability = Availability()
    availability.issues(task, target)
    availability.issues(task, target)
    assert task.calls == ["local"]
    availability.clear()
    availability.issues(task, target)
    assert task.calls == ["local", "local"]


def test_reload_lists_broken_manifests_as_delisted(service):
    (service.tasks_dir / "broken.yaml").write_text("id: [unclosed\n")
    service.write_policy(policy())
    response = service.api.reload()
    assert list(response.delisted) == [str(service.tasks_dir / "broken.yaml")]


def test_reload_reports_policy_problems_and_still_applies_the_policy(service):
    service.write_policy(policy("no.such.task@1"))
    response = service.api.reload()
    assert response.policy_problems == [
        "no.such.task@1: the policy names a task version that is not loaded"
    ]
    assert set(service.api.policy.tasks) == {"no.such.task@1"}


@pytest.mark.parametrize(
    "bad_policy",
    [
        "tasks: {not-a-key: {targets: [local], default_target: local}}",
        "tasks: [unclosed",
        yaml.safe_dump(
            {"tasks": {TASK_KEY: {"targets": ["nowhere"], "default_target": "nowhere"}}}
        ),
    ],
    ids=["bad-key", "bad-yaml", "unknown-target"],
)
def test_a_bad_policy_leaves_the_live_state_untouched(service, bad_policy):
    api, execution = service.api, service.harness.execution
    before = (api.registry, api.policy, execution.registry, execution.environment)
    service.write_manifest()
    service.write_policy(bad_policy)

    with pytest.raises(TaskError) as excinfo:
        api.reload()

    assert excinfo.value.status == 422
    assert [issue.code for issue in excinfo.value.issues] == ["reload_failed"]
    assert (api.registry, api.policy, execution.registry, execution.environment) == before
    assert api.planner.registry is before[0]
    assert service.task_ids() == ["stub.noop.v1"]


def test_a_missing_policy_file_is_a_failed_reload(service):
    with pytest.raises(TaskError) as excinfo:
        service.api.reload()
    assert excinfo.value.issues[0].code == "reload_failed"


def test_an_approved_plan_continues_after_a_reload_that_changed_nothing(service):
    service.write_manifest(pins={"protocol": "a"})
    service.write_policy(policy(TASK_KEY))
    service.api.reload()
    proposed = service.api.propose_run(two_steps())
    service.api.approve(proposed.plan_id)
    finish_first_step(service, proposed.plan_id)

    service.api.reload()
    response = service.api.advance(proposed.plan_id)

    assert response.pause_code is None
    assert len(service.harness.submitter.calls) == 2


def test_an_approved_plan_pauses_when_a_yaml_task_changed_before_its_next_step(service):
    service.write_manifest(pins={"protocol": "a"})
    service.write_policy(policy(TASK_KEY))
    service.api.reload()
    proposed = service.api.propose_run(two_steps())
    service.api.approve(proposed.plan_id)
    finish_first_step(service, proposed.plan_id)

    service.write_manifest(pins={"protocol": "b"})
    service.api.reload()
    response = service.api.advance(proposed.plan_id)

    assert response.state == "paused"
    assert response.pause_code == "fingerprint_changed"
    assert len(service.harness.submitter.calls) == 1


def test_a_new_proposal_after_a_reload_is_pinned_to_the_new_task_set(service):
    service.write_manifest(pins={"protocol": "a"})
    service.write_policy(policy(TASK_KEY))
    first = service.api.reload()
    service.write_manifest(pins={"protocol": "b"})
    second = service.api.reload()
    assert first.taskset_hash != second.taskset_hash

    proposed = service.api.propose_run(two_steps())
    assert proposed.taskset_hash == second.taskset_hash
