"""Provenance: the environment record and node, the stamp set, and stamps on submitted processes."""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from aiida import orm
from stubs import (
    POLICY,
    NoopTask,
    build_execution_harness,
    close_harness,
    ensure_investigation_group,
    finish,
    make_policy,
    make_registry,
    make_settings,
)

from aiida_tasks import provenance
from aiida_tasks.investigations import get_group, group_label
from aiida_tasks.models import PlanSpec, StepSpec
from aiida_tasks.plans import PlanRecord
from aiida_tasks.provenance import TaskRecord, environment_hash, environment_record, stamps
from aiida_tasks.task import BuildContext

STAMP_KEYS = {
    "workspace",
    "investigation",
    "session",
    "plan_id",
    "step",
    "correlation_id",
    "task_id",
    "task_version",
    "fingerprint",
    "approval",
    "policy_mode",
    "trust",
    "note",
    "protocol",
    "overrides",
    "clean_workdir",
    "pins",
    "environment",
}


class FakeDist:
    def __init__(
        self,
        name: str,
        version: str = "1.0",
        requires: tuple[str, ...] = (),
        groups: tuple[str, ...] = (),
        direct_url: dict | None = None,
    ):
        self.name = name
        self.version = version
        self.requires = list(requires) or None
        self.entry_points = [SimpleNamespace(group=g) for g in groups]
        self._direct_url = None if direct_url is None else json.dumps(direct_url)

    def read_text(self, filename: str) -> str | None:
        return self._direct_url if filename == "direct_url.json" else None


@pytest.fixture
def world(monkeypatch):
    """Replace the installed distributions with a fake set and return it for editing."""
    dists: dict[str, FakeDist] = {}

    def lookup(name: str) -> FakeDist:
        try:
            return dists[name]
        except KeyError:
            raise PackageNotFoundError(name) from None

    def fake_entry_points(group: str) -> list[Any]:
        return [
            SimpleNamespace(name=d.name, dist=d)
            for d in dists.values()
            if any(ep.group == group for ep in d.entry_points)
        ]

    monkeypatch.setattr(provenance, "distribution", lookup)
    monkeypatch.setattr(provenance, "entry_points", fake_entry_points)
    monkeypatch.delenv(provenance.LOCK_PATH_ENV, raising=False)
    monkeypatch.delenv(provenance.IMAGE_DIGEST_ENV, raising=False)
    return dists


def add(world: dict[str, FakeDist], *dists: FakeDist) -> None:
    for dist in dists:
        world[dist.name] = dist


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def registry():
    return make_registry(NoopTask)


def packages(record: dict) -> dict:
    return record["packages"]


# ---- the environment record ------------------------------------------------------------


def test_the_record_covers_the_core_the_task_distributions_and_their_requirements(
    world, settings, registry
):
    add(
        world,
        FakeDist("aiida-core", "2.9.0"),
        FakeDist(
            "aiida-tasks",
            "0.1",
            requires=("task-plugin", "lib-a; extra == 'dev'", "winonly; sys_platform == 'win32'"),
            groups=("aiida_tasks.tasks",),
        ),
        FakeDist("task-plugin", "3.0", requires=("Plugin_Lib>=1", "gone"), groups=("aiida.calcs",)),
        FakeDist("plugin-lib", "4.0"),
        FakeDist("stub-distribution", "1.0"),
        FakeDist("lib-a", "9"),
        FakeDist("winonly", "9"),
    )
    record = environment_record(settings, registry)

    assert packages(record) == {
        "aiida-core": {"version": "2.9.0"},
        "aiida-tasks": {"version": "0.1"},
        "task-plugin": {"version": "3.0"},
        "plugin-lib": {"version": "4.0"},
        "stub-distribution": {"version": "1.0"},
        "gone": None,
    }
    assert record["taskset_hash"] == registry.taskset_hash


def test_loaded_task_distributions_are_recorded_without_task_entry_points(world, settings):
    from aiida_tasks.registry import Registry

    add(
        world,
        FakeDist("aiida-core", "2.9.0"),
        FakeDist("aiida-tasks", "0.1"),
        FakeDist("manifest-plugin", "2.3", requires=("manifest-lib",), groups=("aiida.workflows",)),
        FakeDist("manifest-lib", "0.9"),
    )
    entry = SimpleNamespace(
        name="manifest-task",
        dist=SimpleNamespace(name="manifest-plugin", version="2.3"),
        load=lambda: NoopTask,
    )
    reg = Registry(entries=[entry])
    record = environment_record(settings, reg)

    assert packages(record)["manifest-plugin"] == {"version": "2.3"}
    assert packages(record)["manifest-lib"] == {"version": "0.9"}


def test_a_plugin_requirement_brings_its_own_requirements_but_a_plain_one_does_not(
    world, settings, registry
):
    add(
        world,
        FakeDist("aiida-core", "2.9.0"),
        FakeDist("aiida-tasks", "0.1", requires=("other-plugin", "plain-lib")),
        FakeDist("other-plugin", "1", requires=("deep-lib",), groups=("aiida.workflows",)),
        FakeDist("plain-lib", "1", requires=("deeper-lib",)),
        FakeDist("deep-lib", "2"),
        FakeDist("deeper-lib", "2"),
    )
    names = set(packages(environment_record(settings, registry)))

    assert {"other-plugin", "deep-lib", "plain-lib"} <= names
    assert "deeper-lib" not in names


def test_configured_packages_are_added_and_missing_ones_are_none(world, tmp_path, registry):
    add(
        world,
        FakeDist("aiida-core", "2.9.0"),
        FakeDist("aiida-tasks", "0.1"),
        FakeDist("extra", "5"),
    )
    record = environment_record(
        make_settings(tmp_path, environment_packages=["Extra", "absent"]), registry
    )

    assert packages(record)["extra"] == {"version": "5"}
    assert packages(record)["absent"] is None


def test_the_record_is_stable_and_free_of_timestamps(world, settings, registry):
    add(world, FakeDist("aiida-core", "2.9.0"), FakeDist("aiida-tasks", "0.1"))

    first = environment_record(settings, registry)
    second = environment_record(settings, registry)

    assert first == second
    assert environment_hash(first) == environment_hash(second)
    assert json.loads(json.dumps(first)) == first


def test_the_lock_hash_and_the_image_digest_come_from_the_environment(
    world, settings, registry, monkeypatch, tmp_path, caplog
):
    add(world, FakeDist("aiida-core", "2.9.0"), FakeDist("aiida-tasks", "0.1"))
    lock = tmp_path / "uv.lock"
    lock.write_text("locked")
    monkeypatch.setenv(provenance.LOCK_PATH_ENV, str(lock))
    monkeypatch.setenv(provenance.IMAGE_DIGEST_ENV, "sha256:abc")

    record = environment_record(settings, registry)

    assert record["lock_sha256"] == hashlib.sha256(b"locked").hexdigest()
    assert record["image_digest"] == "sha256:abc"


def test_an_unset_lock_and_image_are_none_and_the_missing_image_is_logged(
    world, settings, registry, caplog
):
    add(world, FakeDist("aiida-core", "2.9.0"), FakeDist("aiida-tasks", "0.1"))
    with caplog.at_level(logging.WARNING, logger=provenance.log.name):
        record = environment_record(settings, registry)

    assert record["lock_sha256"] is None
    assert record["image_digest"] is None
    assert any(provenance.IMAGE_DIGEST_ENV in message for message in caplog.messages)


def editable(source) -> dict:
    return {"url": source.as_uri(), "dir_info": {"editable": True}}


def test_an_editable_install_records_a_hash_of_its_source_tree(world, settings, registry, tmp_path):
    source = tmp_path / "plugin-src"
    (source / "pkg").mkdir(parents=True)
    (source / "pkg" / "mod.py").write_text("x = 1\n")
    (source / "data.yaml").write_text("a: 1\n")
    add(
        world,
        FakeDist("aiida-core", "2.9.0"),
        FakeDist("aiida-tasks", "0.1", requires=("plugin",)),
        FakeDist("plugin", "0.5", direct_url=editable(source)),
    )

    record = environment_record(settings, registry)
    entry = packages(record)["plugin"]

    assert entry["editable"] is True
    assert len(entry["source_sha256"]) == 64
    assert "editable" not in packages(record)["aiida-tasks"]
    assert environment_record(settings, registry) == record

    (source / "pkg" / "mod.py").write_text("x = 2\n")
    assert packages(environment_record(settings, registry))["plugin"] != entry


def test_the_source_hash_ignores_caches_and_version_control(world, settings, registry, tmp_path):
    source = tmp_path / "plugin-src"
    source.mkdir()
    (source / "mod.py").write_text("x = 1\n")
    add(
        world,
        FakeDist("aiida-core", "2.9.0"),
        FakeDist("aiida-tasks", "0.1", requires=("plugin",)),
        FakeDist("plugin", "0.5", direct_url=editable(source)),
    )
    before = packages(environment_record(settings, registry))["plugin"]

    skipped = (".git", ".venv", "__pycache__", "build", "dist", "plugin.egg-info", "node_modules")
    for name in skipped:
        (source / name).mkdir()
        (source / name / "noise.py").write_text(name)
    (source / "mod.cpython-312.pyc").write_bytes(b"\0")

    assert packages(environment_record(settings, registry))["plugin"] == before


def test_the_source_hash_covers_every_file_outside_the_skipped_ones(
    world, settings, registry, tmp_path
):
    source = tmp_path / "plugin-src"
    source.mkdir()
    (source / "mod.py").write_text("x = 1\n")
    add(
        world,
        FakeDist("aiida-core", "2.9.0"),
        FakeDist("aiida-tasks", "0.1", requires=("plugin",)),
        FakeDist("plugin", "0.5", direct_url=editable(source)),
    )
    before = packages(environment_record(settings, registry))["plugin"]

    for name in ("run.log", "mod.so", "notes.txt", "data.bin", "pyproject.toml", "README.md"):
        (source / name).write_text(name)
        changed = packages(environment_record(settings, registry))["plugin"]
        assert changed != before, name
        before = changed

    (source / "node_modules").mkdir()
    (source / "node_modules" / "dep.js").write_text("x")
    (source / "mod.cpython-312.pyc").write_bytes(b"\0")
    assert packages(environment_record(settings, registry))["plugin"] == before


def test_a_non_editable_direct_url_has_no_source_hash(world, settings, registry, tmp_path):
    add(
        world,
        FakeDist("aiida-core", "2.9.0"),
        FakeDist("aiida-tasks", "0.1", direct_url={"url": tmp_path.as_uri(), "dir_info": {}}),
    )
    assert packages(environment_record(settings, registry))["aiida-tasks"] == {"version": "0.1"}


def test_the_record_of_the_installed_environment_is_json_and_names_the_core(settings, registry):
    record = environment_record(settings, registry)

    assert json.loads(json.dumps(record)) == record
    assert packages(record)["aiida-core"]["version"]
    assert packages(record)["aiida-tasks"]["version"]


# ---- the environment node --------------------------------------------------------------


def test_the_same_record_gives_the_same_node(aiida_profile_clean):
    record = {"packages": {"a": {"version": "1"}}, "lock_sha256": None}

    first = provenance.environment_node(record)
    again = provenance.environment_node(dict(reversed(record.items())))

    assert again.uuid == first.uuid
    assert first.is_stored
    assert first.get_dict() == record
    assert first.base.extras.get(provenance.ENV_HASH_EXTRA) == environment_hash(record)


def test_a_different_record_gives_a_new_node(aiida_profile_clean):
    first = provenance.environment_node({"packages": {"a": {"version": "1"}}})
    second = provenance.environment_node({"packages": {"a": {"version": "2"}}})

    assert second.uuid != first.uuid
    hashes = [first.base.extras.get("env_hash"), second.base.extras.get("env_hash")]
    assert hashes[0] != hashes[1]
    qb = orm.QueryBuilder().append(orm.Dict, filters={"extras.env_hash": {"in": hashes}})
    assert qb.count() == 2


# ---- the stamp set ---------------------------------------------------------------------


def plan_record(**changes) -> PlanRecord:
    spec = PlanSpec(
        investigation="inv",
        steps=[StepSpec(task_id="t", version=2, note="why this step")],
    )
    fields: dict[str, Any] = {
        "plan_id": "plan-1",
        "investigation": "inv",
        "session_id": "sess-1",
        "correlation_id": "corr-1",
        "spec": spec.model_dump(mode="json"),
    }
    return PlanRecord(**{**fields, **changes})


def test_stamps_have_exactly_the_documented_keys(tmp_path):
    record = TaskRecord(task_id="t", version=2, fingerprint="fp")
    extras = stamps(make_settings(tmp_path), plan_record(), 0, None, None, record)

    assert set(extras) == STAMP_KEYS
    assert json.loads(json.dumps(extras)) == extras


def test_stamps_carry_the_plan_the_task_and_the_deployment(tmp_path):
    record = TaskRecord(
        task_id="t",
        version=2,
        fingerprint="fp",
        pins={"models": {"a": 1}},
        recorded={"protocol": "balanced", "overrides": {"k": 1}, "clean_workdir": True},
    )
    settings = make_settings(tmp_path).model_copy(update={"policy_mode": "open"})
    extras = stamps(settings, plan_record(), 0, "approval-uuid", "env-uuid", record)

    assert extras == {
        "workspace": "test-workspace",
        "investigation": "inv",
        "session": "sess-1",
        "plan_id": "plan-1",
        "step": 0,
        "correlation_id": "corr-1",
        "task_id": "t",
        "task_version": 2,
        "fingerprint": "fp",
        "approval": "approval-uuid",
        "policy_mode": "open",
        "trust": "registered",
        "note": "why this step",
        "protocol": "balanced",
        "overrides": {"k": 1},
        "clean_workdir": True,
        "pins": {"models": {"a": 1}},
        "environment": "env-uuid",
    }


def test_absent_things_are_none(tmp_path):
    plan = plan_record(session_id=None, correlation_id=None)
    plan.spec["steps"][0].pop("note")
    record = TaskRecord(task_id="t", version=2, fingerprint="f")
    extras = stamps(make_settings(tmp_path), plan, 0, None, None, record)

    absent = (
        "session",
        "correlation_id",
        "approval",
        "note",
        "protocol",
        "overrides",
        "clean_workdir",
    )
    for key in (*absent, "environment"):
        assert extras[key] is None


def test_nodes_in_overrides_become_uuids(aiida_profile_clean, tmp_path):
    node = orm.Int(3).store()
    record = TaskRecord(
        task_id="t",
        version=2,
        fingerprint="f",
        recorded={"protocol": "p", "overrides": {"pw": {"pseudos": {"Fe": node}}, "n": (1, 2)}},
    )
    extras = stamps(make_settings(tmp_path), plan_record(), 0, None, None, record)

    assert extras["overrides"] == {
        "pw": {"pseudos": {"Fe": {"uuid": node.uuid}}},
        "n": [1, 2],
    }


def test_a_task_records_only_the_recordable_names():
    ctx = BuildContext(target=None)
    ctx.record(protocol="p")
    ctx.record(overrides={"a": 1})

    assert ctx.provenance == {"protocol": "p", "overrides": {"a": 1}}
    with pytest.raises(ValueError, match="cannot record"):
        ctx.record(pins={})


# ---- stamps on submitted processes -----------------------------------------------------


class ProtocolTask(NoopTask):
    id: ClassVar[str] = "stub.protocol.v1"
    pins: ClassVar[dict[str, Any]] = {"family": "SSSP", "nested": {"a.b": 1}}

    def build_inputs(self, inputs, ctx):
        ctx.record(protocol="balanced", overrides={"pw": {"ecut": 40.0}})
        return super().build_inputs(inputs, ctx)


POLICY_WITH_PROTOCOL = make_policy(
    {
        **POLICY["tasks"],
        "stub.protocol.v1@1": {"targets": ["local"], "default_target": "local"},
    }
)
ENVIRONMENT = {"packages": {"aiida-core": {"version": "2.9.0"}}, "image_digest": None}


@pytest.fixture
def slug():
    """An investigation slug no other test has a Group for: the profile is shared by the session."""
    return f"inv-{uuid.uuid4().hex[:8]}"


@pytest.fixture
def harness_factory(aiida_profile, tmp_path, slug):
    made = []

    def factory(classes, **kwargs):
        subdir = tmp_path / f"prov{len(made)}"
        subdir.mkdir()
        harness = build_execution_harness(subdir, classes, **kwargs)
        harness.run(ensure_investigation_group, slug)
        made.append(harness)
        return harness

    yield factory
    for harness in made:
        close_harness(harness)


def step(task_id: str = "stub.noop.v1", **changes) -> StepSpec:
    return StepSpec(task_id=task_id, version=1, inputs={"value": 1}, **changes)


def spec(slug: str, *steps: StepSpec) -> PlanSpec:
    return PlanSpec(investigation=slug, steps=list(steps), correlation_id="corr")


def members(harness, slug: str) -> set[str]:
    return harness.run(lambda: {n.uuid for n in orm.load_group(label=group_label(slug)).nodes})


def extras_of(harness, uuid: str) -> dict:
    stored = harness.run(lambda: dict(orm.load_node(uuid=uuid).base.extras.all))
    return {k: v for k, v in stored.items() if not k.startswith("_aiida")}


def submit(harness, plan_spec: PlanSpec) -> tuple[str, str]:
    proposed = harness.api.propose_run(plan_spec)
    harness.api.approve(proposed.plan_id)
    return proposed.plan_id, harness.submitter.calls[-1].uuid


def test_a_submitted_process_carries_every_stamp(harness_factory, slug):
    harness = harness_factory([ProtocolTask], environment=ENVIRONMENT, policy=POLICY_WITH_PROTOCOL)
    plan_id, uuid = submit(
        harness, spec(slug, step("stub.protocol.v1", note="checking the protocol"))
    )
    plan = harness.plans.get(plan_id)
    approval = plan.approval_uuid
    assert approval is not None

    extras = extras_of(harness, uuid)
    env_uuid = extras["environment"]

    assert set(extras) == STAMP_KEYS
    assert extras == {
        "workspace": "test-workspace",
        "investigation": slug,
        "session": None,
        "plan_id": plan_id,
        "step": 0,
        "correlation_id": "corr",
        "task_id": "stub.protocol.v1",
        "task_version": 1,
        "fingerprint": plan.resolved[0]["fingerprint"],
        "approval": approval,
        "policy_mode": "locked",
        "trust": "registered",
        "note": "checking the protocol",
        "protocol": "balanced",
        "overrides": {"pw": {"ecut": 40.0}},
        "clean_workdir": None,
        "pins": {"family": "SSSP", "nested": {"a.b": 1}},
        "environment": env_uuid,
    }
    env_node = harness.run(lambda: orm.load_node(uuid=env_uuid).get_dict())
    assert env_node == ENVIRONMENT


def test_the_process_the_environment_and_the_approval_join_the_investigation_group(
    harness_factory, slug
):
    harness = harness_factory([NoopTask], environment=ENVIRONMENT)
    plan_id, uuid = submit(harness, spec(slug, step()))

    env_uuid = extras_of(harness, uuid)["environment"]
    approval = harness.plans.get(plan_id).approval_uuid
    assert extras_of(harness, uuid)["approval"] == approval
    assert members(harness, slug) == {uuid, env_uuid, approval}


def test_one_environment_node_serves_every_process(harness_factory, slug):
    harness = harness_factory([NoopTask], environment=ENVIRONMENT)
    _, first = submit(harness, spec(slug, step()))
    _, second = submit(harness, spec(slug, step()))

    assert extras_of(harness, first)["environment"] == extras_of(harness, second)["environment"]
    assert len(members(harness, slug)) == 5


def test_a_service_without_an_environment_stamps_none_and_adds_the_process_and_approval(
    harness_factory, slug
):
    harness = harness_factory([NoopTask])
    plan_id, uuid = submit(harness, spec(slug, step()))

    extras = extras_of(harness, uuid)
    assert extras["environment"] is None
    assert extras["protocol"] is None
    assert members(harness, slug) == {uuid, harness.plans.get(plan_id).approval_uuid}


def test_a_missing_investigation_group_pauses_the_step_without_submitting(harness_factory):
    harness = harness_factory([NoopTask], environment=ENVIRONMENT)
    harness.run(ensure_investigation_group, "deleted-group")
    second = StepSpec(
        task_id="stub.noop.v1", version=1, inputs={"reference": {"step": 0, "output": "result"}}
    )
    proposed = harness.api.propose_run(spec("deleted-group", step(), second))
    harness.api.approve(proposed.plan_id)
    first = harness.plans.get(proposed.plan_id).step_refs[0]
    harness.run(lambda: orm.Group.collection.delete(get_group("deleted-group").pk))
    harness.run(lambda: finish(orm.load_node(uuid=first), outputs={"result": orm.Int(2)}))

    harness.api.advance(proposed.plan_id)

    assert len(harness.submitter.calls) == 1
    plan = harness.plans.get(proposed.plan_id)
    assert plan.pause_code == "step_blocked"
    paused = [e for e in harness.plans.events(proposed.plan_id) if e["kind"] == "paused"]
    assert paused[-1]["detail"]["issues"][0]["code"] == "unknown_investigation"


def test_a_recovered_process_rejoins_the_group(harness_factory, slug):
    harness = harness_factory([NoopTask], environment=ENVIRONMENT)
    plan_id, uuid = submit(harness, spec(slug, step()))
    approval = harness.plans.get(plan_id).approval_uuid
    env_uuid = extras_of(harness, uuid)["environment"]

    def crash():
        group = orm.load_group(label=group_label(slug))
        group.remove_nodes([orm.load_node(uuid=u) for u in (uuid, env_uuid, approval)])

    harness.run(crash)
    harness.plans.update(plan_id, step_refs=[None])
    assert members(harness, slug) == set()

    harness.api.advance(plan_id)

    assert len(harness.submitter.calls) == 1
    assert harness.plans.get(plan_id).step_refs == [uuid]
    assert members(harness, slug) == {uuid, env_uuid, approval}


def test_a_group_lost_during_submission_pauses_the_plan_and_keeps_the_process(harness_factory):
    harness = harness_factory([NoopTask], environment=ENVIRONMENT)
    harness.run(ensure_investigation_group, "lost-group")
    proposed = harness.api.propose_run(spec("lost-group", step()))
    real = harness.execution._submitter

    def submit_then_lose_the_group(builder, extras):
        node = real(builder, extras)
        orm.Group.collection.delete(get_group("lost-group").pk)
        return node

    harness.execution._submitter = submit_then_lose_the_group

    harness.api.approve(proposed.plan_id)

    plan = harness.plans.get(proposed.plan_id)
    [call] = harness.submitter.calls
    assert plan.step_refs == [call.uuid]
    assert plan.pause_code == "step_blocked"
    kinds = [e["kind"] for e in harness.plans.events(proposed.plan_id)]
    assert kinds.index("submitted") < kinds.index("paused")

    harness.run(ensure_investigation_group, "lost-group")
    harness.api.continue_(proposed.plan_id)

    assert len(harness.submitter.calls) == 1
    approval = plan.approval_uuid
    assert members(harness, "lost-group") == {
        call.uuid,
        extras_of(harness, call.uuid)["environment"],
        approval,
    }
    assert harness.plans.get(proposed.plan_id).pause_code is None


def test_a_plan_without_an_approval_node_never_submits(harness_factory, slug):
    harness = harness_factory([NoopTask])
    proposed = harness.api.propose_run(spec(slug, step()))
    harness.plans.update(proposed.plan_id, state="running", approved_at="2026-11-19T10:00:00+00:00")

    harness.api.advance(proposed.plan_id)

    assert harness.submitter.calls == []
    plan = harness.plans.get(proposed.plan_id)
    assert plan.pause_code == "step_blocked"
    paused = [e for e in harness.plans.events(proposed.plan_id) if e["kind"] == "paused"]
    issue = paused[-1]["detail"]["issues"][0]
    assert issue["code"] == "unapproved"
    assert "stop" in issue["hint"] and issue["hint"] in plan.pause_reason
