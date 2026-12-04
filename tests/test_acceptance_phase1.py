"""Phase 1 acceptance: one investigation from capabilities to an archive, over HTTP.

An agent reads the capabilities, opens an investigation and a session, and proposes MD followed by
EXAFS. An approver approves over HTTP. The first step is submitted and stamped, the operator's
config changes under the second, the plan pauses, a re-approval supersedes the first approval and
the second step is submitted. The session ends with a transcript, and the Group is exported to an
archive and imported into a fresh storage. The service runs the real `mlip.md.v1` and
`exafs.ensemble.v1` tasks; only the submit is faked, as in the other execution tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from aiida import orm
from aiida.tools.archive import create_archive, import_archive
from ase.build import bulk
from fastapi.testclient import TestClient
from stubs import (
    build_execution_harness,
    close_harness,
    finish,
    make_policy,
    make_registry,
    make_settings,
)
from task_fixtures import bcc_trajectory
from transport_fakes import make_tokens

from aiida_tasks.investigations import group_label
from aiida_tasks.provenance import ENV_HASH_EXTRA, environment_record
from aiida_tasks.tasks import janus_common
from aiida_tasks.tasks.exafs_ensemble import ExafsEnsembleTask
from aiida_tasks.tasks.mlip_md import MlipMdTask
from aiida_tasks.transports.http import create_app

SLUG = "li-garnet-test"
AGENT_TOKEN = "agent-secret"
AGENT = {"Authorization": f"Bearer {AGENT_TOKEN}"}
APPROVER = {"Authorization": "Bearer approver-secret"}
SERVICE_SECRET = "svc-secret-value-0123456789"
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
MD_NOTE = "Thermalise Fe at 300 K with a short MLIP MD run to get frames for the EXAFS average."
EXAFS_NOTE = "Average the K-edge EXAFS of the first Fe site over the MD frames."
MD_STEPS, MD_TRAJ_EVERY = 20, 10
UNIT_CELLS = (2, 2, 2)
POLICY = make_policy(
    {
        "mlip.md.v1@1": {
            "targets": ["local"],
            "default_target": "local",
            "allow": {"model": ["mace-mp-0-medium"]},
        },
        "exafs.ensemble.v1@1": {"targets": ["local"], "default_target": "local"},
    }
)
FEFF_PREPEND = "module load feff"


@pytest.fixture
def scenario(aiida_profile_clean, dummy_model, tmp_path, monkeypatch):
    """The service in `locked` mode behind the HTTP transport, with real tasks and a fake submit."""
    monkeypatch.setenv("FAKE_SERVICE_TOKEN", SERVICE_SECRET)
    # The preflight runs `docker run janus --version`; no container runtime is available here.
    monkeypatch.setattr(janus_common, "janus_check", lambda label: (True, "janus is available"))
    classes = [MlipMdTask, ExafsEnsembleTask]
    harness = build_execution_harness(
        tmp_path,
        classes,
        policy=POLICY,
        mp={"mp-13": bulk("Fe", "bcc", a=2.87, cubic=True)},
        settings_overrides={
            "targets": {
                "local": {
                    "computer": "localhost",
                    "codes": {
                        "janus": "acc-janus@localhost",
                        "feff": "acc-feff@localhost",
                        "python": "acc-python@localhost",
                    },
                    "resources": {"default": {"num_machines": 1, "num_mpiprocs_per_machine": 1}},
                    "max_concurrent": 2,
                }
            }
        },
        environment=environment_record(make_settings(tmp_path), make_registry(*classes)),
    )
    harness.run(ensure_codes)
    # make_tokens writes the agent token to the file the settings name, so transcripts redact it.
    client = TestClient(create_app(harness.api, make_tokens(tmp_path, agent=AGENT_TOKEN)))
    yield harness, client
    close_harness(harness)


def test_phase1_acceptance(scenario, tmp_path):
    harness, client = scenario

    # 1. capabilities: locked, and a person approves the plan on every transport
    caps = get(client, "/capabilities")
    assert caps["policy_mode"] == "locked"
    assert caps["approval"]["*"] == "plan"
    assert set(caps["approval"].values()) == {"plan"}
    assert "core.local" in caps["approval"]

    # 2. an investigation and a session in it
    investigation = post(client, "/investigations", {"slug": SLUG, "goal": "Li garnet EXAFS"})
    assert investigation["slug"] == SLUG
    session = post(
        client,
        "/sessions",
        {"investigation": SLUG, "harness": "opencode", "model": "test-model", "goal": "run it"},
    )
    session_id = session["session_id"]
    assert session["state"] == "open"

    # 3. MD -> EXAFS with a why note per step. mlip.md.v1 has no protocol field, so the protocol
    # override is exafs.ensemble.v1's `protocol: fast` (the plugin default is moderate); the MD
    # step's own non-default choice, `timestep`, is recorded in its `overrides`.
    proposal = post(
        client,
        "/propose_run",
        {
            "investigation": SLUG,
            "session_id": session_id,
            "correlation_id": "acceptance-1",
            "steps": [
                {
                    "task_id": "mlip.md.v1",
                    "version": 1,
                    "note": MD_NOTE,
                    "inputs": {
                        "structure": {"mp_id": "mp-13"},
                        "supercell": list(UNIT_CELLS),
                        "steps": MD_STEPS,
                        "traj_every": MD_TRAJ_EVERY,
                        "timestep": 0.5,
                    },
                },
                {
                    "task_id": "exafs.ensemble.v1",
                    "version": 1,
                    "note": EXAFS_NOTE,
                    "inputs": {
                        "trajectory": {"step": 0, "output": "traj_output"},
                        "absorber": "Fe:0",
                        "edge": "K",
                        "protocol": "fast",
                    },
                },
            ],
        },
    )
    plan_id = proposal["plan_id"]
    assert proposal["state"] == "awaiting_approval"
    assert [step["transport"] for step in proposal["steps"]] == ["core.local", "core.local"]
    assert set(proposal["steps"][0]["options"]) == {"janus"}
    assert set(proposal["steps"][1]["options"]) == {"feff"}

    # 4. approval: refused for the agent token, stored for the approver
    refused = client.post(f"/plans/{plan_id}/approve", headers=AGENT)
    assert refused.status_code == 403
    assert approval_uuids(harness) == []

    approved = post(
        client, f"/plans/{plan_id}/approve", {"approver_name": "Ada Lovelace"}, headers=APPROVER
    )
    assert approved["state"] == "running"
    [first_approval] = approval_uuids(harness)
    assert harness.plans.get(plan_id).approval_uuid == first_approval

    plan = harness.plans.get(plan_id)
    content = node_content(harness, first_approval)
    assert content["spec"] == plan.spec
    assert [step["note"] for step in content["spec"]["steps"]] == [MD_NOTE, EXAFS_NOTE]
    assert content["steps"] == [0, 1]
    assert content["resolved"] == plan.resolved
    assert [step["transport"] for step in content["resolved"]] == ["core.local", "core.local"]
    assert content["resolved"][0]["options"]["janus"]["resources"] == {
        "num_machines": 1,
        "num_mpiprocs_per_machine": 1,
    }
    assert content["resolved"][1]["options"]["feff"]["prepend_text"] == "export OMP_NUM_THREADS=1"
    assert content["policy"] == POLICY.describe()
    assert content["policy_mode"] == "locked"
    assert content["fingerprints"] == {
        str(index): harness.registry.fingerprint(task) for index, task in enumerate(tasks(harness))
    }
    assert content["taskset_hash"] == harness.registry.taskset_hash
    assert content["approved_by"] == "Ada Lovelace"
    assert content["approved_via"] == "http"
    assert content["supersedes_approval"] is None
    assert (content["plan_id"], content["investigation"]) == (plan_id, SLUG)
    assert (content["session_id"], content["correlation_id"]) == (session_id, "acceptance-1")
    assert content["workspace"] == "test-workspace"
    assert node_extras(harness, first_approval) == {
        "aiida_tasks_kind": "approval",
        "plan_id": plan_id,
        "investigation": SLUG,
    }
    assert first_approval in group_members(harness)

    # 5. approving advanced the plan: step 0 is submitted, stamped and in the Group
    md_uuid = harness.plans.get(plan_id).step_refs[0]
    assert md_uuid is not None
    post(client, f"/plans/{plan_id}/advance", headers=AGENT)
    assert len(harness.submitter.calls) == 1  # advancing again submits nothing

    md_task, exafs_task = tasks(harness)
    md_extras = node_extras(harness, md_uuid)
    env_uuid = md_extras["environment"]
    assert md_extras == {
        "workspace": "test-workspace",
        "investigation": SLUG,
        "session": session_id,
        "plan_id": plan_id,
        "step": 0,
        "correlation_id": "acceptance-1",
        "task_id": "mlip.md.v1",
        "task_version": 1,
        "fingerprint": harness.registry.fingerprint(md_task),
        "approval": first_approval,
        "policy_mode": "locked",
        "trust": "registered",
        "note": MD_NOTE,
        "protocol": None,
        "overrides": {"ensemble": "nvt", "timestep": 0.5, "traj_every": MD_TRAJ_EVERY},
        "clean_workdir": "unsupported",
        "pins": json.loads(json.dumps(md_task.pins)),
        "environment": env_uuid,
    }
    assert set(md_extras) == STAMP_KEYS
    env = node_content(harness, env_uuid)
    assert env["taskset_hash"] == harness.registry.taskset_hash
    assert "aiida-core" in env["packages"]
    assert ENV_HASH_EXTRA in node_extras(harness, env_uuid)
    assert {md_uuid, env_uuid, first_approval} <= group_members(harness)

    # 6. the operator changes the feff options under step 1, which pauses the plan
    finish_step(harness, md_uuid, md_trajectory())
    harness.settings.targets["local"].resources["feff"] = {
        "num_machines": 1,
        "num_mpiprocs_per_machine": 1,
        "prepend_text": FEFF_PREPEND,
    }
    paused = post(client, f"/plans/{plan_id}/advance", headers=AGENT)
    assert paused["state"] == "paused"
    assert paused["pause_code"] == "differs"
    assert len(harness.submitter.calls) == 1
    [pause] = [e for e in harness.plans.events(plan_id) if e["kind"] == "paused"]
    [difference] = pause["detail"]["differences"]
    assert difference["field"] == "options"
    assert difference["approved"]["feff"]["prepend_text"] == "export OMP_NUM_THREADS=1"
    assert difference["now"]["feff"]["prepend_text"] == f"{FEFF_PREPEND}\nexport OMP_NUM_THREADS=1"

    assert client.post(f"/plans/{plan_id}/continue", headers=AGENT).status_code == 403
    resumed = post(
        client, f"/plans/{plan_id}/continue", {"approver_name": "Grace Hopper"}, headers=APPROVER
    )
    assert resumed["state"] == "running"
    second_approval = harness.plans.get(plan_id).approval_uuid
    assert second_approval not in (None, first_approval)
    assert set(approval_uuids(harness)) == {first_approval, second_approval}
    second = node_content(harness, second_approval)
    assert second["supersedes_approval"] == first_approval
    assert node_extras(harness, second_approval)["supersedes_approval"] == first_approval
    assert (second["approved_by"], second["approved_via"]) == ("Grace Hopper", "http")
    assert second["steps"] == [1]
    assert (
        second["resolved"][0]["options"]["feff"]["prepend_text"]
        == f"{FEFF_PREPEND}\nexport OMP_NUM_THREADS=1"
    )
    assert second_approval in group_members(harness)

    exafs_uuid = harness.plans.get(plan_id).step_refs[1]
    assert exafs_uuid is not None
    exafs_extras = node_extras(harness, exafs_uuid)
    assert exafs_extras["approval"] == second_approval
    assert set(exafs_extras) == STAMP_KEYS
    assert exafs_extras["step"] == 1
    assert exafs_extras["note"] == EXAFS_NOTE
    assert exafs_extras["protocol"] == "fast"
    assert exafs_extras["overrides"] == {
        "step_ids": [0, 10, 20],
        "batch_size": 3,
        "clean_scratch": True,
        "stream_chunk_size": 60,
        "precompute_potentials": True,
    }
    assert exafs_extras["clean_workdir"] == "unsupported"
    assert exafs_extras["environment"] == env_uuid
    assert node_extras(harness, md_uuid)["approval"] == first_approval
    assert {exafs_uuid, second_approval, env_uuid} <= group_members(harness)

    finish_step(harness, exafs_uuid)

    # 7. what_changed returns every event of the investigation in order, page by page
    changes = get(client, f"/investigations/{SLUG}/changes", after_seq=0)
    events = changes["events"]
    seqs = [event["seq"] for event in events]
    assert seqs == sorted(set(seqs))
    assert changes["next_after"] == seqs[-1]
    assert in_order(
        [event["kind"] for event in events],
        [
            "investigation_created",
            "session_started",
            "proposed",
            "approved",
            "submitted",
            "paused",
            "continued",
            "submitted",
        ],
    )
    assert {event["investigation"] for event in events} == {SLUG}
    by_kind = {event["kind"]: event for event in events}
    assert by_kind["approved"]["detail"]["approval"] == first_approval
    assert by_kind["continued"]["detail"]["supersedes_approval"] == first_approval
    assert paged_seqs(client, limit=3) == seqs

    # 8. the session ends with a transcript that has secrets and a huge tool output
    ended = post(
        client,
        f"/sessions/{session_id}/end",
        {"transcript": transcript_text()},
        headers=AGENT,
    )
    assert ended["state"] == "ended"
    assert ended["ended_by"] == "client"
    transcript_uuid = ended["transcript_uuid"]
    stored = harness.run(lambda: orm.load_node(uuid=transcript_uuid).get_content())
    assert "[REDACTED:FAKE_SERVICE_TOKEN]" in stored
    assert "[REDACTED:AGENT_TOKEN]" in stored
    assert SERVICE_SECRET not in stored
    assert AGENT_TOKEN not in stored
    assert "[truncated, " in stored
    assert len(stored) < 20_000
    assert "line 00000" in stored
    assert node_extras(harness, transcript_uuid)["session"] == session_id
    assert transcript_uuid in group_members(harness)
    session_extras = node_extras(harness, session_id)
    assert session_extras["state"] == "ended"
    assert session_extras["transcript"] == transcript_uuid
    assert session_id in group_members(harness)
    tail = get(client, f"/investigations/{SLUG}/changes", after_seq=seqs[-1])["events"]
    assert [event["kind"] for event in tail][-1] == "session_ended"

    # 9. the Group exports to an archive that imports, whole, into a fresh storage. Extras always
    # travel with create_archive (it has no switch for them); import_new_extras is set explicitly.
    archive = tmp_path / "li-garnet-test.aiida"
    expected = harness.run(snapshot, group_label(SLUG))
    harness.run(export_group, SLUG, archive)
    imported, everything = harness.run(import_into_fresh_storage, archive)

    assert imported == expected
    outputs = md_outputs(harness, md_uuid)
    assert outputs
    assert outputs <= everything
    kinds = {uuid: node["type"] for uuid, node in imported.items()}
    assert {md_uuid, exafs_uuid} <= kinds.keys()
    assert {first_approval, second_approval, session_id, transcript_uuid, env_uuid} <= kinds.keys()
    assert imported[first_approval]["extras"]["aiida_tasks_kind"] == "approval"
    assert imported[transcript_uuid]["content"] == stored
    assert imported[md_uuid]["extras"] == md_extras
    assert set(imported[exafs_uuid]["extras"]) == STAMP_KEYS
    assert imported[exafs_uuid]["extras"]["approval"] == second_approval


# ---- helpers -----------------------------------------------------------------------------


def get(client: TestClient, path: str, **params: Any) -> Any:
    response = client.get(path, headers=AGENT, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def post(client: TestClient, path: str, body: Any = None, *, headers=AGENT) -> Any:
    response = client.post(path, headers=headers, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def in_order(kinds: list[str], wanted: list[str]) -> bool:
    """True when `wanted` is a subsequence of `kinds`."""
    remaining = iter(kinds)
    return all(kind in remaining for kind in wanted)


def paged_seqs(client: TestClient, limit: int) -> list[int]:
    seqs: list[int] = []
    after = 0
    while True:
        page = get(client, f"/investigations/{SLUG}/changes", after_seq=after, limit=limit)
        if not page["events"]:
            return seqs
        assert len(page["events"]) <= limit
        seqs.extend(event["seq"] for event in page["events"])
        assert page["next_after"] == seqs[-1]
        after = page["next_after"]


def transcript_text() -> str:
    big_output = "\n".join(
        f"line {i:05d} {SERVICE_SECRET if i in (0, 800) else 'x' * 50}" for i in range(1700)
    )
    messages = [
        {"role": "user", "content": "Run the MD and the EXAFS."},
        {"role": "assistant", "content": f"Calling the API with Bearer {AGENT_TOKEN}."},
        {"role": "tool", "tool": "bash", "content": big_output},
    ]
    assert len(big_output.encode()) > 100_000
    return "\n".join(json.dumps(message) for message in messages) + "\n"


def tasks(harness) -> list[Any]:
    return [harness.registry.get("mlip.md.v1", 1), harness.registry.get("exafs.ensemble.v1", 1)]


def ensure_codes() -> None:
    computer = orm.load_computer("localhost")
    orm.InstalledCode(
        label="acc-janus",
        computer=computer,
        filepath_executable="/bin/true",
        default_calc_job_plugin="mlip.md",
    ).store()
    orm.InstalledCode(label="acc-feff", computer=computer, filepath_executable="/bin/true").store()
    orm.InstalledCode(
        label="acc-python", computer=computer, filepath_executable="/bin/true"
    ).store()


def finish_step(harness, uuid: str, outputs: dict | None = None) -> None:
    """End a fake process as the daemon would: finished, with its outputs, and sealed (an archive
    refuses a process that is not)."""

    def go():
        node = orm.load_node(uuid=uuid)
        finish(node, outputs=outputs)
        node.seal()

    harness.run(go)


def md_trajectory() -> dict[str, orm.TrajectoryData]:
    """The trajectory of the supercell the EXAFS step reads, as the fake MD run leaves it."""
    return {"traj_output": bcc_trajectory(reps=UNIT_CELLS[0], n_frames=3, store=False)}


def node_extras(harness, uuid: str) -> dict:
    extras = harness.run(lambda: dict(orm.load_node(uuid=uuid).base.extras.all))
    return {key: value for key, value in extras.items() if not key.startswith("_aiida")}


def node_content(harness, uuid: str) -> dict:
    return harness.run(lambda: orm.load_node(uuid=uuid).get_dict())


def group_members(harness) -> set[str]:
    return harness.run(lambda: {n.uuid for n in orm.load_group(label=group_label(SLUG)).nodes})


def approval_uuids(harness) -> list[str]:
    def query():
        qb = orm.QueryBuilder()
        qb.append(orm.Dict, filters={"extras.aiida_tasks_kind": "approval"})
        return [node.uuid for node in qb.all(flat=True)]

    return harness.run(query)


def export_group(slug: str, path: Path) -> None:
    create_archive([orm.load_group(label=group_label(slug))], path)


def snapshot(label: str, backend=None) -> dict[str, dict]:
    """uuid -> type, attributes, user extras and file content of every node in the Group `label`,
    read from `backend` (the default storage when None)."""
    qb = orm.QueryBuilder(backend=backend)
    qb.append(orm.Group, filters={"label": label}, tag="group")
    qb.append(orm.Node, with_group="group")
    found = {}
    for node in qb.all(flat=True):
        content = node.get_content() if isinstance(node, orm.SinglefileData) else None
        found[node.uuid] = {
            "type": node.node_type,
            "attributes": dict(node.base.attributes.all),
            "extras": {k: v for k, v in node.base.extras.all.items() if not k.startswith("_")},
            "content": content,
        }
    return found


def md_outputs(harness, process_uuid: str) -> set[str]:
    def query():
        node = orm.load_node(uuid=process_uuid)
        return {link.node.uuid for link in node.base.links.get_outgoing().all()}

    return harness.run(query)


def import_into_fresh_storage(archive: Path) -> tuple[dict[str, dict], set[str]]:
    """Import into an empty in-memory SQLite storage and snapshot the investigation Group there.
    Also returns the uuid of every node the storage holds."""
    from aiida.storage.sqlite_temp import SqliteTempBackend

    backend = SqliteTempBackend(SqliteTempBackend.create_profile("acceptance-fresh"))
    try:
        import_archive(archive, backend=backend, import_new_extras=True)
        qb = orm.QueryBuilder(backend=backend)
        qb.append(orm.Node, project="uuid")
        return snapshot(group_label(SLUG), backend=backend), set(qb.all(flat=True))
    finally:
        backend.close()
