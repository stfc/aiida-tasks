"""propose_run, search_tasks and approve through the AiidaTasks facade (no broker).

Covers resolution, every rejection, structure chaining and provenance, fingerprint and
immutability checks, and supersession. Execution is a fake that records calls.
"""

from __future__ import annotations

import pytest
from aiida import orm
from pydantic import ValidationError
from pymatgen.core import Lattice, Structure
from stubs import (
    INVESTIGATION,
    POLICY,
    FakeResults,
    FlagsTask,
    GatedTask,
    NoopTask,
    StructureConsumer,
    StructureProducer,
    build_harness,
    close_harness,
    make_policy,
    make_registry,
    si_cubic,
)

from aiida_tasks.api import AiidaTasks
from aiida_tasks.models import InvestigationSpec, PlanSpec, SessionStart, StepSpec, TaskError
from aiida_tasks.planning import Availability

MP_OK = {"mp-1": si_cubic()}
PRODUCE = StepSpec(task_id="stub.structure.v1", version=1, inputs={"structure": {"mp_id": "mp-1"}})
WORKER = "aiida-worker"


@pytest.fixture
def harness_factory(aiida_profile, tmp_path):
    made = []

    def factory(classes, **kwargs):
        subdir = tmp_path / f"harness{len(made)}"
        subdir.mkdir()
        harness = build_harness(subdir, classes, **kwargs)
        made.append(harness)
        return harness

    yield factory
    for harness in made:
        close_harness(harness)


@pytest.fixture(autouse=True)
def _reset_preflight_calls():
    GatedTask.preflight_calls.clear()
    yield
    GatedTask.preflight_calls.clear()


def _codes(error: TaskError) -> set[str]:
    return {issue.code for issue in error.issues}


def _stored(node):
    node.store()
    return node


def _node_count(harness) -> int:
    return harness.run(lambda: orm.QueryBuilder().append(orm.Node).count())


def _plan_count(harness) -> int:
    return len(harness.plans.list())


# ---- search_tasks --------------------------------------------------------------------


def test_search_lists_loaded_tasks_with_fingerprints_and_unavailable_targets(harness_factory):
    harness = harness_factory([StructureProducer, GatedTask])
    summary = {t.id: t for t in harness.api.search_tasks()}
    assert set(summary) == {"stub.structure.v1", "stub.gated.v1"}
    assert summary["stub.structure.v1"].input_schema is None
    assert summary["stub.structure.v1"].usage is None
    assert summary["stub.structure.v1"].examples is None

    found = {t.id: t for t in harness.api.search_tasks(detail="full")}

    assert set(found) == {"stub.structure.v1", "stub.gated.v1"}
    producer = found["stub.structure.v1"]
    assert producer.fingerprint == harness.registry.fingerprint(
        harness.registry.get("stub.structure.v1", 1)
    )
    assert "structure" in producer.input_schema["properties"]
    assert producer.outputs["structure"] == "StructureData"
    assert producer.unavailable == {}

    gated = found["stub.gated.v1"]
    assert "janus 9.9" in gated.unavailable["local"]
    assert "scarf" in gated.unavailable["scarf"] and "janus" in gated.unavailable["scarf"]
    assert [t.id for t in harness.api.search_tasks("RELAX")] == ["stub.structure.v1"]


# ---- propose: the happy path ----------------------------------------------------------


def test_propose_resolves_the_step_and_stores_the_plan(harness_factory):
    harness = harness_factory([StructureProducer], mp=MP_OK)
    response = harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE]))

    assert response.state == "awaiting_approval"
    assert response.approve_url == f"http://test.invalid/approve/{response.plan_id}"
    assert response.correlation_id.startswith("corr_")
    step = response.steps[0]
    assert (step.task_id, step.version, step.target) == ("stub.structure.v1", 1, "local")
    assert step.fingerprint == harness.registry.fingerprint(
        harness.registry.get("stub.structure.v1", 1)
    )
    assert step.predicted["quantities"]["natoms"] == 8.0
    assert step.predicted["structure"]["natoms"] == 8
    assert response.structure["formula"] == "Si8"
    assert response.structure["step"] == 0
    assert response.taskset_hash == harness.registry.taskset_hash
    assert response.policy == harness.policy.describe()

    stored = harness.plans.get(response.plan_id)
    assert stored.spec["steps"][0]["version"] == 1
    assert stored.spec["steps"][0]["target"] == "local"
    assert stored.structures["0"]["source"] == {"mp_id": "mp-1"}
    assert stored.structures["0"]["node_uuid"] is None
    assert stored.step_refs == [None]
    assert harness.mp_threads == [WORKER]


def test_propose_carries_investigation_session_and_note_onto_the_plan(harness_factory):
    harness = harness_factory([StructureProducer], mp=MP_OK)
    step = PRODUCE.model_copy(update={"note": "why this one"})
    harness.api.create_investigation(InvestigationSpec(slug="si-study"))
    session = harness.api.session_start(SessionStart(investigation="si-study", harness="h"))
    sid = session.session_id
    response = harness.api.propose_run(
        PlanSpec(investigation="si-study", session_id=sid, steps=[step])
    )

    assert (response.investigation, response.session_id) == ("si-study", sid)
    stored = harness.plans.get(response.plan_id)
    assert (stored.investigation, stored.session_id) == ("si-study", sid)
    assert stored.spec["investigation"] == "si-study"
    assert stored.spec["steps"][0]["note"] == "why this one"
    (event,) = harness.plans.events(response.plan_id)
    assert event["kind"] == "proposed"
    assert event["investigation"] == "si-study"
    assert harness.api.get_proposal(response.plan_id).investigation == "si-study"
    assert harness.api.plan_events(response.plan_id).events[0].investigation == "si-study"


def test_propose_without_a_session_leaves_it_empty(harness_factory):
    harness = harness_factory([StructureProducer], mp=MP_OK)
    response = harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE]))
    assert response.session_id is None
    assert harness.plans.get(response.plan_id).session_id is None


def test_get_proposal_rebuilds_the_view_in_any_state(harness_factory):
    harness = harness_factory([StructureProducer], mp=MP_OK)
    proposed = harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE]))

    view = harness.api.get_proposal(proposed.plan_id)
    assert view == proposed

    harness.plans.update(proposed.plan_id, state="stopped")
    assert harness.api.get_proposal(proposed.plan_id).state == "stopped"


def test_get_proposal_for_an_unknown_plan_is_404(harness_factory):
    harness = harness_factory([StructureProducer])
    with pytest.raises(TaskError) as excinfo:
        harness.api.get_proposal("plan_000000000000")
    assert excinfo.value.status == 404
    assert _codes(excinfo.value) == {"unknown_plan"}


def test_supplied_correlation_id_is_kept(harness_factory):
    harness = harness_factory([NoopTask])
    response = harness.api.propose_run(
        PlanSpec(
            investigation=INVESTIGATION,
            steps=[StepSpec(task_id="stub.noop.v1", version=1, inputs={"value": 1})],
            correlation_id="corr-abc",
        )
    )
    assert response.correlation_id == "corr-abc"


def test_warnings_are_returned_with_the_step_and_do_not_reject_it(harness_factory):
    harness = harness_factory([FlagsTask])
    response = harness.api.propose_run(
        PlanSpec(
            investigation=INVESTIGATION,
            steps=[StepSpec(task_id="stub.flags.v1", version=1, inputs={"value": 50})],
        )
    )
    warning = response.steps[0].warnings[0]
    assert warning.code == "value_large"
    assert warning.field == "steps[0].value"


# ---- propose: rejections store nothing ---------------------------------------------------


def test_bad_input_is_refused_and_nothing_is_stored(harness_factory):
    harness = harness_factory([NoopTask])
    before = (_node_count(harness), _plan_count(harness))
    bad = StepSpec(task_id="stub.noop.v1", version=1, inputs={"value": "many"})

    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[bad]))

    assert excinfo.value.status == 422
    assert excinfo.value.issues[0].code == "invalid_input"
    assert excinfo.value.issues[0].field == "steps[0].value"
    assert (_node_count(harness), _plan_count(harness)) == before


def test_unknown_task_and_version_are_refused(harness_factory):
    harness = harness_factory([NoopTask])
    with pytest.raises(TaskError) as unknown:
        harness.api.propose_run(
            PlanSpec(investigation=INVESTIGATION, steps=[StepSpec(task_id="nope.v1", version=1)])
        )
    assert _codes(unknown.value) == {"unknown_task"}

    with pytest.raises(TaskError) as version:
        harness.api.propose_run(
            PlanSpec(
                investigation=INVESTIGATION, steps=[StepSpec(task_id="stub.noop.v1", version=9)]
            )
        )
    assert _codes(version.value) == {"unknown_task_version"}
    assert "[1]" in version.value.issues[0].hint


def test_a_version_is_required_by_the_spec():
    with pytest.raises(ValidationError):
        StepSpec(task_id="stub.noop.v1", inputs={})


def test_a_task_version_without_a_policy_entry_cannot_be_proposed(harness_factory):
    policy = make_policy({"stub.noop.v1@1": {"targets": ["local"], "default_target": "local"}})
    harness = harness_factory([NoopTask, GatedTask], policy=policy)
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(
            PlanSpec(
                investigation=INVESTIGATION, steps=[StepSpec(task_id="stub.gated.v1", version=1)]
            )
        )
    assert _codes(excinfo.value) == {"task_not_in_policy"}


def test_unknown_target_is_refused(harness_factory):
    harness = harness_factory([NoopTask])
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(
            PlanSpec(
                investigation=INVESTIGATION,
                steps=[StepSpec(task_id="stub.noop.v1", version=1, target="nowhere")],
            )
        )
    assert _codes(excinfo.value) == {"unknown_target"}


def test_a_target_the_task_does_not_support_is_refused(harness_factory):
    harness = harness_factory([StructureProducer], mp=MP_OK)
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(
            PlanSpec(
                investigation=INVESTIGATION,
                steps=[
                    StepSpec(
                        task_id="stub.structure.v1",
                        version=1,
                        inputs={"structure": {"mp_id": "mp-1"}},
                        target="scarf",
                    )
                ],
            )
        )
    assert _codes(excinfo.value) == {"target_unsupported"}


def test_missing_code_for_a_required_role_names_the_target_and_role(harness_factory):
    harness = harness_factory([GatedTask])
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(
            PlanSpec(
                investigation=INVESTIGATION,
                steps=[StepSpec(task_id="stub.gated.v1", version=1, target="scarf")],
            )
        )
    assert _codes(excinfo.value) == {"missing_role_code"}
    message = excinfo.value.issues[0].message
    assert "scarf" in message and "janus" in message
    assert GatedTask.preflight_calls == []


def test_limit_exceeded_is_refused(harness_factory):
    policy = make_policy(
        {
            "stub.structure.v1@1": {
                "targets": ["local"],
                "default_target": "local",
                "limits": {"natoms": 4},
            }
        }
    )
    harness = harness_factory([StructureProducer], mp=MP_OK, policy=policy)
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE]))
    assert _codes(excinfo.value) == {"limit_exceeded"}
    assert excinfo.value.issues[0].field == "steps[0].natoms"


def test_allowlisted_field_must_be_on_the_policy_list(harness_factory):
    harness = harness_factory([FlagsTask])
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(
            PlanSpec(
                investigation=INVESTIGATION,
                steps=[StepSpec(task_id="stub.flags.v1", version=1, inputs={"model": "model-b"})],
            )
        )
    assert _codes(excinfo.value) == {"value_not_allowed"}
    assert excinfo.value.issues[0].field == "steps[0].model"


def test_an_unavailable_task_is_refused_with_the_preflight_reason(harness_factory):
    harness = harness_factory([GatedTask])
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(
            PlanSpec(
                investigation=INVESTIGATION, steps=[StepSpec(task_id="stub.gated.v1", version=1)]
            )
        )
    assert _codes(excinfo.value) == {"task_unavailable"}
    assert "janus 9.9" in excinfo.value.issues[0].message


def test_preflight_answers_are_cached_for_the_ttl(harness_factory):
    now = [0.0]
    harness = harness_factory(
        [GatedTask], availability=Availability(clock=lambda: now[0], ttl_s=60.0)
    )
    gated = PlanSpec(
        investigation=INVESTIGATION, steps=[StepSpec(task_id="stub.gated.v1", version=1)]
    )
    for _ in range(2):
        with pytest.raises(TaskError):
            harness.api.propose_run(gated)
    harness.api.search_tasks()
    assert GatedTask.preflight_calls == ["local"]

    now[0] = 61.0
    harness.api.search_tasks()
    assert GatedTask.preflight_calls == ["local", "local"]


def test_partial_occupancy_is_refused(harness_factory):
    disordered = Structure(Lattice.cubic(4.0), [{"Fe": 0.5, "Co": 0.5}], [[0, 0, 0]])
    harness = harness_factory([StructureProducer], mp={"mp-99": disordered})
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(
            PlanSpec(
                investigation=INVESTIGATION,
                steps=[
                    StepSpec(
                        task_id="stub.structure.v1",
                        version=1,
                        inputs={"structure": {"mp_id": "mp-99"}},
                    )
                ],
            )
        )
    assert _codes(excinfo.value) == {"partial_occupancy"}


def test_node_references_are_checked_for_type(harness_factory):
    harness = harness_factory([NoopTask])
    int_uuid = harness.run(lambda: _stored(orm.Int(3)).uuid)
    structure_uuid = harness.run(lambda: _stored(orm.StructureData(ase=si_cubic())).uuid)

    def with_reference(uuid: str) -> PlanSpec:
        step = StepSpec(task_id="stub.noop.v1", version=1, inputs={"reference": {"uuid": uuid}})
        return PlanSpec(investigation=INVESTIGATION, steps=[step])

    assert harness.api.propose_run(with_reference(int_uuid)).state == "awaiting_approval"
    with pytest.raises(TaskError) as wrong:
        harness.api.propose_run(with_reference(structure_uuid))
    assert _codes(wrong.value) == {"wrong_node_type"}
    with pytest.raises(TaskError) as unknown:
        harness.api.propose_run(with_reference("00000000-0000-0000-0000-000000000000"))
    assert _codes(unknown.value) == {"unknown_node"}


def test_step_reference_must_name_an_earlier_step_and_a_matching_port(harness_factory):
    harness = harness_factory([StructureProducer, NoopTask], mp=MP_OK)

    def noop_referring(step: int, output: str) -> StepSpec:
        reference = {"step": step, "output": output}
        return StepSpec(task_id="stub.noop.v1", version=1, inputs={"reference": reference})

    with pytest.raises(TaskError) as forward:
        harness.api.propose_run(
            PlanSpec(investigation=INVESTIGATION, steps=[noop_referring(1, "result"), PRODUCE])
        )
    assert _codes(forward.value) == {"step_ref_not_earlier"}

    with pytest.raises(TaskError) as unknown_port:
        harness.api.propose_run(
            PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE, noop_referring(0, "nope")])
        )
    assert _codes(unknown_port.value) == {"unknown_output_port"}
    assert "structure" in unknown_port.value.issues[0].hint

    with pytest.raises(TaskError) as wrong_type:
        harness.api.propose_run(
            PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE, noop_referring(0, "structure")])
        )
    assert _codes(wrong_type.value) == {"wrong_output_type"}
    assert wrong_type.value.issues[0].field == "steps[1].inputs.reference"

    ok = harness.api.propose_run(
        PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE, noop_referring(0, "result")])
    )
    assert ok.steps[1].task_id == "stub.noop.v1"


# ---- propose: structure chaining ------------------------------------------------------


def _chained(output: str = "structure", step: int = 0, supercell=(2, 1, 1)) -> StepSpec:
    return StepSpec(
        task_id="stub.consume.v1",
        version=1,
        inputs={"structure": {"step": step, "output": output}, "supercell": list(supercell)},
    )


def test_structure_chained_from_a_structure_output_is_accepted(harness_factory):
    harness = harness_factory([StructureProducer, StructureConsumer], mp=MP_OK)
    response = harness.api.propose_run(
        PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE, _chained()])
    )

    consumer = response.steps[1]
    assert consumer.predicted["quantities"]["natoms"] == 16.0
    assert consumer.inputs["structure"] == {"step": 0, "output": "structure"}
    assert response.structure["step"] == 0

    stored = harness.plans.get(response.plan_id)
    assert stored.structures["1"] == {
        "source": {"step": 0, "output": "structure"},
        "summary": None,
        "node_uuid": None,
    }


def test_structure_chained_from_a_non_structure_output_is_refused(harness_factory):
    harness = harness_factory([NoopTask, StructureConsumer], mp=MP_OK)
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(
            PlanSpec(
                investigation=INVESTIGATION,
                steps=[StepSpec(task_id="stub.noop.v1", version=1), _chained(output="result")],
            )
        )
    assert _codes(excinfo.value) == {"wrong_output_type"}
    assert excinfo.value.issues[0].field == "steps[1].inputs.structure"


def test_structure_chain_must_name_an_earlier_step_and_a_real_port(harness_factory):
    harness = harness_factory([StructureProducer, StructureConsumer], mp=MP_OK)
    with pytest.raises(TaskError) as forward:
        harness.api.propose_run(
            PlanSpec(investigation=INVESTIGATION, steps=[_chained(step=1), PRODUCE])
        )
    assert _codes(forward.value) == {"step_ref_not_earlier"}

    with pytest.raises(TaskError) as port:
        harness.api.propose_run(
            PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE, _chained(output="nope")])
        )
    assert _codes(port.value) == {"unknown_output_port"}


class LabelledStructure(orm.StructureData):
    """A StructureData subclass, as a plugin may store."""


class LabelledProducer(StructureProducer):
    id = "stub.labelled.v1"
    output_types = {"structure": "LabelledStructure"}


class NeedsLabel(NoopTask):
    id = "stub.needs-label.v1"
    ref_fields = {"reference": "LabelledStructure"}


class UnknownTypeProducer(NoopTask):
    id = "stub.unknown-type.v1"
    output_types = {"result": "NoSuchData"}


class XasProducer(NoopTask):
    """Outputs aiida-feff's XasData, which lives in an aiida.data plugin, not in aiida.orm."""

    id = "stub.xas.v1"
    output_types = {"result": "XasData"}


SUBTYPE_TASKS = {
    **POLICY["tasks"],
    "stub.labelled.v1@1": {"targets": ["local"], "default_target": "local"},
    "stub.needs-label.v1@1": {"targets": ["local"], "default_target": "local"},
    "stub.unknown-type.v1@1": {"targets": ["local"], "default_target": "local"},
    "stub.xas.v1@1": {"targets": ["local"], "default_target": "local"},
}


@pytest.fixture
def labelled_structure(monkeypatch):
    monkeypatch.setattr(orm, "LabelledStructure", LabelledStructure, raising=False)
    return LabelledStructure


def _subtype_harness(harness_factory, classes):
    return harness_factory(classes, mp=MP_OK, policy=make_policy(SUBTYPE_TASKS))


def _noop_reading(task_id: str, output: str, producer: int = 0) -> StepSpec:
    reference = {"step": producer, "output": output}
    return StepSpec(task_id=task_id, version=1, inputs={"reference": reference})


def test_structure_chained_from_a_structure_subclass_output_is_accepted(
    harness_factory, labelled_structure
):
    harness = _subtype_harness(harness_factory, [LabelledProducer, StructureConsumer])
    labelled = StepSpec(
        task_id="stub.labelled.v1", version=1, inputs={"structure": {"mp_id": "mp-1"}}
    )
    response = harness.api.propose_run(
        PlanSpec(investigation=INVESTIGATION, steps=[labelled, _chained()])
    )

    assert response.steps[1].predicted["quantities"]["natoms"] == 16.0


def test_a_structure_output_does_not_satisfy_a_subclass_reference(
    harness_factory, labelled_structure
):
    harness = _subtype_harness(harness_factory, [StructureProducer, NeedsLabel])
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(
            PlanSpec(
                investigation=INVESTIGATION,
                steps=[PRODUCE, _noop_reading("stub.needs-label.v1", "structure")],
            )
        )
    assert _codes(excinfo.value) == {"wrong_output_type"}


def test_an_unrelated_output_type_is_still_refused(harness_factory):
    harness = _subtype_harness(harness_factory, [XasProducer, NoopTask])
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(
            PlanSpec(
                investigation=INVESTIGATION,
                steps=[
                    StepSpec(task_id="stub.xas.v1", version=1),
                    _noop_reading("stub.noop.v1", "result"),
                ],
            )
        )
    assert _codes(excinfo.value) == {"wrong_output_type"}
    assert "XasData" in excinfo.value.issues[0].message


def test_an_output_type_name_that_is_not_a_data_class_is_reported_not_raised(harness_factory):
    harness = _subtype_harness(harness_factory, [UnknownTypeProducer, NoopTask])
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(
            PlanSpec(
                investigation=INVESTIGATION,
                steps=[
                    StepSpec(task_id="stub.unknown-type.v1", version=1),
                    _noop_reading("stub.noop.v1", "result"),
                ],
            )
        )
    assert _codes(excinfo.value) == {"unresolved_type"}


# ---- approve --------------------------------------------------------------------------


def test_approve_stores_the_structure_and_hands_the_plan_to_execution(harness_factory):
    harness = harness_factory([StructureProducer], mp=MP_OK)
    proposed = harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE]))

    response = harness.api.approve(proposed.plan_id)

    assert response.plan_id == proposed.plan_id
    assert harness.execution.advanced == [proposed.plan_id]
    plan = harness.plans.get(proposed.plan_id)
    assert plan.state == "running"
    assert plan.approved_at is not None
    node_uuid = plan.structures["0"]["node_uuid"]
    assert node_uuid is not None

    def inspect(uuid: str):
        node = orm.load_node(uuid=uuid)
        return node.get_ase().get_chemical_formula(), node.base.extras.get("plan_id")

    assert harness.run(inspect, node_uuid) == ("Si8", proposed.plan_id)


def test_supercell_is_a_derived_node_linked_to_its_parent(harness_factory):
    harness = harness_factory([StructureProducer], mp=MP_OK)
    step = StepSpec(
        task_id="stub.structure.v1",
        version=1,
        inputs={"structure": {"mp_id": "mp-1"}, "supercell": [2, 1, 1]},
    )
    proposed = harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[step]))
    harness.api.approve(proposed.plan_id)
    node_uuid = harness.plans.get(proposed.plan_id).structures["0"]["node_uuid"]

    def provenance(uuid: str):
        derived = orm.load_node(uuid=uuid)
        parent = derived.creator.inputs.structure
        return derived.get_ase().get_chemical_formula(), parent.base.extras.get("plan_id")

    assert harness.run(provenance, node_uuid) == ("Si16", proposed.plan_id)


def test_a_uuid_source_is_used_as_stored_when_not_supercelled(harness_factory):
    harness = harness_factory([StructureProducer])
    stored_uuid = harness.run(lambda: _stored(orm.StructureData(ase=si_cubic())).uuid)
    step = StepSpec(
        task_id="stub.structure.v1", version=1, inputs={"structure": {"uuid": stored_uuid}}
    )
    proposed = harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[step]))
    harness.api.approve(proposed.plan_id)
    assert harness.plans.get(proposed.plan_id).structures["0"]["node_uuid"] == stored_uuid


def test_a_chained_structure_is_resolved_at_advance_not_at_approval(harness_factory):
    harness = harness_factory([StructureProducer, StructureConsumer], mp=MP_OK)
    proposed = harness.api.propose_run(
        PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE, _chained()])
    )
    harness.api.approve(proposed.plan_id)
    plan = harness.plans.get(proposed.plan_id)
    assert plan.structures["0"]["node_uuid"] is not None
    assert plan.structures["1"]["node_uuid"] is None


def test_approval_is_refused_when_a_task_changed_since_the_proposal(harness_factory):
    harness = harness_factory([StructureProducer], mp=MP_OK)
    proposed = harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE]))
    changed = AiidaTasks(
        harness.settings,
        make_registry(StructureProducer, dist_version="2.0"),
        harness.policy,
        harness.plans,
        harness.worker,
        harness.execution,
        FakeResults(),
        mp_fetcher=lambda _: si_cubic(),
    )

    with pytest.raises(TaskError) as excinfo:
        changed.approve(proposed.plan_id)

    assert excinfo.value.status == 409
    assert _codes(excinfo.value) == {"fingerprint_changed"}
    assert excinfo.value.issues[0].field == "steps[0]"
    assert harness.plans.get(proposed.plan_id).state == "awaiting_approval"
    assert harness.execution.advanced == []


def test_approval_is_refused_when_the_structure_source_changed(harness_factory):
    harness = harness_factory([StructureProducer], mp=MP_OK)
    proposed = harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE]))
    harness.mp["mp-1"] = si_cubic().repeat(2)

    with pytest.raises(TaskError) as excinfo:
        harness.api.approve(proposed.plan_id)

    assert _codes(excinfo.value) == {"structure_changed"}
    assert harness.plans.get(proposed.plan_id).state == "awaiting_approval"


def test_an_approved_plan_cannot_be_approved_again(harness_factory):
    harness = harness_factory([StructureProducer], mp=MP_OK)
    proposed = harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE]))
    harness.api.approve(proposed.plan_id)

    with pytest.raises(TaskError) as excinfo:
        harness.api.approve(proposed.plan_id)

    assert excinfo.value.status == 409
    assert _codes(excinfo.value) == {"conflict"}
    assert harness.execution.advanced == [proposed.plan_id]


def test_approving_an_unknown_plan_is_404(harness_factory):
    harness = harness_factory([StructureProducer])
    with pytest.raises(TaskError) as excinfo:
        harness.api.approve("plan_000000000000")
    assert excinfo.value.status == 404


# ---- supersession -----------------------------------------------------------------------


def test_approving_a_superseding_plan_closes_the_old_one(harness_factory):
    harness = harness_factory([StructureProducer], mp=MP_OK)
    old = harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE]))
    harness.api.approve(old.plan_id)
    new = harness.api.propose_run(
        PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE], supersedes=old.plan_id)
    )

    harness.api.approve(new.plan_id)

    closed = harness.plans.get(old.plan_id)
    assert closed.state == "superseded"
    assert closed.superseded_by == new.plan_id
    chains = {c.plan_id: c for c in harness.api.list_chains()}
    assert chains[old.plan_id].superseded_by == new.plan_id
    assert [c.plan_id for c in harness.api.list_chains(active=True)] == [new.plan_id]


def test_supersession_is_refused_while_the_old_plan_has_live_steps(harness_factory):
    harness = harness_factory([StructureProducer], mp=MP_OK)
    old = harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE]))
    harness.api.approve(old.plan_id)
    harness.execution.live.add(old.plan_id)
    new = harness.api.propose_run(
        PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE], supersedes=old.plan_id)
    )

    with pytest.raises(TaskError) as excinfo:
        harness.api.approve(new.plan_id)

    assert _codes(excinfo.value) == {"conflict"}
    assert harness.plans.get(new.plan_id).state == "awaiting_approval"
    assert harness.plans.get(old.plan_id).state == "running"


def test_supersedes_must_name_an_existing_plan(harness_factory):
    harness = harness_factory([StructureProducer], mp=MP_OK)
    with pytest.raises(TaskError) as excinfo:
        harness.api.propose_run(
            PlanSpec(investigation=INVESTIGATION, steps=[PRODUCE], supersedes="plan_000000000000")
        )
    assert _codes(excinfo.value) == {"unknown_plan"}


# ---- get_proposal CIF redaction and list_chains discovery ---------------------------------


def test_proposal_redacts_inline_cifs_unless_requested(harness_factory):
    cif = Structure(Lattice.cubic(5.43), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]]).to(
        fmt="cif"
    )
    harness = harness_factory([StructureProducer], mp=MP_OK)
    cif_step = StepSpec(task_id="stub.structure.v1", version=1, inputs={"structure": {"cif": cif}})
    proposed = harness.api.propose_run(
        PlanSpec(investigation=INVESTIGATION, steps=[cif_step, PRODUCE])
    )

    redacted = proposed.steps[0].inputs["structure"]
    assert redacted["cif_omitted"] is True
    assert redacted["cif_bytes"] == len(cif.encode("utf-8"))
    assert redacted["formula"] == "Si2"
    assert redacted["natoms"] == 2
    assert proposed.steps[1].inputs["structure"] == {"mp_id": "mp-1"}

    assert harness.api.get_proposal(proposed.plan_id).steps[0].inputs["structure"] == redacted
    with_cif = harness.api.get_proposal(proposed.plan_id, include_cifs=True)
    assert with_cif.steps[0].inputs["structure"] == {"cif": cif}
    # Approval still materialises from the stored CIF without error.
    harness.api.approve(proposed.plan_id)


def test_list_chains_returns_newest_first_with_metadata_and_filters(harness_factory):
    au = Structure(Lattice.cubic(4.08), ["Au"], [[0, 0, 0]])
    mapi = Structure(
        Lattice.cubic(6.3),
        ["Pb", "I", "C", "N", "H"],
        [[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.25], [0.5, 0.25, 0.5]],
    )
    harness = harness_factory([StructureProducer, NoopTask], mp={"mp-81": au, "mp-99": mapi})
    harness.api.create_investigation(InvestigationSpec(slug="au-smoke", goal="Au test"))
    harness.api.create_investigation(InvestigationSpec(slug="mapi-bulk", goal="MAPI test"))

    p1 = harness.api.propose_run(
        PlanSpec(
            investigation="au-smoke",
            correlation_id="au-run",
            steps=[
                StepSpec(
                    task_id="stub.structure.v1",
                    version=1,
                    inputs={"structure": {"mp_id": "mp-81"}},
                    note="fcc gold smoke test",
                )
            ],
        )
    )
    p2 = harness.api.propose_run(
        PlanSpec(
            investigation="mapi-bulk",
            correlation_id="perovskite-1",
            steps=[
                StepSpec(
                    task_id="stub.structure.v1",
                    version=1,
                    inputs={"structure": {"mp_id": "mp-99"}},
                    note="bulk halide perovskite",
                )
            ],
        )
    )

    all_chains = harness.api.list_chains()
    assert [c.plan_id for c in all_chains] == [p2.plan_id, p1.plan_id]
    assert all_chains[0].investigation == "mapi-bulk"
    assert all_chains[0].formulas == ["CHINPb"]
    assert all_chains[1].investigation == "au-smoke"
    assert all_chains[1].formulas == ["Au"]

    assert [c.plan_id for c in harness.api.list_chains(investigation="au-smoke")] == [p1.plan_id]
    assert [c.plan_id for c in harness.api.list_chains(element="pb")] == [p2.plan_id]
    assert [c.plan_id for c in harness.api.list_chains(element="Au")] == [p1.plan_id]
    assert harness.api.list_chains(element="Cl") == []
    assert [c.plan_id for c in harness.api.list_chains(query="gold")] == [p1.plan_id]
    assert [c.plan_id for c in harness.api.list_chains(query="MAPI")] == [p2.plan_id]
    assert [c.plan_id for c in harness.api.list_chains(limit=1)] == [p2.plan_id]

    for bad_limit in (0, 501):
        with pytest.raises(TaskError) as excinfo:
            harness.api.list_chains(limit=bad_limit)
        assert excinfo.value.status == 422
        assert _codes(excinfo.value) == {"invalid_limit"}
