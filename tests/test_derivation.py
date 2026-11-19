"""A step's structure derivation: a pure function of the parent's atoms, stored by the kernel with
its label and parameters as provenance. The existing tasks use the default (the supercell); these
tests use a stub that scales the cell volume with ASE, so no supercell is involved."""

from __future__ import annotations

import numpy as np
import pytest
from aiida import orm
from aiida.common.links import LinkType
from stubs import (
    INVESTIGATION,
    POLICY,
    ScaleInputs,
    StructureProducer,
    VolumeScaler,
    build_execution_harness,
    build_harness,
    close_harness,
    finish,
    make_policy,
    si_cubic,
)

from aiida_tasks.models import PlanSpec, StepSpec, TaskError
from aiida_tasks.task import PredictedStructure, Task

MP = {"mp-1": si_cubic()}
SCALED = {"structure": {"mp_id": "mp-1"}, "volume_factor": 8.0}


class QuietScaler(VolumeScaler):
    """No derivation at unit volume: the parent is used as it is."""

    id = "stub.quiet.v1"

    def derive_structure(self, atoms, inputs):
        if inputs.volume_factor == 1.0:
            return None
        return super().derive_structure(atoms, inputs)


class UnpredictedScaler(VolumeScaler):
    """Derives like VolumeScaler but declares no prediction, so a chained check waits."""

    id = "stub.unpredicted.v1"
    derive_prediction = Task.derive_prediction


class BrokenScaler(VolumeScaler):
    id = "stub.broken.v1"

    def derive_structure(self, atoms, inputs):
        raise RuntimeError("the cell is not scalable")


class PlainProducer(StructureProducer):
    """No supercell and no derivation: the default hooks."""

    id = "stub.plain.v1"
    input_model = ScaleInputs
    supercell_field = None


def _policy(*task_ids: str):
    entry = {"targets": ["local"], "default_target": "local"}
    return make_policy({**POLICY["tasks"], **{f"{task_id}@1": entry for task_id in task_ids}})


@pytest.fixture
def harness_factory(aiida_profile, tmp_path):
    made = []

    def factory(classes, *, execution=False, **kwargs):
        subdir = tmp_path / f"derivation{len(made)}"
        subdir.mkdir()
        build = build_execution_harness if execution else build_harness
        harness = build(subdir, classes, **kwargs)
        made.append(harness)
        return harness

    yield factory
    for harness in made:
        close_harness(harness)


def _scale_step(inputs=SCALED, task_id="stub.scale.v1") -> StepSpec:
    return StepSpec(task_id=task_id, version=1, inputs=inputs)


def test_derivation_is_pure_and_deterministic():
    atoms = si_cubic()
    inputs = ScaleInputs(structure={"mp_id": "mp-1"}, volume_factor=8.0)
    first = VolumeScaler().derive_structure(atoms, inputs)
    second = VolumeScaler().derive_structure(atoms, inputs)
    assert first.label == "scale_volume"
    assert first.parameters == {"volume_factor": 8.0}
    assert np.allclose(first.atoms.cell[:], 2 * si_cubic().cell[:])
    assert np.allclose(first.atoms.positions, second.atoms.positions)
    assert np.allclose(first.atoms.cell[:], second.atoms.cell[:])
    assert np.allclose(atoms.cell[:], si_cubic().cell[:])


def test_default_derivation_is_the_supercell_or_none():
    inputs = ScaleInputs(structure={"mp_id": "mp-1"}, volume_factor=8.0)
    assert PlainProducer().derive_structure(si_cubic(), inputs) is None


def test_prediction_hook_scales_the_predicted_cell_for_a_derivation_that_declares_it():
    predicted = PredictedStructure(natoms=8, cell=si_cubic().cell[:].tolist())
    inputs = ScaleInputs(structure={"mp_id": "mp-1"}, volume_factor=8.0)
    scaled = VolumeScaler().derive_prediction(predicted, inputs)
    assert scaled.natoms == 8
    assert np.allclose(scaled.cell, 2 * np.array(predicted.cell))


def test_a_derivation_without_a_prediction_hook_is_unknown_to_predict():
    predicted = PredictedStructure(natoms=8)
    inputs = ScaleInputs(structure={"mp_id": "mp-1"}, volume_factor=8.0)
    assert UnpredictedScaler().derive_prediction(predicted, inputs) is None


def test_default_prediction_is_the_parent_when_there_is_no_derivation():
    predicted = PredictedStructure(natoms=2)
    inputs = ScaleInputs(structure={"mp_id": "mp-1"}, volume_factor=1.0)
    assert PlainProducer().derive_prediction(predicted, inputs) == predicted


def test_propose_predicts_on_the_derived_structure(harness_factory):
    harness = harness_factory([VolumeScaler], policy=_policy("stub.scale.v1"), mp=MP)
    proposed = harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[_scale_step()]))

    step = proposed.steps[0].predicted
    assert step["quantities"]["natoms"] == 8
    assert np.allclose(step["structure"]["cell"], 2 * si_cubic().cell[:])
    assert proposed.structure["derivation"] == {
        "label": "scale_volume",
        "parameters": {"volume_factor": 8.0},
    }


def test_approve_stores_the_derived_structure_with_its_label_and_parameters(harness_factory):
    harness = harness_factory([VolumeScaler], policy=_policy("stub.scale.v1"), mp=MP)
    proposed = harness.api.propose_run(PlanSpec(investigation=INVESTIGATION, steps=[_scale_step()]))
    harness.api.approve(proposed.plan_id)
    node_uuid = harness.plans.get(proposed.plan_id).structures["0"]["node_uuid"]

    def provenance(uuid: str):
        derived = orm.load_node(uuid=uuid)
        creator = derived.creator
        parent = creator.inputs.structure
        return {
            "label": creator.process_label,
            "parameters": creator.inputs.parameters.get_dict(),
            "creator_is_calcfunction": type(creator) is orm.CalcFunctionNode,
            "parent_plan": parent.base.extras.get("plan_id"),
            "parent_cell": np.array(parent.cell),
            "derived_cell": np.array(derived.cell),
        }

    found = harness.run(provenance, node_uuid)
    assert found["label"] == "scale_volume"
    assert found["parameters"] == {"volume_factor": 8.0}
    assert found["creator_is_calcfunction"]
    assert found["parent_plan"] == proposed.plan_id
    assert np.allclose(found["derived_cell"], 2 * found["parent_cell"])


def test_a_derivation_of_none_stores_only_the_parent(harness_factory):
    harness = harness_factory(
        [QuietScaler], policy=_policy("stub.quiet.v1"), mp=MP
    )
    inputs = {"structure": {"mp_id": "mp-1"}, "volume_factor": 1.0}
    proposed = harness.api.propose_run(
        PlanSpec(investigation=INVESTIGATION, steps=[_scale_step(inputs, "stub.quiet.v1")])
    )
    assert proposed.structure["derivation"] is None
    harness.api.approve(proposed.plan_id)
    node_uuid = harness.plans.get(proposed.plan_id).structures["0"]["node_uuid"]

    def has_creator(uuid: str) -> bool:
        links = orm.load_node(uuid=uuid).base.links.get_incoming(link_type=LinkType.CREATE)
        return bool(links.all())

    assert harness.run(has_creator, node_uuid) is False


def test_a_failing_derivation_is_a_structured_issue(harness_factory):
    harness = harness_factory([BrokenScaler], policy=_policy("stub.broken.v1"), mp=MP)
    with pytest.raises(TaskError) as exc:
        harness.api.propose_run(
            PlanSpec(investigation=INVESTIGATION, steps=[_scale_step(task_id="stub.broken.v1")])
        )
    codes = [issue.code for issue in exc.value.issues]
    assert codes == ["derive_failed"]
    assert "RuntimeError" in exc.value.issues[0].message


def test_a_chained_prediction_without_a_hook_waits_for_advance(harness_factory):
    harness = harness_factory(
        [StructureProducer, UnpredictedScaler],
        policy=_policy("stub.structure.v1", "stub.unpredicted.v1"),
        mp=MP,
    )
    proposed = harness.api.propose_run(
        PlanSpec(
            investigation=INVESTIGATION,
            steps=[
                StepSpec(
                    task_id="stub.structure.v1", version=1, inputs={"structure": {"mp_id": "mp-1"}}
                ),
                _scale_step(
                    {"structure": {"step": 0, "output": "structure"}, "volume_factor": 8.0},
                    "stub.unpredicted.v1",
                ),
            ]
        )
    )
    assert proposed.steps[1].predicted["quantities"] == {"calcjobs": 1.0}


def _produce(harness, uuid: str) -> str:
    def go():
        node = orm.StructureData(ase=si_cubic())
        finish(orm.load_node(uuid=uuid), outputs={"structure": node})
        return node.uuid

    return harness.run(go)


def test_a_chained_structure_is_derived_from_the_produced_output_at_advance(harness_factory):
    harness = harness_factory(
        [StructureProducer, VolumeScaler],
        execution=True,
        policy=_policy("stub.structure.v1", "stub.scale.v1"),
        mp=MP,
    )
    proposed = harness.api.propose_run(
        PlanSpec(
            investigation=INVESTIGATION,
            steps=[
                StepSpec(
                    task_id="stub.structure.v1", version=1, inputs={"structure": {"mp_id": "mp-1"}}
                ),
                _scale_step(
                    {"structure": {"step": 0, "output": "structure"}, "volume_factor": 8.0}
                ),
            ]
        )
    )
    harness.api.approve(proposed.plan_id)
    plan_id = proposed.plan_id
    produced = _produce(harness, harness.plans.get(plan_id).step_refs[0])
    harness.api.advance(plan_id)

    derived = harness.plans.get(plan_id).structures["1"]["node_uuid"]
    assert harness.submitter.calls[1].builder["structure"].uuid == derived
    assert derived != produced

    def provenance(uuid: str):
        node = orm.load_node(uuid=uuid)
        creator = node.creator
        return {
            "label": creator.process_label,
            "parameters": creator.inputs.parameters.get_dict(),
            "parent": creator.inputs.structure.uuid,
            "cell": np.array(node.cell),
        }

    members = harness.run(
        lambda: {n.uuid for n in orm.load_group(label=f"investigation/{INVESTIGATION}").nodes}
    )
    assert derived in members

    found = harness.run(provenance, derived)
    assert found["label"] == "scale_volume"
    assert found["parameters"] == {"volume_factor": 8.0}
    assert found["parent"] == produced
    assert np.allclose(found["cell"], 2 * si_cubic().cell[:])
