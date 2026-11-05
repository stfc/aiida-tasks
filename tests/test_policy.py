from enum import Enum
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from aiida_tasks.models import TaskError
from aiida_tasks.policy import Policy
from aiida_tasks.tasks.base import Prediction

PRESET = Path(__file__).parent.parent / "src" / "aiida_tasks" / "presets" / "policy.example.yaml"
MD = "md.mlip.v1"
EXAFS = "exafs.ensemble.v1"


class _Model(str, Enum):
    MP_0 = "mace-mp-0-medium"
    MATPES = "mace-matpes-0"
    UNKNOWN = "not-in-policy"


class MdInputs(BaseModel):
    model: str = "mace-mp-0-medium"


class EnumInputs(BaseModel):
    model: _Model = _Model.MP_0


class NoModelInputs(BaseModel):
    supercell: list[int] = [1, 1, 1]


@pytest.fixture
def policy():
    return Policy.load(PRESET)


def _codes(issues):
    return [i.code for i in issues]


def test_example_policy_loads_with_hosted_default(policy):
    assert policy.hosted is True
    assert policy.tasks[MD].max_natoms == 200
    assert policy.tasks[EXAFS].max_feff_jobs == 2000
    assert policy.models["mace-matpes-0"].hosted_use_allowed is False


def test_clean_step_has_no_issues(policy):
    issues = policy.check_step(MD, "local", MdInputs(), Prediction(natoms=50, steps=1000))
    assert issues == []


def test_no_prediction_skips_numeric_gates(policy):
    assert policy.check_step(MD, "local", MdInputs(), None) == []


@pytest.mark.parametrize(
    "task_id, prediction, code, field",
    [
        (MD, Prediction(natoms=201), "max_natoms_exceeded", "supercell"),
        (MD, Prediction(steps=100001), "max_steps_exceeded", "steps"),
        (EXAFS, Prediction(n_feff_jobs=2001), "max_feff_jobs_exceeded", "step_ids"),
    ],
)
def test_numeric_hard_gates_are_errors_with_hints(policy, task_id, prediction, code, field):
    issues = policy.check_step(task_id, "local", NoModelInputs(), prediction)
    assert _codes(issues) == [code]
    (issue,) = issues
    assert issue.severity == "error"
    assert issue.field == field
    assert issue.hint and issue.hint.strip()


def test_limit_is_inclusive(policy):
    issues = policy.check_step(MD, "local", NoModelInputs(), Prediction(natoms=200, steps=100000))
    assert issues == []


def test_disallowed_target_is_an_error_with_hint(policy):
    issues = policy.check_step(MD, "lumi", MdInputs(), Prediction(natoms=10))
    assert _codes(issues) == ["target_not_allowed"]
    assert issues[0].severity == "error"
    assert "local" in issues[0].hint


def test_blocked_model_licence_is_an_error_with_hint(policy):
    issues = policy.check_step(MD, "local", EnumInputs(model=_Model.MATPES), Prediction())
    assert _codes(issues) == ["model_licence_blocked"]
    assert issues[0].severity == "error"
    assert issues[0].field == "model"
    assert issues[0].hint and "hosted" in issues[0].hint


def test_hosted_false_allows_blocked_model(policy):
    permissive = policy.model_copy(update={"hosted": False})
    assert permissive.check_step(MD, "local", EnumInputs(model=_Model.MATPES), Prediction()) == []


def test_allowed_model_passes_with_enum_value(policy):
    assert policy.check_step(MD, "local", EnumInputs(), Prediction()) == []


def test_model_missing_from_policy_is_an_error(policy):
    issues = policy.check_step(MD, "local", EnumInputs(model=_Model.UNKNOWN), Prediction())
    assert _codes(issues) == ["model_not_in_policy"]
    assert issues[0].hint


def test_task_missing_from_policy_is_an_error(policy):
    issues = policy.check_step("nope.v1", "local", MdInputs(), Prediction())
    assert _codes(issues) == ["task_not_in_policy"]


def test_all_gates_report_together(policy):
    issues = policy.check_step(
        MD, "lumi", EnumInputs(model=_Model.MATPES), Prediction(natoms=999, steps=10**6)
    )
    assert sorted(_codes(issues)) == sorted(
        ["target_not_allowed", "max_natoms_exceeded", "max_steps_exceeded", "model_licence_blocked"]
    )


def test_default_target_and_describe(policy):
    assert policy.default_target(MD) == "local"
    described = policy.describe()
    assert described["hosted"] is True
    assert described["tasks"][EXAFS]["max_feff_jobs"] == 2000
    assert "mace-mp-0-medium" in described["models"]


def test_default_target_for_unknown_task_raises(policy):
    with pytest.raises(TaskError) as excinfo:
        policy.default_target("nope.v1")
    assert excinfo.value.issues[0].code == "task_not_in_policy"


def test_default_must_be_one_of_targets(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("tasks:\n  md.mlip.v1:\n    targets: [local]\n    default: scarf\n")
    with pytest.raises(ValidationError, match="default target"):
        Policy.load(path)


def test_unknown_policy_key_is_rejected(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("hostd: false\n")
    with pytest.raises(ValidationError):
        Policy.load(path)


def test_empty_policy_file_is_valid_and_blocks_unknown_tasks(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("")
    empty = Policy.load(path)
    assert empty.hosted is True
    assert _codes(empty.check_step(MD, "local", MdInputs(), None)) == ["task_not_in_policy"]
