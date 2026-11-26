from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ValidationError

from aiida_tasks.models import TaskError
from aiida_tasks.policy import Policy
from aiida_tasks.task import Prediction, Task

PRESET = Path(__file__).parent.parent / "src" / "aiida_tasks" / "presets" / "policy.example.yaml"
MD = "mlip.md.v1"
EXAFS = "exafs.ensemble.v1"
DFT = "dft.scf.v1"
SCRIPT = "script.shell.v1"


class _Model(str, Enum):
    MP_0 = "mace-mp-0-medium"
    OTHER = "other-model"


class Inputs(BaseModel):
    model: str = "mace-mp-0-medium"


class EnumInputs(BaseModel):
    model: _Model = _Model.MP_0


class _StubBase(Task):
    description = "stub"
    input_model = Inputs
    output_types = {}

    @classmethod
    def process_class(cls):
        raise NotImplementedError

    def validate_inputs(self, inputs, ctx):
        return []

    def predict(self, inputs, ctx):
        raise NotImplementedError

    def build_inputs(self, inputs, ctx):
        raise NotImplementedError

    def classify(self, node):
        raise NotImplementedError

    def summarise(self, node):
        raise NotImplementedError

    def flags(self, node):
        return {}


def make_task(
    task_id=MD,
    version=1,
    *,
    targets=("local", "scarf"),
    quantities=("natoms", "steps"),
    allowlisted_fields=None,
):
    attrs = {
        "id": task_id,
        "version": version,
        "targets": tuple(targets),
        "quantities": tuple(quantities),
        "allowlisted_fields": {"model": "model"}
        if allowlisted_fields is None
        else allowlisted_fields,
    }
    return type("StubTask", (_StubBase,), attrs)()


class _Registry:
    def __init__(self, tasks):
        self._tasks = tasks

    def list(self):
        return list(self._tasks)


@pytest.fixture
def policy():
    return Policy.load(PRESET)


def _codes(issues):
    return [i.code for i in issues]


def test_example_policy_loads(policy):
    assert policy.tasks[f"{MD}@1"].limits == {"natoms": 200, "steps": 100000, "calcjobs": 1}
    assert policy.tasks[f"{MD}@1"].allow == {"model": ["mace-mp-0-medium"]}
    assert policy.tasks[f"{EXAFS}@1"].limits == {"feff_jobs": 2000, "calcjobs": 2000}
    assert policy.tasks[f"{DFT}@1"].targets == ["local"]


def test_example_policy_matches_the_tasks(policy):
    registry = _Registry(
        [
            make_task(MD, 1, quantities=("natoms", "steps", "calcjobs")),
            make_task(
                "mlip.singlepoint.v1",
                1,
                targets=("local",),
                quantities=("natoms", "calcjobs"),
                allowlisted_fields={"model": "model"},
            ),
            make_task(
                "mlip.relax.v1",
                1,
                targets=("local",),
                quantities=("natoms", "calcjobs"),
                allowlisted_fields={"model": "model"},
            ),
            make_task(
                "mlip.phonon.v1",
                1,
                targets=("local",),
                quantities=("natoms", "calcjobs"),
                allowlisted_fields={"model": "model"},
            ),
            make_task(
                EXAFS,
                1,
                targets=("local", "scarf"),
                quantities=("feff_jobs", "calcjobs"),
                allowlisted_fields={},
            ),
            make_task(
                "exafs.chir.v1",
                1,
                targets=("local",),
                quantities=("calcjobs", "stored_bytes"),
                allowlisted_fields={},
            ),
            make_task(
                "exafs.compare.v1",
                1,
                targets=("local",),
                quantities=("calcjobs", "stored_bytes"),
                allowlisted_fields={},
            ),
            make_task(
                DFT,
                1,
                targets=("local",),
                quantities=("natoms", "calcjobs"),
                allowlisted_fields={},
            ),
            make_task(
                "dft.relax.v1",
                1,
                targets=("local",),
                quantities=("natoms", "calcjobs"),
                allowlisted_fields={},
            ),
            make_task(
                "dft.bands.v1",
                1,
                targets=("local",),
                quantities=("natoms", "calcjobs"),
                allowlisted_fields={},
            ),
            make_task(
                SCRIPT,
                1,
                targets=("local",),
                quantities=("calcjobs",),
                allowlisted_fields={},
            ),
        ]
    )
    assert policy.problems(registry) == []


@pytest.mark.parametrize("key", ["mlip.md.v1", "mlip.md.v1@latest", "mlip.md.v1@1.0"])
def test_policy_key_must_name_an_integer_version(tmp_path, key):
    path = tmp_path / "policy.yaml"
    path.write_text(f"tasks:\n  '{key}':\n    targets: [local]\n    default_target: local\n")
    with pytest.raises(ValidationError, match="must be <task_id>@<version>"):
        Policy.load(path)


def test_default_target_must_be_one_of_targets(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("tasks:\n  mlip.md.v1@1:\n    targets: [local]\n    default_target: scarf\n")
    with pytest.raises(ValidationError, match="default target"):
        Policy.load(path)


def test_negative_limit_is_rejected(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text(
        "tasks:\n  mlip.md.v1@1:\n    targets: [local]\n    default_target: local\n"
        "    limits: {natoms: -1}\n"
    )
    with pytest.raises(ValidationError, match="must not be negative"):
        Policy.load(path)


@pytest.mark.parametrize(
    "text",
    [
        "hosted: false\n",
        "models: {}\n",
        "concurrency: {local: 1}\n",
        "tasks:\n  mlip.md.v1@1:\n    targets: [local]\n    default: local\n",
        "tasks:\n  mlip.md.v1@1:\n    targets: [local]\n    default_target: local\n"
        "    max_natoms: 5\n",
    ],
)
def test_removed_keys_are_rejected(tmp_path, text):
    path = tmp_path / "policy.yaml"
    path.write_text(text)
    with pytest.raises(ValidationError):
        Policy.load(path)


def test_empty_policy_file_is_valid_and_blocks_every_task(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("")
    empty = Policy.load(path)
    assert empty.tasks == {}
    issues = empty.check_step(make_task(), "local", Inputs(), None)
    assert _codes(issues) == ["task_not_in_policy"]


def test_entry_is_keyed_by_version(policy):
    assert policy.entry(MD, 1).default_target == "local"
    with pytest.raises(TaskError) as excinfo:
        policy.entry(MD, 2)
    (issue,) = excinfo.value.issues
    assert issue.code == "task_not_in_policy"
    assert "mlip.md.v1@2" in issue.message
    assert issue.hint


def test_new_version_does_not_inherit_the_old_entry(policy):
    v2 = make_task(MD, 2)
    issues = policy.check_step(v2, "local", Inputs(), Prediction(quantities={"natoms": 10}))
    assert _codes(issues) == ["task_not_in_policy"]
    with pytest.raises(TaskError) as excinfo:
        policy.default_target(v2)
    assert excinfo.value.issues[0].code == "task_not_in_policy"


def test_clean_step_has_no_issues(policy):
    task = make_task(MD, 1)
    issues = policy.check_step(task, "local", Inputs(), Prediction(quantities={"natoms": 50}))
    assert issues == []


def test_no_prediction_skips_limits(policy):
    assert policy.check_step(make_task(MD, 1), "local", Inputs(), None) == []


def test_disallowed_target_is_an_error_with_hint(policy):
    issues = policy.check_step(make_task(MD, 1), "lumi", Inputs(), None)
    assert _codes(issues) == ["target_not_allowed"]
    assert issues[0].severity == "error"
    assert "local" in issues[0].hint


@pytest.mark.parametrize(
    "task_id, version, quantities, name",
    [
        (MD, 1, {"natoms": 201}, "natoms"),
        (MD, 1, {"steps": 100001}, "steps"),
        (EXAFS, 1, {"feff_jobs": 2001}, "feff_jobs"),
    ],
)
def test_limit_exceeded_is_an_error_with_hint(policy, task_id, version, quantities, name):
    task = make_task(task_id, version, allowlisted_fields={})
    issues = policy.check_step(task, "local", Inputs(), Prediction(quantities=quantities))
    assert _codes(issues) == ["limit_exceeded"]
    (issue,) = issues
    assert issue.severity == "error"
    assert issue.field == name
    assert issue.hint and name in issue.hint


def test_limit_is_inclusive(policy):
    task = make_task(MD, 1)
    prediction = Prediction(quantities={"natoms": 200, "steps": 100000})
    assert policy.check_step(task, "local", Inputs(), prediction) == []


def test_quantity_without_a_limit_or_not_reported_is_not_checked(policy):
    task = make_task(MD, 1)
    prediction = Prediction(quantities={"stored_bytes": 10**12})
    assert policy.check_step(task, "local", Inputs(), prediction) == []


def test_limits_come_only_from_policy(policy):
    task = make_task(MD, 1)
    prediction = Prediction(quantities={"natoms": 201, "steps": 1})
    issues = policy.check_step(task, "local", Inputs(), prediction)
    assert _codes(issues) == ["limit_exceeded"]


def test_allowed_value_passes(policy):
    task = make_task(MD, 1)
    assert policy.check_step(task, "local", Inputs(), Prediction()) == []


def test_allowed_enum_value_passes(policy):
    task = make_task(MD, 1)
    assert policy.check_step(task, "local", EnumInputs(), Prediction()) == []


def test_value_outside_allowlist_is_an_error_with_hint(policy):
    task = make_task(MD, 1)
    issues = policy.check_step(task, "local", EnumInputs(model=_Model.OTHER), Prediction())
    assert _codes(issues) == ["value_not_allowed"]
    (issue,) = issues
    assert issue.severity == "error"
    assert issue.field == "model"
    assert "mace-mp-0-medium" in issue.hint


def test_missing_allowlist_is_an_error(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("tasks:\n  mlip.md.v1@1:\n    targets: [local]\n    default_target: local\n")
    policy = Policy.load(path)
    issues = policy.check_step(make_task(MD, 1), "local", Inputs(), Prediction())
    assert _codes(issues) == ["allowlist_missing"]
    assert issues[0].field == "model"


def test_allowlist_is_not_checked_for_fields_the_task_does_not_declare(policy):
    task = make_task(MD, 1, allowlisted_fields={})
    assert policy.check_step(task, "local", EnumInputs(model=_Model.OTHER), Prediction()) == []


def test_all_gates_report_together(policy):
    issues = policy.check_step(
        make_task(MD, 1),
        "lumi",
        EnumInputs(model=_Model.OTHER),
        Prediction(quantities={"natoms": 999, "steps": 10**6}),
    )
    assert sorted(_codes(issues)) == sorted(
        ["target_not_allowed", "limit_exceeded", "limit_exceeded", "value_not_allowed"]
    )


def test_default_target_and_describe(policy):
    assert policy.default_target(make_task(MD, 1)) == "local"
    assert policy.default_target(make_task(DFT, 1)) == "local"
    described = policy.describe()
    assert set(described) == {"tasks"}
    assert described["tasks"][f"{EXAFS}@1"]["limits"] == {"feff_jobs": 2000, "calcjobs": 2000}
    assert described["tasks"][f"{MD}@1"]["allow"] == {"model": ["mace-mp-0-medium"]}


def test_default_target_for_unknown_task_raises(policy):
    with pytest.raises(TaskError) as excinfo:
        policy.default_target(make_task("nope.v1", 1))
    assert excinfo.value.issues[0].code == "task_not_in_policy"


def test_problems_empty_when_consistent(policy):
    registry = _Registry(
        [
            make_task(MD, 1, quantities=("natoms", "steps", "calcjobs")),
            make_task(
                "mlip.singlepoint.v1",
                1,
                targets=("local",),
                quantities=("natoms", "calcjobs"),
                allowlisted_fields={"model": "model"},
            ),
            make_task(
                "mlip.relax.v1",
                1,
                targets=("local",),
                quantities=("natoms", "calcjobs"),
                allowlisted_fields={"model": "model"},
            ),
            make_task(
                "mlip.phonon.v1",
                1,
                targets=("local",),
                quantities=("natoms", "calcjobs"),
                allowlisted_fields={"model": "model"},
            ),
            make_task(EXAFS, 1, quantities=("feff_jobs", "calcjobs"), allowlisted_fields={}),
            make_task(
                "exafs.chir.v1",
                1,
                targets=("local",),
                quantities=("calcjobs", "stored_bytes"),
                allowlisted_fields={},
            ),
            make_task(
                "exafs.compare.v1",
                1,
                targets=("local",),
                quantities=("calcjobs", "stored_bytes"),
                allowlisted_fields={},
            ),
            make_task(
                DFT,
                1,
                targets=("local",),
                quantities=("natoms", "calcjobs"),
                allowlisted_fields={},
            ),
            make_task(
                "dft.relax.v1",
                1,
                targets=("local",),
                quantities=("natoms", "calcjobs"),
                allowlisted_fields={},
            ),
            make_task(
                "dft.bands.v1",
                1,
                targets=("local",),
                quantities=("natoms", "calcjobs"),
                allowlisted_fields={},
            ),
            make_task(SCRIPT, 1, quantities=("calcjobs",), allowlisted_fields={}),
        ]
    )
    assert policy.problems(registry) == []


def test_problems_reports_each_mismatch(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text(
        "tasks:\n"
        "  mlip.md.v1@1:\n"
        "    targets: [local, lumi]\n"
        "    default_target: local\n"
        "    limits: {natoms: 200, bogus: 1}\n"
        "    allow: {model: [x], unused: [y]}\n"
        "  mlip.md.v1@9:\n"
        "    targets: [local]\n"
        "    default_target: local\n"
    )
    policy = Policy.load(path)
    registry = _Registry([make_task(MD, 1, targets=("local",), quantities=("natoms",))])
    problems = policy.problems(registry)
    assert any("'bogus'" in p for p in problems)
    assert any("'unused'" in p for p in problems)
    assert any("'lumi'" in p for p in problems)
    assert any("mlip.md.v1@9" in p and "not loaded" in p for p in problems)
    assert len(problems) == 4


def test_problems_reports_missing_allowlist(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("tasks:\n  mlip.md.v1@1:\n    targets: [local]\n    default_target: local\n")
    policy = Policy.load(path)
    problems = policy.problems(_Registry([make_task(MD, 1, targets=("local",))]))
    assert any("'model'" in p and "missing" in p for p in problems)


def test_problems_accepts_registry_objects_with_list_only(policy):
    stand_in = SimpleNamespace(list=lambda: [])
    problems = policy.problems(stand_in)
    assert len(problems) == len(policy.tasks)
