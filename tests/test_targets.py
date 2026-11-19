import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiida import orm

from aiida_tasks.config import Settings, TargetConfig, load_settings
from aiida_tasks.models import TaskError
from aiida_tasks.targets import (
    load_codes,
    metadata_options,
    resolve_target,
    resource_options,
    role_issues,
)

PRESET = Path(__file__).parent.parent / "src" / "aiida_tasks" / "presets" / "config.example.yaml"


def _task(*code_roles: str, optional: tuple[str, ...] = ()):
    return SimpleNamespace(id="demo.task.v1", code_roles=code_roles, optional_code_roles=optional)


def _target(**kwargs) -> TargetConfig:
    return TargetConfig(name="hpc", computer="hpc", **kwargs)


def test_resolve_target_returns_the_named_target():
    settings = load_settings(PRESET)
    assert resolve_target(settings, "scarf") is settings.targets["scarf"]


def test_resolve_unknown_target_is_a_422_naming_the_known_targets():
    settings = load_settings(PRESET)
    with pytest.raises(TaskError) as excinfo:
        resolve_target(settings, "moon")
    assert excinfo.value.status == 422
    [issue] = excinfo.value.issues
    assert issue.code == "unknown_target"
    assert "moon" in issue.message
    assert "local" in issue.hint and "scarf" in issue.hint


def test_resolve_target_with_no_targets_configured():
    settings = Settings(
        profile="p",
        workspace="w",
        plan_db="a",
        policy_path="b",
        agent_token_file="c",
        approver_token_sha256="a" * 64,
    )
    with pytest.raises(TaskError, match="unknown target"):
        resolve_target(settings, "local")


def test_role_issues_empty_when_every_role_is_mapped():
    target = _target(codes={"pw": "pw@hpc", "python": "python@hpc"})
    assert role_issues(_task("pw", "python"), target) == []


def test_role_issues_names_target_and_role_for_each_missing_role():
    target = _target(codes={"pw": "pw@hpc"})
    issues = role_issues(_task("pw", "janus", "feff"), target)
    assert [issue.code for issue in issues] == ["missing_role_code", "missing_role_code"]
    assert "'hpc'" in issues[0].message and "'janus'" in issues[0].message
    assert "'feff'" in issues[1].message
    assert issues[0].hint and "targets.hpc.codes" in issues[0].hint


def test_role_issues_for_a_task_without_roles_is_empty():
    assert role_issues(_task(), _target()) == []


def test_load_codes_returns_the_code_for_each_role(aiida_profile_clean, aiida_localhost):
    orm.InstalledCode(
        label="pw-load", computer=aiida_localhost, filepath_executable="/bin/true"
    ).store()
    target = _target(codes={"pw": f"pw-load@{aiida_localhost.label}"})
    codes = load_codes(_task("pw"), target)
    assert set(codes) == {"pw"}
    assert codes["pw"].label == "pw-load"


def test_load_codes_with_missing_role_fails_before_loading(aiida_profile_clean):
    with pytest.raises(TaskError) as excinfo:
        load_codes(_task("pw"), _target())
    assert [issue.code for issue in excinfo.value.issues] == ["missing_role_code"]


def test_load_codes_names_unloadable_code(aiida_profile_clean):
    target = _target(codes={"pw": "no-such-code@hpc"})
    with pytest.raises(TaskError) as excinfo:
        load_codes(_task("pw"), target)
    [issue] = excinfo.value.issues
    assert issue.code == "code_not_found"
    assert "no-such-code@hpc" in issue.message
    assert "'pw'" in issue.message and "'hpc'" in issue.message


def test_resource_options_prefers_the_role_entry():
    target = _target(
        resources={"default": {"num_machines": 1}, "pw": {"num_machines": 2}},
    )
    assert resource_options(target, "pw") == {"num_machines": 2}


def test_resource_options_falls_back_to_default():
    target = _target(resources={"default": {"num_machines": 1, "queue_name": "short"}})
    assert resource_options(target, "python") == {"num_machines": 1, "queue_name": "short"}


def test_resource_options_is_empty_without_any_entry():
    assert resource_options(_target(), "pw") == {}


def test_resource_options_applies_overrides_on_top():
    target = _target(resources={"default": {"num_machines": 1, "max_wallclock_seconds": 3600}})
    options = resource_options(target, "pw", max_wallclock_seconds=600, extra=1)
    assert options == {"num_machines": 1, "max_wallclock_seconds": 600, "extra": 1}


def test_resource_options_does_not_mutate_the_target():
    target = _target(resources={"pw": {"num_machines": 2, "custom": {"a": 1}}})
    options = resource_options(target, "pw", num_machines=4)
    options["custom"]["a"] = 99
    options["new"] = True
    assert target.resources["pw"] == {"num_machines": 2, "custom": {"a": 1}}


def test_metadata_options_splits_resource_keys_from_top_level_options():
    target = _target(
        resources={
            "default": {
                "num_machines": 2,
                "num_mpiprocs_per_machine": 32,
                "num_cores_per_machine": 32,
                "tot_num_mpiprocs": 64,
                "queue_name": "short",
                "max_wallclock_seconds": 3600,
                "withmpi": True,
                "account": "proj",
                "custom_scheduler_commands": "#SBATCH --exclusive",
            }
        }
    )
    assert metadata_options(target, "pw") == {
        "resources": {
            "num_machines": 2,
            "num_mpiprocs_per_machine": 32,
            "num_cores_per_machine": 32,
            "tot_num_mpiprocs": 64,
        },
        "queue_name": "short",
        "max_wallclock_seconds": 3600,
        "withmpi": True,
        "account": "proj",
        "custom_scheduler_commands": "#SBATCH --exclusive",
    }


def test_metadata_options_uses_role_entry_then_default():
    target = _target(
        resources={
            "default": {"num_machines": 1, "queue_name": "short"},
            "pw": {"num_machines": 4, "queue_name": "long"},
        }
    )
    assert metadata_options(target, "pw") == {
        "resources": {"num_machines": 4},
        "queue_name": "long",
    }
    assert metadata_options(target, "python") == {
        "resources": {"num_machines": 1},
        "queue_name": "short",
    }


def test_metadata_options_without_any_entry_has_empty_resources():
    assert metadata_options(_target(), "pw") == {"resources": {}}


def test_metadata_options_overrides_resource_and_top_level_keys():
    target = _target(resources={"default": {"num_machines": 1, "max_wallclock_seconds": 3600}})
    options = metadata_options(
        target,
        "pw",
        max_wallclock_seconds=600,
        num_machines=2,
        num_mpiprocs_per_machine=16,
    )
    assert options == {
        "resources": {"num_machines": 2, "num_mpiprocs_per_machine": 16},
        "max_wallclock_seconds": 600,
    }


def test_metadata_options_ignores_none_overrides():
    target = _target(resources={"default": {"num_machines": 1, "max_wallclock_seconds": 3600}})
    options = metadata_options(target, "pw", max_wallclock_seconds=None, num_machines=None)
    assert options == {"resources": {"num_machines": 1}, "max_wallclock_seconds": 3600}


@pytest.mark.parametrize("key", ["queue_name", "prepend_text", "account", "withmpi", "custom"])
def test_metadata_options_rejects_non_overridable_keys(key):
    with pytest.raises(ValueError, match=f"not overridable: {key}"):
        metadata_options(_target(), "pw", **{key: "x"})


@pytest.mark.parametrize("value", [0, -3, 2.5, "4", True])
def test_metadata_options_rejects_non_positive_int_overrides(value):
    with pytest.raises(ValueError, match="positive integer"):
        metadata_options(_target(), "pw", num_machines=value)


def test_metadata_options_adds_omp_export_to_prepend_text():
    target = _target(
        resources={"default": {"prepend_text": "module load qe", "queue_name": "short"}}
    )
    options = metadata_options(target, "pw", omp_threads=4)
    assert options["prepend_text"] == "module load qe\nexport OMP_NUM_THREADS=4"
    assert options["queue_name"] == "short"


def test_metadata_options_omp_threads_alone_sets_prepend_text():
    options = metadata_options(_target(), "pw", omp_threads=8)
    assert options == {"resources": {}, "prepend_text": "export OMP_NUM_THREADS=8"}


@pytest.mark.parametrize("value", [0, -1, 1.5, False])
def test_metadata_options_rejects_bad_omp_threads(value):
    with pytest.raises(ValueError, match="omp_threads"):
        metadata_options(_target(), "pw", omp_threads=value)


def test_metadata_options_never_mutates_the_target():
    target = _target(
        resources={
            "default": {
                "num_machines": 1,
                "prepend_text": "module load qe",
                "custom_scheduler_commands": "#SBATCH -x",
            }
        }
    )
    before = copy.deepcopy(target.resources)
    options = metadata_options(target, "pw", omp_threads=2, num_machines=3)
    options["prepend_text"] += "\nmore"
    options["resources"]["num_machines"] = 9
    options["custom_scheduler_commands"] = "changed"
    assert target.resources == before


def test_role_issues_skips_unmapped_optional_roles():
    target = _target(codes={"pw": "pw@hpc"})
    assert role_issues(_task("pw", "python", optional=("python",)), target) == []


def test_role_issues_still_reports_missing_required_role_beside_optional():
    target = _target(codes={})
    issues = role_issues(_task("pw", "python", optional=("python",)), target)
    assert [issue.message for issue in issues] == [
        "target 'hpc' has no code for role 'pw', which demo.task.v1 needs"
    ]


def test_load_codes_leaves_out_unmapped_optional_role(aiida_profile_clean, aiida_localhost):
    orm.InstalledCode(
        label="pw-opt", computer=aiida_localhost, filepath_executable="/bin/true"
    ).store()
    target = _target(codes={"pw": f"pw-opt@{aiida_localhost.label}"})
    codes = load_codes(_task("pw", "python", optional=("python",)), target)
    assert set(codes) == {"pw"}


def test_load_codes_fails_on_mapped_optional_role_that_cannot_load(
    aiida_profile_clean, aiida_localhost
):
    orm.InstalledCode(
        label="pw-both", computer=aiida_localhost, filepath_executable="/bin/true"
    ).store()
    target = _target(
        codes={"pw": f"pw-both@{aiida_localhost.label}", "python": "no-such-python@hpc"}
    )
    with pytest.raises(TaskError) as excinfo:
        load_codes(_task("pw", "python", optional=("python",)), target)
    [issue] = excinfo.value.issues
    assert issue.code == "code_not_found"
    assert "no-such-python@hpc" in issue.message
