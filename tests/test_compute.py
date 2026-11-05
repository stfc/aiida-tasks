"""Compute presets are applied idempotently, and SSH configuration stores no key material."""

from __future__ import annotations

import copy

import pytest
from aiida import orm
from aiida.common.exceptions import NotExistent

from aiida_tasks.compute import PRESET_PATH, apply_presets, configure_ssh

SMALL_PRESETS = {
    "computers": {
        "localhost": {
            "enabled": True,
            "hostname": "localhost",
            "transport": "core.local",
            "scheduler": "core.direct",
            "workdir": None,
        },
        "scarf": {
            "enabled": True,
            "hostname": "scarf.rl.ac.uk",
            "transport": "core.ssh_async",
            "scheduler": "core.slurm",
            "workdir": "/work4/scd/{username}/aiida-tasks",
        },
    },
    "codes": {
        "janus@localhost": {
            "kind": "containerized",
            "computer": "localhost",
            "image_name": "janus-mace:test",
            "engine_command": "/usr/local/bin/janus-docker {image_name}",
            "filepath_executable": "janus",
            "default_calc_job_plugin": "mlip.md",
            "prepend_text": "module load test",
        },
        "feff@localhost": {
            "kind": "installed",
            "computer": "localhost",
            "filepath_executable": "feff",
        },
    },
}


def test_apply_presets_is_idempotent(aiida_profile_clean, tmp_path):
    work = tmp_path / "work"
    first = apply_presets(SMALL_PRESETS, work_dir_base=work)
    assert first["computers_created"] == ["localhost", "scarf"]
    assert first["codes_created"] == ["janus@localhost", "feff@localhost"]
    assert work.is_dir()

    second = apply_presets(SMALL_PRESETS, work_dir_base=work)
    assert second["computers_created"] == []
    assert second["codes_created"] == []
    assert second["codes_updated"] == []
    assert second["computers_existing"] == ["localhost", "scarf"]
    assert second["codes_existing"] == ["janus@localhost", "feff@localhost"]
    assert len(orm.QueryBuilder().append(orm.Code).all()) == 2


def test_localhost_is_configured_and_scarf_is_not(aiida_profile_clean, tmp_path):
    apply_presets(SMALL_PRESETS, work_dir_base=tmp_path / "work")
    localhost = orm.load_computer("localhost")
    scarf = orm.load_computer("scarf")
    assert localhost.is_configured
    assert localhost.get_workdir() == str(tmp_path / "work")
    assert scarf.transport_type == "core.ssh_async"
    assert scarf.scheduler_type == "core.slurm"
    assert scarf.get_workdir() == "/work4/scd/{username}/aiida-tasks"
    assert not scarf.is_configured


def test_container_code_has_image_and_engine_command(aiida_profile_clean, tmp_path):
    apply_presets(SMALL_PRESETS, work_dir_base=tmp_path / "work")
    code = orm.load_code("janus@localhost")
    assert isinstance(code, orm.ContainerizedCode)
    assert code.image_name == "janus-mace:test"
    assert code.engine_command == "/usr/local/bin/janus-docker {image_name}"
    assert code.default_calc_job_plugin == "mlip.md"
    assert code.prepend_text == "module load test"


def test_installed_code_uses_relative_executable(aiida_profile_clean, tmp_path):
    apply_presets(SMALL_PRESETS, work_dir_base=tmp_path / "work")
    code = orm.load_code("feff@localhost")
    assert isinstance(code, orm.InstalledCode)
    assert not isinstance(code, orm.ContainerizedCode)
    assert str(code.filepath_executable) == "feff"


def test_packaged_presets_apply_and_repeat(aiida_profile_clean, tmp_path):
    first = apply_presets(PRESET_PATH, work_dir_base=tmp_path / "work")
    assert "janus@localhost" in first["codes_created"]
    second = apply_presets(PRESET_PATH, work_dir_base=tmp_path / "work")
    assert second["codes_created"] == []
    assert second["computers_created"] == []
    code = orm.load_code("janus@localhost")
    assert code.image_name == "aiida-tasks-janus:latest"
    assert code.engine_command == "/usr/local/bin/janus-docker {image_name}"
    assert orm.load_computer("localhost").get_workdir() == str(tmp_path / "work")


def test_packaged_presets_create_only_enabled_computers(aiida_profile_clean, tmp_path):
    first = apply_presets(PRESET_PATH, work_dir_base=tmp_path / "work")
    assert first["computers_created"] == ["localhost"]
    assert first["computers_skipped"] == ["scarf"]
    assert first["codes_skipped"] == []
    with pytest.raises(NotExistent):
        orm.load_computer("scarf")


def test_disabled_computer_is_skipped_and_its_codes_too(aiida_profile_clean, tmp_path):
    presets = {
        "computers": {
            "localhost": {
                "enabled": True,
                "hostname": "localhost",
                "transport": "core.local",
                "scheduler": "core.direct",
            },
            "scarf": {
                "enabled": False,
                "hostname": "scarf.rl.ac.uk",
                "transport": "core.ssh_async",
                "scheduler": "core.slurm",
            },
        },
        "codes": {
            "feff@localhost": {"computer": "localhost", "filepath_executable": "feff"},
            "feff@scarf": {"computer": "scarf", "filepath_executable": "feff"},
        },
    }
    report = apply_presets(presets, work_dir_base=tmp_path / "work")
    assert report["computers_skipped"] == ["scarf"]
    assert report["codes_created"] == ["feff@localhost"]
    assert report["codes_skipped"] == ["feff@scarf"]
    with pytest.raises(NotExistent):
        orm.load_code("feff@scarf")


def test_changed_engine_command_supersedes_the_stored_code(aiida_profile_clean, tmp_path):
    apply_presets(SMALL_PRESETS, work_dir_base=tmp_path / "work")
    old_pk = orm.load_code("janus@localhost").pk
    changed = copy.deepcopy(SMALL_PRESETS)
    changed["codes"]["janus@localhost"]["engine_command"] = "docker run --rm {image_name}"

    report = apply_presets(changed, work_dir_base=tmp_path / "work")
    assert report["codes_updated"] == ["janus@localhost"]
    assert report["codes_existing"] == ["feff@localhost"]
    code = orm.load_code("janus@localhost")
    assert code.pk != old_pk
    assert code.engine_command == "docker run --rm {image_name}"

    old = orm.load_code(old_pk)
    assert old.label == f"janus-superseded-{old_pk}"
    assert old.is_hidden
    assert old.engine_command == "/usr/local/bin/janus-docker {image_name}"

    again = apply_presets(changed, work_dir_base=tmp_path / "work")
    assert again["codes_updated"] == []
    assert again["codes_existing"] == ["janus@localhost", "feff@localhost"]


def test_changed_image_name_supersedes_the_stored_code(aiida_profile_clean, tmp_path):
    apply_presets(SMALL_PRESETS, work_dir_base=tmp_path / "work")
    changed = copy.deepcopy(SMALL_PRESETS)
    changed["codes"]["janus@localhost"]["image_name"] = "janus-mace:other"
    report = apply_presets(changed, work_dir_base=tmp_path / "work")
    assert report["codes_updated"] == ["janus@localhost"]
    assert orm.load_code("janus@localhost").image_name == "janus-mace:other"


def test_changed_filepath_executable_supersedes_the_stored_code(aiida_profile_clean, tmp_path):
    apply_presets(SMALL_PRESETS, work_dir_base=tmp_path / "work")
    changed = copy.deepcopy(SMALL_PRESETS)
    changed["codes"]["feff@localhost"]["filepath_executable"] = "feff8l"
    report = apply_presets(changed, work_dir_base=tmp_path / "work")
    assert report["codes_updated"] == ["feff@localhost"]
    assert str(orm.load_code("feff@localhost").filepath_executable) == "feff8l"


def test_changed_default_plugin_supersedes_the_stored_code(aiida_profile_clean, tmp_path):
    apply_presets(SMALL_PRESETS, work_dir_base=tmp_path / "work")
    changed = copy.deepcopy(SMALL_PRESETS)
    changed["codes"]["feff@localhost"]["default_calc_job_plugin"] = "feff.feff"
    report = apply_presets(changed, work_dir_base=tmp_path / "work")
    assert report["codes_updated"] == ["feff@localhost"]
    assert orm.load_code("feff@localhost").default_calc_job_plugin == "feff.feff"


def test_kind_change_supersedes_the_stored_code(aiida_profile_clean, tmp_path):
    apply_presets(SMALL_PRESETS, work_dir_base=tmp_path / "work")
    changed = copy.deepcopy(SMALL_PRESETS)
    changed["codes"]["janus@localhost"] = {
        "kind": "installed",
        "computer": "localhost",
        "filepath_executable": "janus",
    }
    report = apply_presets(changed, work_dir_base=tmp_path / "work")
    assert report["codes_updated"] == ["janus@localhost"]
    assert not isinstance(orm.load_code("janus@localhost"), orm.ContainerizedCode)


def test_unknown_code_kind_is_rejected_before_anything_changes(aiida_profile_clean, tmp_path):
    apply_presets(SMALL_PRESETS, work_dir_base=tmp_path / "work")
    changed = copy.deepcopy(SMALL_PRESETS)
    changed["codes"]["janus@localhost"]["kind"] = "docker"
    with pytest.raises(ValueError, match="unknown kind"):
        apply_presets(changed, work_dir_base=tmp_path / "work")
    assert orm.load_code("janus@localhost").engine_command.endswith("{image_name}")


def test_configure_ssh_stores_alias_and_username(aiida_profile_clean, tmp_path):
    apply_presets(SMALL_PRESETS, work_dir_base=tmp_path / "work")
    configure_ssh("scarf", "alice", "scarf-alias")
    scarf = orm.load_computer("scarf")
    assert scarf.is_configured
    assert scarf.get_configuration()["host"] == "scarf-alias"
    assert scarf.get_property("remote_username") == "alice"


@pytest.mark.parametrize(
    "option",
    ["key_filename", "password", "private_key", "passphrase"],
)
def test_configure_ssh_rejects_key_material(aiida_profile_clean, tmp_path, option):
    apply_presets(SMALL_PRESETS, work_dir_base=tmp_path / "work")
    with pytest.raises(ValueError, match="not allowed"):
        configure_ssh("scarf", "alice", "scarf-alias", **{option: "/secret"})
    assert not orm.load_computer("scarf").is_configured


def test_configure_ssh_rejects_unsafe_alias(aiida_profile_clean, tmp_path):
    apply_presets(SMALL_PRESETS, work_dir_base=tmp_path / "work")
    with pytest.raises(ValueError, match="letters"):
        configure_ssh("scarf", "alice", "host; rm -rf /")


def test_configure_ssh_on_missing_computer_raises(aiida_profile_clean):
    with pytest.raises(NotExistent):
        configure_ssh("nope", "alice", "alias")


def test_apply_presets_rejects_bad_code_key(aiida_profile_clean, tmp_path):
    bad = {
        "codes": {
            "janus": {"kind": "installed", "computer": "localhost", "filepath_executable": "x"}
        }
    }
    with pytest.raises(ValueError, match="label@computer"):
        apply_presets(bad, work_dir_base=tmp_path)
