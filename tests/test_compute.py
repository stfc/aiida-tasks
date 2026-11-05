"""Compute presets are applied idempotently, and SSH configuration stores no key material."""

from __future__ import annotations

import pytest
from aiida import orm
from aiida.common.exceptions import NotExistent

from aiida_tasks.compute import PRESET_PATH, apply_presets, configure_ssh

SMALL_PRESETS = {
    "computers": {
        "localhost": {
            "hostname": "localhost",
            "transport": "core.local",
            "scheduler": "core.direct",
            "workdir": None,
        },
        "scarf": {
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
            "engine_command": "docker run -i -v $PWD:/workdir:rw -w /workdir {image_name}",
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
    assert code.engine_command == "docker run -i -v $PWD:/workdir:rw -w /workdir {image_name}"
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
    assert "scarf" in first["computers_created"]
    second = apply_presets(PRESET_PATH, work_dir_base=tmp_path / "work")
    assert second["codes_created"] == []
    assert second["computers_created"] == []
    code = orm.load_code("janus@localhost")
    assert code.image_name == "aiida-tasks-janus:latest"
    assert code.engine_command == (
        "docker run --rm --user $(id -u):$(id -g) -v $PWD:/workdir:rw -w /workdir {image_name}"
    )
    assert orm.load_computer("localhost").get_workdir() == str(tmp_path / "work")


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
