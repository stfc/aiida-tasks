from pathlib import Path

import pytest
from pydantic import ValidationError

from aiida_tasks.config import (
    APPROVE_BASE_URL_ENV,
    BASE_URL_ENV,
    CONFIG_ENV,
    DEFAULT_WORK_DIR,
    WORK_DIR_ENV,
    Settings,
    load_settings,
)

PRESET = Path(__file__).parent.parent / "src" / "aiida_tasks" / "presets" / "config.example.yaml"


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def _minimal_yaml() -> str:
    return (
        "profile: p\n"
        "workspace: w\n"
        "plan_db: a.sqlite\n"
        "policy_path: policy.yaml\n"
        "agent_token_file: agent.token\n"
        f"approver_token_sha256: {'a' * 64}\n"
    )


def test_example_preset_loads():
    settings = load_settings(PRESET)
    assert settings.profile == "aiida-tasks"
    assert set(settings.targets) == {"local", "scarf"}
    assert settings.targets["local"].codes == {
        "janus": "janus@localhost",
        "feff": "feff@localhost",
        "python": "python@localhost",
        "pw": "pw@localhost",
        "script": "script@localhost",
    }
    assert settings.targets["scarf"].codes == {"pw": "pw@scarf"}
    assert settings.daemon_check is True


def test_targets_are_named_from_their_keys(tmp_path):
    path = _write(
        tmp_path / "c.yaml",
        _minimal_yaml()
        + "targets:\n  local:\n    computer: localhost\n  hpc:\n    computer: hpc\n",
    )
    settings = load_settings(path)
    assert settings.targets["local"].name == "local"
    assert settings.targets["hpc"].name == "hpc"
    assert settings.targets["hpc"].computer == "hpc"
    assert settings.targets["hpc"].codes == {}
    assert settings.targets["hpc"].max_concurrent is None


def test_target_defaults_to_no_targets(tmp_path):
    assert load_settings(_write(tmp_path / "c.yaml", _minimal_yaml())).targets == {}


@pytest.mark.parametrize("value", ["0", "-1"])
def test_max_concurrent_below_one_is_rejected(tmp_path, value):
    text = (
        _minimal_yaml()
        + f"targets:\n  local:\n    computer: localhost\n    max_concurrent: {value}\n"
    )
    with pytest.raises(ValidationError, match="max_concurrent"):
        load_settings(_write(tmp_path / "c.yaml", text))


def test_max_concurrent_null_means_unlimited(tmp_path):
    text = (
        _minimal_yaml() + "targets:\n  local:\n    computer: localhost\n    max_concurrent: null\n"
    )
    assert load_settings(_write(tmp_path / "c.yaml", text)).targets["local"].max_concurrent is None


def test_empty_computer_is_rejected(tmp_path):
    text = _minimal_yaml() + "targets:\n  local:\n    computer: ''\n"
    with pytest.raises(ValidationError):
        load_settings(_write(tmp_path / "c.yaml", text))


def test_target_without_computer_is_rejected(tmp_path):
    text = _minimal_yaml() + "targets:\n  local:\n    codes: {pw: pw@localhost}\n"
    with pytest.raises(ValidationError):
        load_settings(_write(tmp_path / "c.yaml", text))


def test_explicit_path_and_user_expansion(tmp_path):
    path = _write(
        tmp_path / "config.yaml",
        "profile: p\n"
        "workspace: w\n"
        "plan_db: ~/plans.sqlite\n"
        "policy_path: ~/policy.yaml\n"
        "agent_token_file: ~/agent.token\n"
        f"approver_token_sha256: {'a' * 64}\n",
    )
    settings = load_settings(path)
    assert settings.plan_db == Path("~/plans.sqlite").expanduser()
    assert settings.targets == {}
    assert settings.mp_api_key_env == "MP_API_KEY"


def test_env_var_selects_config(tmp_path, monkeypatch):
    path = tmp_path / "from-env.yaml"
    path.write_text(PRESET.read_text())
    monkeypatch.setenv(CONFIG_ENV, str(path))
    assert load_settings().profile == "aiida-tasks"


def test_default_path_is_used_when_no_arg_or_env(tmp_path, monkeypatch):
    monkeypatch.delenv(CONFIG_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="config file not found"):
        load_settings()
    target = tmp_path / ".config" / "aiida-tasks"
    target.mkdir(parents=True)
    (target / "config.yaml").write_text(PRESET.read_text())
    assert load_settings().profile == "aiida-tasks"


def test_unknown_key_is_rejected(tmp_path):
    path = _write(tmp_path / "c.yaml", PRESET.read_text() + "typo_key: 1\n")
    with pytest.raises(ValidationError):
        load_settings(path)


def test_unknown_target_key_is_rejected(tmp_path):
    text = _minimal_yaml() + "targets:\n  local:\n    computer: localhost\n    codex: {}\n"
    with pytest.raises(ValidationError):
        load_settings(_write(tmp_path / "c.yaml", text))


def test_non_mapping_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="mapping"):
        load_settings(_write(tmp_path / "c.yaml", "- just\n- a list\n"))


def test_settings_forbid_extra_fields():
    with pytest.raises(ValidationError):
        Settings(
            profile="p",
            workspace="w",
            plan_db="a",
            policy_path="b",
            agent_token_file="c",
            approver_token_sha256="a" * 64,
            nope=1,
        )


def test_env_overrides_base_url_and_work_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(BASE_URL_ENV, "https://vm.example:8765")
    monkeypatch.setenv(WORK_DIR_ENV, str(tmp_path / "work"))
    settings = load_settings(PRESET)
    assert settings.base_url == "https://vm.example:8765"
    assert settings.work_dir == tmp_path / "work"


def test_approve_base_url_is_separate_from_base_url(monkeypatch):
    monkeypatch.setenv(BASE_URL_ENV, "http://127.0.0.1:8765")
    monkeypatch.setenv(APPROVE_BASE_URL_ENV, "http://127.0.0.1:8766")
    settings = load_settings(PRESET)
    assert settings.base_url == "http://127.0.0.1:8765"
    assert settings.approve_base_url == "http://127.0.0.1:8766"


def test_approve_base_url_defaults_to_none(monkeypatch):
    monkeypatch.delenv(APPROVE_BASE_URL_ENV, raising=False)
    assert load_settings(PRESET).approve_base_url is None


def test_work_dir_defaults_to_host_bind_path(monkeypatch):
    monkeypatch.delenv(WORK_DIR_ENV, raising=False)
    monkeypatch.delenv(BASE_URL_ENV, raising=False)
    settings = load_settings(PRESET)
    assert settings.work_dir == DEFAULT_WORK_DIR == Path("/var/lib/aiida-tasks/work")
    assert settings.base_url == "http://127.0.0.1:8765"


def test_provenance_settings_defaults(tmp_path):
    settings = load_settings(_write(tmp_path / "c.yaml", _minimal_yaml()))
    assert settings.workspace == "w"
    assert settings.policy_mode == "locked"
    assert settings.session_idle_timeout == 86400
    assert settings.transcript_max_tool_output == 4096
    assert settings.environment_packages is None


def test_provenance_settings_are_read(tmp_path):
    text = (
        _minimal_yaml()
        + "policy_mode: locked\nsession_idle_timeout: 60\ntranscript_max_tool_output: 100\n"
        + "environment_packages: [aiida-core, numpy]\n"
    )
    settings = load_settings(_write(tmp_path / "c.yaml", text))
    assert settings.policy_mode == "locked"
    assert settings.session_idle_timeout == 60
    assert settings.transcript_max_tool_output == 100
    assert settings.environment_packages == ["aiida-core", "numpy"]


def test_open_policy_mode_is_rejected_until_it_is_built(tmp_path):
    path = _write(tmp_path / "c.yaml", _minimal_yaml() + "policy_mode: open\n")
    with pytest.raises(ValueError, match="later phase"):
        load_settings(path)


@pytest.mark.parametrize(
    "line",
    [
        "policy_mode: sandbox",
        "session_idle_timeout: 0",
        "transcript_max_tool_output: 0",
    ],
)
def test_invalid_provenance_settings_are_rejected(tmp_path, line):
    text = _minimal_yaml() + line + "\n"
    with pytest.raises(ValidationError):
        load_settings(_write(tmp_path / "c.yaml", text))


def test_an_empty_workspace_is_rejected(tmp_path):
    text = _minimal_yaml().replace("workspace: w", "workspace: ''")
    with pytest.raises(ValidationError, match="workspace"):
        load_settings(_write(tmp_path / "c.yaml", text))


def test_workspace_is_required(tmp_path):
    text = _minimal_yaml().replace("workspace: w\n", "")
    with pytest.raises(ValidationError, match="workspace"):
        load_settings(_write(tmp_path / "c.yaml", text))


@pytest.mark.parametrize("digest", ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64])
def test_approver_hash_must_be_64_lowercase_hex(tmp_path, digest):
    text = _minimal_yaml().replace("a" * 64, digest)
    with pytest.raises(ValidationError, match="approver_token_sha256"):
        load_settings(_write(tmp_path / "c.yaml", text))


def test_the_approver_token_file_setting_is_gone(tmp_path):
    with pytest.raises(ValidationError):
        load_settings(_write(tmp_path / "c.yaml", _minimal_yaml() + "approver_token_file: x\n"))


def test_clean_workdir_defaults_to_true_and_can_be_turned_off(tmp_path):
    text = (
        _minimal_yaml()
        + "targets:\n  a:\n    computer: x\n  b:\n    computer: y\n    clean_workdir: false\n"
    )
    settings = load_settings(_write(tmp_path / "c.yaml", text))
    assert settings.targets["a"].clean_workdir is True
    assert settings.targets["b"].clean_workdir is False
