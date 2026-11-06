from pathlib import Path

import pytest
from pydantic import ValidationError

from aiida_tasks.config import (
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


def test_example_preset_loads():
    settings = load_settings(PRESET)
    assert settings.profile == "aiida-tasks"
    assert settings.codes == {
        "janus": "janus@localhost",
        "feff": "feff@localhost",
        "python": "python@localhost",
        "pw": "pw@localhost",
    }
    assert settings.daemon_check is True


def test_explicit_path_and_user_expansion(tmp_path):
    path = _write(
        tmp_path / "config.yaml",
        "profile: p\n"
        "plan_db: ~/plans.sqlite\n"
        "policy_path: ~/policy.yaml\n"
        "agent_token_file: ~/agent.token\n"
        "approver_token_file: ~/approver.token\n",
    )
    settings = load_settings(path)
    assert settings.plan_db == Path("~/plans.sqlite").expanduser()
    assert settings.codes == {}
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


def test_unknown_code_role_is_rejected(tmp_path):
    text = PRESET.read_text().replace("  python: python@localhost", "  vasp: vasp@localhost")
    with pytest.raises(ValidationError):
        load_settings(_write(tmp_path / "c.yaml", text))


def test_non_mapping_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="mapping"):
        load_settings(_write(tmp_path / "c.yaml", "- just\n- a list\n"))


def test_settings_forbid_extra_fields():
    with pytest.raises(ValidationError):
        Settings(
            profile="p",
            plan_db="a",
            policy_path="b",
            agent_token_file="c",
            approver_token_file="d",
            nope=1,
        )


def test_env_overrides_base_url_and_work_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(BASE_URL_ENV, "https://vm.example:8765")
    monkeypatch.setenv(WORK_DIR_ENV, str(tmp_path / "work"))
    settings = load_settings(PRESET)
    assert settings.base_url == "https://vm.example:8765"
    assert settings.work_dir == tmp_path / "work"


def test_work_dir_defaults_to_host_bind_path(monkeypatch):
    monkeypatch.delenv(WORK_DIR_ENV, raising=False)
    monkeypatch.delenv(BASE_URL_ENV, raising=False)
    settings = load_settings(PRESET)
    assert settings.work_dir == DEFAULT_WORK_DIR == Path("/var/lib/aiida-tasks/work")
    assert settings.base_url == "http://127.0.0.1:8765"
