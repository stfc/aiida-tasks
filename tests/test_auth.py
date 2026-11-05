import os

import pytest

from aiida_tasks.auth import authenticate, generate_token, load_tokens, permits
from aiida_tasks.config import Settings


def _settings(tmp_path, agent: str = "agent-secret", approver: str = "approver-secret"):
    agent_file = tmp_path / "agent.token"
    approver_file = tmp_path / "approver.token"
    agent_file.write_text(agent + "\n")
    approver_file.write_text(approver + "\n")
    for f in (agent_file, approver_file):
        os.chmod(f, 0o600)
    return Settings(
        profile="p",
        plan_db=tmp_path / "plans.sqlite",
        policy_path=tmp_path / "policy.yaml",
        agent_token_file=agent_file,
        approver_token_file=approver_file,
    )


def test_tokens_load_and_are_stripped(tmp_path):
    tokens = load_tokens(_settings(tmp_path))
    assert tokens.agent == "agent-secret"
    assert tokens.approver == "approver-secret"


def test_tokens_are_not_shown_in_repr(tmp_path):
    tokens = load_tokens(_settings(tmp_path))
    assert "approver-secret" not in repr(tokens)


def test_each_token_maps_to_its_principal(tmp_path):
    tokens = load_tokens(_settings(tmp_path))
    assert authenticate("Bearer agent-secret", tokens) == "agent"
    assert authenticate("Bearer approver-secret", tokens) == "approver"
    assert authenticate("bearer approver-secret", tokens) == "approver"


def test_wrong_or_malformed_token_is_rejected(tmp_path):
    tokens = load_tokens(_settings(tmp_path))
    assert authenticate("Bearer wrong", tokens) is None
    assert authenticate("Bearer agent-secre", tokens) is None
    assert authenticate("Bearer agent-secrett", tokens) is None
    assert authenticate("agent-secret", tokens) is None
    assert authenticate("Basic agent-secret", tokens) is None
    assert authenticate("Bearer ", tokens) is None
    assert authenticate("", tokens) is None
    assert authenticate(None, tokens) is None


def test_approver_satisfies_agent_operations_but_agent_does_not_approve():
    assert permits("approver", "agent")
    assert permits("approver", "approver")
    assert permits("agent", "agent")
    assert not permits("agent", "approver")
    assert not permits(None, "agent")


def test_token_files_must_be_0600(tmp_path):
    settings = _settings(tmp_path)
    os.chmod(settings.agent_token_file, 0o644)
    with pytest.raises(PermissionError, match="0600"):
        load_tokens(settings)


def test_group_readable_approver_file_is_refused(tmp_path):
    settings = _settings(tmp_path)
    os.chmod(settings.approver_token_file, 0o640)
    with pytest.raises(PermissionError, match="chmod 600"):
        load_tokens(settings)


def test_identical_tokens_are_refused(tmp_path):
    with pytest.raises(ValueError, match="must differ"):
        load_tokens(_settings(tmp_path, agent="same", approver="same"))


def test_empty_token_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        load_tokens(_settings(tmp_path, agent="   "))


def test_generated_tokens_are_long_and_unique():
    a, b = generate_token(), generate_token()
    assert a != b
    assert len(a) >= 40
