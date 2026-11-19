import os

import pytest

from aiida_tasks.auth import authenticate, generate_token, hash_token, load_tokens, permits
from aiida_tasks.config import Settings


def _settings(tmp_path, agent: str = "agent-secret", approver: str = "approver-secret"):
    agent_file = tmp_path / "agent.token"
    agent_file.write_text(agent + "\n")
    os.chmod(agent_file, 0o600)
    return Settings(
        profile="p",
        workspace="w",
        plan_db=tmp_path / "plans.sqlite",
        policy_path=tmp_path / "policy.yaml",
        agent_token_file=agent_file,
        approver_token_sha256=hash_token(approver),
    )


def test_agent_token_is_loaded_stripped_and_the_approver_is_only_a_hash(tmp_path):
    tokens = load_tokens(_settings(tmp_path))
    assert tokens.agent == "agent-secret"
    assert tokens.approver_sha256 == hash_token("approver-secret")
    assert not hasattr(tokens, "approver")


def test_tokens_are_not_shown_in_repr(tmp_path):
    tokens = load_tokens(_settings(tmp_path))
    assert "agent-secret" not in repr(tokens)
    assert tokens.approver_sha256 not in repr(tokens)


def test_each_token_maps_to_its_principal(tmp_path):
    tokens = load_tokens(_settings(tmp_path))
    assert authenticate("Bearer agent-secret", tokens) == "agent"
    assert authenticate("Bearer approver-secret", tokens) == "approver"
    assert authenticate("bearer approver-secret", tokens) == "approver"


def test_the_hash_of_the_approver_token_is_not_a_credential(tmp_path):
    tokens = load_tokens(_settings(tmp_path))
    assert authenticate(f"Bearer {tokens.approver_sha256}", tokens) is None


def test_wrong_or_malformed_token_is_rejected(tmp_path):
    tokens = load_tokens(_settings(tmp_path))
    assert authenticate("Bearer wrong", tokens) is None
    assert authenticate("Bearer agent-secre", tokens) is None
    assert authenticate("Bearer agent-secrett", tokens) is None
    assert authenticate("Bearer approver-secre", tokens) is None
    assert authenticate("Bearer approver-secrett", tokens) is None
    assert authenticate("Bearer APPROVER-SECRET", tokens) is None
    assert authenticate("agent-secret", tokens) is None
    assert authenticate("Basic agent-secret", tokens) is None
    assert authenticate("Bearer ", tokens) is None
    assert authenticate("", tokens) is None
    assert authenticate(None, tokens) is None


def test_agent_token_is_not_the_approver_on_an_approver_route(tmp_path):
    tokens = load_tokens(_settings(tmp_path))
    principal = authenticate("Bearer agent-secret", tokens)
    assert not permits(principal, "approver")
    assert permits(authenticate("Bearer approver-secret", tokens), "approver")


def test_approver_satisfies_agent_operations_but_agent_does_not_approve():
    assert permits("approver", "agent")
    assert permits("approver", "approver")
    assert permits("agent", "agent")
    assert not permits("agent", "approver")
    assert not permits(None, "agent")


def test_agent_token_file_must_be_0600(tmp_path):
    settings = _settings(tmp_path)
    os.chmod(settings.agent_token_file, 0o644)
    with pytest.raises(PermissionError, match="0600"):
        load_tokens(settings)


def test_group_readable_agent_file_is_refused(tmp_path):
    settings = _settings(tmp_path)
    os.chmod(settings.agent_token_file, 0o640)
    with pytest.raises(PermissionError, match="chmod 600"):
        load_tokens(settings)


def test_an_agent_token_that_hashes_to_the_approver_hash_is_refused(tmp_path):
    with pytest.raises(ValueError, match="must differ"):
        load_tokens(_settings(tmp_path, agent="same", approver="same"))


def test_empty_token_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        load_tokens(_settings(tmp_path, agent="   "))


def test_generated_tokens_are_long_and_unique():
    a, b = generate_token(), generate_token()
    assert a != b
    assert len(a) >= 40
