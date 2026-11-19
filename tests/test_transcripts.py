"""Transcript redaction: truncation of long tool output, secret replacement, plain-text fallback."""

from __future__ import annotations

import json

import pytest
from stubs import make_settings

from aiida_tasks.transcripts import AGENT_TOKEN_NAME, known_secrets, parse_jsonl, redact

LIMIT = 4096


def _jsonl(*messages: dict) -> str:
    return "\n".join(json.dumps(m) for m in messages) + "\n"


def _messages(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines()]


def _tool(content: str) -> str:
    return _jsonl({"role": "tool", "tool": "bash", "content": content})


def test_a_multi_line_tool_output_keeps_its_first_and_last_lines_and_is_capped():
    lines = [f"line {i} " + "x" * 90 for i in range(1000)]  # about 100 KB
    content = "\n".join(lines)
    out = _messages(redact(_tool(content), {}, LIMIT))[0]["content"]
    assert lines[0] in out and lines[4] in out
    assert lines[-1] in out and lines[-5] in out
    assert lines[5] not in out and lines[-6] not in out
    assert f"[truncated, {len(content.encode())} bytes]" in out
    assert len(out.encode()) < LIMIT + 100


def test_a_single_line_tool_output_over_the_limit_is_cut_too():
    content = "y" * 100_000
    out = _messages(redact(_tool(content), {}, LIMIT))[0]["content"]
    assert "[truncated, 100000 bytes]" in out
    assert len(out.encode()) < LIMIT + 100
    assert out.startswith("y") and out.endswith("y")


def test_tool_output_within_the_limit_and_other_roles_are_left_alone():
    long_user = "u" * 50_000
    text = _jsonl(
        {"role": "tool", "content": "short output"},
        {"role": "user", "content": long_user},
        {"role": "assistant", "content": "done"},
    )
    messages = _messages(redact(text, {}, LIMIT))
    assert messages[0]["content"] == "short output"
    assert messages[1]["content"] == long_user
    assert messages[2]["content"] == "done"


def test_truncation_counts_bytes_and_survives_multibyte_text():
    content = "é" * 100_000
    out = _messages(redact(_tool(content), {}, LIMIT))[0]["content"]
    assert "[truncated, 200000 bytes]" in out
    assert len(out.encode()) < LIMIT + 100


@pytest.mark.parametrize(
    "name", ["GITHUB_TOKEN", "MY_API_KEY", "DB_SECRET", "DB_PASSWORD", "password_file", "PASSWORDS"]
)
def test_environment_variables_with_credential_names_are_redacted(name, tmp_path):
    environ = {name: "s3cr3t-value-123", "HARMLESS": "plain-value-123"}
    secrets = known_secrets(make_settings(tmp_path), environ)
    assert secrets[name] == "s3cr3t-value-123"
    assert "HARMLESS" not in secrets
    text = _jsonl({"role": "user", "content": "the value is s3cr3t-value-123 and plain-value-123"})
    out = _messages(redact(text, secrets, LIMIT))[0]["content"]
    assert f"[REDACTED:{name}]" in out
    assert "s3cr3t-value-123" not in out
    assert "plain-value-123" in out


def test_the_agent_token_is_redacted(tmp_path):
    settings = make_settings(tmp_path)
    settings.agent_token_file.write_text("agent-token-value-xyz\n")
    secrets = known_secrets(settings, {})
    assert secrets == {AGENT_TOKEN_NAME: "agent-token-value-xyz"}
    out = redact("Authorization: Bearer agent-token-value-xyz", secrets, LIMIT)
    assert out == f"Authorization: Bearer [REDACTED:{AGENT_TOKEN_NAME}]"


def test_a_missing_agent_token_file_adds_no_secret(tmp_path):
    assert known_secrets(make_settings(tmp_path), {}) == {}


def test_values_shorter_than_eight_characters_are_not_redacted():
    secrets = {"SHORT_TOKEN": "1234567", "LONG_TOKEN": "12345678"}
    out = redact("a 1234567 b 12345678", secrets, LIMIT)
    assert out == "a 1234567 b [REDACTED:LONG_TOKEN]"


def test_the_longest_secret_is_replaced_first():
    secrets = {"A_KEY": "abcdefgh", "B_KEY": "abcdefghij"}
    assert redact("x abcdefghij y", secrets, LIMIT) == "x [REDACTED:B_KEY] y"


def test_a_secret_in_json_escaped_text_is_redacted():
    secret = 'pa"ss\\word-123'
    text = _jsonl({"role": "tool", "content": f"export PASSWORD='{secret}'"})
    out = redact(text, {"DB_PASSWORD": secret}, LIMIT)
    assert secret not in _messages(out)[0]["content"]
    assert "[REDACTED:DB_PASSWORD]" in out


def test_a_secret_at_the_cut_boundary_does_not_survive_truncation():
    secret = "SECRETVALUE-123"
    content = "a" * (LIMIT // 2 - 5) + secret + "b" * 100_000
    out = redact(_tool(content), {"X_TOKEN": secret}, LIMIT)
    assert "SECRET" not in out
    assert "VALUE-123" not in out


def test_plain_text_is_only_secret_redacted_never_truncated():
    text = "plain log\n" + "z" * 50_000 + "\ntoken=abcdefgh-ijkl\n"
    out = redact(text, {"T_TOKEN": "abcdefgh-ijkl"}, LIMIT)
    assert "[REDACTED:T_TOKEN]" in out
    assert "abcdefgh-ijkl" not in out
    assert "truncated" not in out
    assert len(out) > 50_000


@pytest.mark.parametrize(
    "text",
    [
        '{"role": "user", "content": "ok"}\nnot json at all\n',
        '{"role": "user"}\n',
        '{"content": "no role"}\n',
        '["role", "content"]\n',
        "",
    ],
)
def test_input_that_is_not_all_role_content_objects_is_plain_text(text):
    assert parse_jsonl(text) is None


def test_plain_text_fallback_applies_when_one_line_is_not_a_message():
    tool = json.dumps({"role": "tool", "content": "q" * 20_000})
    text = f"{tool}\nplain line with abcdefghij\n"
    out = redact(text, {"S_KEY": "abcdefghij"}, LIMIT)
    assert "truncated" not in out
    assert "[REDACTED:S_KEY]" in out
    assert tool in out


def test_blank_lines_are_skipped_and_the_output_is_jsonl():
    text = '{"role": "user", "content": "a"}\n\n{"role": "assistant", "content": "b"}\n'
    out = redact(text, {}, LIMIT)
    assert [m["content"] for m in _messages(out)] == ["a", "b"]
