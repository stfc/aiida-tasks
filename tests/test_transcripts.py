"""Transcript redaction: truncation of long tool output, secret replacement, plain-text fallback."""

from __future__ import annotations

import json
import time

import pytest
from stubs import make_settings

from aiida_tasks import transcripts
from aiida_tasks.auth import generate_token, hash_token
from aiida_tasks.models import TRANSCRIPT_MAX_LENGTH, TaskError
from aiida_tasks.transcripts import (
    AGENT_TOKEN_NAME,
    check_size,
    known_secrets,
    is_jsonl,
    redact,
)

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


def test_tool_output_within_the_limit_and_ordinary_messages_are_left_alone():
    ordinary = "u" * (4 * LIMIT)
    text = _jsonl(
        {"role": "tool", "content": "short output"},
        {"role": "user", "content": ordinary},
        {"role": "assistant", "content": "done"},
    )
    messages = _messages(redact(text, {}, LIMIT))
    assert messages[0]["content"] == "short output"
    assert messages[1]["content"] == ordinary
    assert messages[2]["content"] == "done"


def test_an_oversized_non_tool_message_is_capped_at_four_times_the_limit():
    out = _messages(redact(_jsonl({"role": "user", "content": "u" * 50_000}), {}, LIMIT))[0]
    assert "[truncated, 50000 bytes]" in out["content"]
    assert 4 * LIMIT - 100 < len(out["content"].encode()) < 4 * LIMIT + 100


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


def test_plain_text_is_secret_redacted_and_each_line_is_byte_capped():
    text = "plain log\n" + "z" * 50_000 + "\ntoken=abcdefgh-ijkl\nshort\n"
    out = redact(text, {"T_TOKEN": "abcdefgh-ijkl"}, LIMIT)
    lines = out.split("\n")
    assert lines[0] == "plain log"
    assert "[truncated, 50000 bytes]" in out
    assert max(len(line.encode()) for line in lines) < 4 * LIMIT + 100
    assert "token=[REDACTED:T_TOKEN]" in lines
    assert "abcdefgh-ijkl" not in out
    assert out.endswith("short\n")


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
    assert not is_jsonl(text)


def test_a_message_line_is_truncated_even_beside_a_text_line():
    tool = json.dumps({"role": "tool", "content": "q" * 20_000})
    text = f"{tool}\nplain line with abcdefghij\n"
    lines = redact(text, {"S_KEY": "abcdefghij"}, LIMIT).splitlines()
    assert "[truncated, 20000 bytes]" in json.loads(lines[0])["content"]
    assert lines[1] == "plain line with [REDACTED:S_KEY]"


def test_blank_lines_are_skipped_and_the_output_is_jsonl():
    text = '{"role": "user", "content": "a"}\n\n{"role": "assistant", "content": "b"}\n'
    out = redact(text, {}, LIMIT)
    assert [m["content"] for m in _messages(out)] == ["a", "b"]


# ---- content that is not a string -------------------------------------------------------


def test_list_content_is_measured_by_its_json_size_and_its_text_blocks_are_cut():
    blocks = [{"type": "text", "text": "t" * 50_000}, {"type": "text", "text": "short"}]
    out = _messages(redact(_tool_blocks(blocks), {}, LIMIT))[0]["content"]
    assert "[truncated, 50000 bytes]" in out[0]["text"]
    assert len(out[0]["text"].encode()) < LIMIT + 100
    assert out[1] == {"type": "text", "text": "short"}


def _tool_blocks(content) -> str:
    return _jsonl({"role": "tool", "content": content})


def test_a_nested_tool_result_in_a_user_message_is_cut_to_the_tool_limit():
    block = {"type": "tool_result", "tool_use_id": "t1", "content": "r" * 30_000}
    text = _jsonl({"role": "user", "content": [block, {"type": "text", "text": "ok"}]})
    out = _messages(redact(text, {}, LIMIT))[0]["content"]
    assert "[truncated, 30000 bytes]" in out[0]["content"]
    assert len(out[0]["content"].encode()) < LIMIT + 100
    assert out[1]["text"] == "ok"


def test_a_tool_result_whose_content_is_a_list_of_text_blocks_is_cut():
    block = {
        "type": "tool_result",
        "content": [{"type": "text", "text": "r" * 30_000}],
    }
    text = _jsonl({"role": "user", "content": [block]})
    inner = _messages(redact(text, {}, LIMIT))[0]["content"][0]["content"][0]["text"]
    assert "[truncated, 30000 bytes]" in inner


def test_an_oversized_block_of_any_other_kind_becomes_the_marker():
    image = {"type": "image", "source": {"data": "d" * 40_000}}
    small = {"type": "image", "source": {"data": "tiny"}}
    out = _messages(redact(_tool_blocks([image, small]), {}, LIMIT))[0]["content"]
    assert out[0] == {"type": "image", "truncated": out[0]["truncated"]}
    assert out[0]["truncated"].startswith("[truncated, ")
    assert out[1] == small


def test_an_oversized_tool_use_block_keeps_its_type_name_and_id():
    call = {"type": "tool_use", "id": "toolu_1", "name": "write", "input": {"data": "d" * 40_000}}
    out = _messages(redact(_tool_blocks([call]), {}, LIMIT))[0]["content"][0]
    assert {k: out[k] for k in ("type", "id", "name")} == {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "write",
    }
    assert out["truncated"].startswith("[truncated, ")
    assert "input" not in out


def test_a_dict_content_over_the_limit_becomes_the_marker():
    out = _messages(redact(_tool_blocks({"rows": ["x" * 100] * 500}), {}, LIMIT))[0]["content"]
    assert out.startswith("[truncated, ")


def test_many_blocks_that_each_fit_are_still_capped_as_a_message():
    blocks = [{"type": "text", "text": "w" * 3_000} for _ in range(100)]
    out = _messages(redact(_jsonl({"role": "assistant", "content": blocks}), {}, LIMIT))[0]
    assert isinstance(out["content"], str)
    assert len(out["content"].encode()) < 4 * LIMIT + 100


def test_oversized_tool_call_arguments_are_cut():
    call = {"id": "c1", "function": {"name": "bash", "arguments": "a" * 100_000}}
    text = _jsonl({"role": "assistant", "content": "", "tool_calls": [call]})
    arguments = _messages(redact(text, {}, LIMIT))[0]["tool_calls"][0]["function"]["arguments"]
    assert "[truncated, 100000 bytes]" in arguments
    assert len(arguments.encode()) < 2 * LIMIT + 100


def test_any_other_oversized_message_key_becomes_the_marker():
    text = _jsonl({"role": "assistant", "content": "ok", "extra": ["e" * 100] * 1000})
    assert _messages(redact(text, {}, LIMIT))[0]["extra"].startswith("[truncated, ")


def test_secrets_inside_blocks_are_redacted_before_they_are_cut():
    secret = "SECRETVALUE-123"
    block = {"type": "text", "text": "a" * (LIMIT // 2 - 5) + secret + "b" * 100_000}
    out = redact(_tool_blocks([block]), {"X_TOKEN": secret}, LIMIT)
    assert "SECRET" not in out and "VALUE-123" not in out


# ---- lines, escapes and look-alikes -----------------------------------------------------


def test_one_bad_line_does_not_turn_the_rest_of_a_jsonl_transcript_into_text():
    good = json.dumps({"role": "tool", "content": "g" * 20_000})
    text = f"garbage {{\n{good}\n"
    lines = redact(text, {}, LIMIT).splitlines()
    assert lines[0] == "garbage {"
    assert "[truncated, 20000 bytes]" in json.loads(lines[1])["content"]


def test_a_json_escaped_secret_in_a_text_line_is_redacted():
    secret = 'pa"ss\\wörd-123'
    escaped = json.dumps({"k": secret})  # a JSON line that is not a message
    out = redact(escaped, {"DB_PASSWORD": secret}, LIMIT)
    assert "[REDACTED:DB_PASSWORD]" in out
    assert "ss" not in out.replace("[REDACTED:DB_PASSWORD]", "")
    ascii_form = json.dumps({"k": secret}, ensure_ascii=True)
    assert "[REDACTED:DB_PASSWORD]" in redact(ascii_form, {"DB_PASSWORD": secret}, LIMIT)


def test_the_approver_token_is_redacted_wherever_it_appears():
    token = generate_token()
    digest = hash_token(token)
    other = generate_token()
    text = _jsonl(
        {"role": "user", "content": f"export APPROVER={token} and {other}"},
        {"role": "tool", "content": [{"type": "text", "text": f"Bearer {token}"}]},
    ) + f"a plain line {token}\n"
    out = redact(text, {}, LIMIT, digest)
    assert token not in out
    assert out.count("[REDACTED:APPROVER_TOKEN]") == 3
    assert other in out


def test_the_approver_token_is_found_behind_a_word_character_prefix():
    token = generate_token()
    out = redact(f"approver_{token}", {}, LIMIT, hash_token(token))
    assert token not in out
    assert out.startswith("approver_[REDACTED:APPROVER_TOKEN]")


def test_without_an_approver_hash_token_like_strings_stay():
    token = generate_token()
    assert redact(f"x {token}", {}, LIMIT) == f"x {token}"


def test_invalid_surrogates_do_not_break_redaction_or_storage_encoding():
    text = '{"role": "user", "content": "bad \\ud800 pair"}\nraw \ud800 line\n'
    out = redact(text, {}, LIMIT)
    out.encode("utf-8")
    assert "bad ? pair" in out
    assert "raw ? line" in out


def test_a_transcript_over_the_size_limit_is_refused():
    with pytest.raises(TaskError) as caught:
        check_size("x" * (TRANSCRIPT_MAX_LENGTH + 1))
    assert caught.value.status == 422
    assert caught.value.issues[0].code == "transcript_too_large"
    check_size("x" * 1000)


def test_deeply_nested_content_falls_back_to_a_capped_text_line():
    deep = '{"role": "user", "content": ' + "[" * 900 + "]" * 900 + "}"
    out = redact(deep, {}, LIMIT)
    out.encode()


# ---- the approver token: long runs, the hash budget, keys -------------------------------


def _count_hashes(monkeypatch) -> list[int]:
    calls = [0]
    real = transcripts.hash_token

    def counting(value):
        calls[0] += 1
        return real(value)

    monkeypatch.setattr(transcripts, "hash_token", counting)
    return calls


def test_a_token_like_run_over_512_characters_is_replaced_by_a_marker(monkeypatch):
    token = generate_token()
    calls = _count_hashes(monkeypatch)
    run = "a" * 300 + token + "b" * 300
    out = redact(f"before {run} after", {}, LIMIT, hash_token(token))
    assert token not in out
    assert out == f"before [REDACTED:LONG_TOKEN_RUN, {len(run)} chars] after"
    assert calls[0] == 0


def test_a_run_of_512_characters_is_still_searched():
    token = generate_token()
    run = "a" * 100 + token + "b" * (512 - 100 - len(token))
    out = redact(run, {}, LIMIT, hash_token(token))
    assert token not in out
    assert "[REDACTED:APPROVER_TOKEN]" in out


def test_dict_keys_are_redacted_like_values():
    token = generate_token()
    secret = "s3cr3t-value-123"
    message = {"role": "tool", "content": {f"key {token}": 1, secret: 2, "plain": 3}}
    out = redact(_jsonl(message), {"DB_PASSWORD": secret}, LIMIT, hash_token(token))
    assert token not in out and secret not in out
    keys = set(_messages(out)[0]["content"])
    assert keys == {"key [REDACTED:APPROVER_TOKEN]", "[REDACTED:DB_PASSWORD]", "plain"}


def test_keys_that_redact_to_the_same_text_keep_both_values():
    one, two = "first-secret-value", "second-secret-value"
    message = {"role": "tool", "content": {one: 1, two: 2}}
    out = redact(_jsonl(message), {"A_KEY": one, "B_KEY": two}, LIMIT)
    assert sorted(_messages(out)[0]["content"].values()) == [1, 2]


def test_the_hash_budget_bounds_the_work_and_later_runs_are_marked(monkeypatch):
    token = generate_token()
    monkeypatch.setattr(transcripts, "WINDOW_HASH_BUDGET", 1000)
    calls = _count_hashes(monkeypatch)
    run = "a" * 512
    lines = [json.dumps({"role": "tool", "content": run}) for _ in range(50)]
    out = redact("\n".join(lines) + "\n", {}, LIMIT, hash_token(token))
    assert calls[0] <= 1000
    contents = [m["content"] for m in _messages(out)]
    assert contents[0] == run and contents[1] == run
    assert all(c == "[REDACTED:UNSCANNED_TOKEN_RUN, 512 chars]" for c in contents[2:])


def test_a_token_in_an_early_run_is_found_before_the_budget_runs_out(monkeypatch):
    token = generate_token()
    monkeypatch.setattr(transcripts, "WINDOW_HASH_BUDGET", 600)
    text = f"x {token} y\n" + "\n".join("a" * 512 for _ in range(10))
    out = redact(text, {}, LIMIT, hash_token(token))
    assert token not in out
    assert out.startswith("x [REDACTED:APPROVER_TOKEN] y\n")


def test_an_adversarial_transcript_of_long_runs_redacts_within_a_time_bound(monkeypatch):
    token = generate_token()
    calls = _count_hashes(monkeypatch)
    line = json.dumps({"role": "tool", "content": "z" * 512})
    text = "\n".join([line] * 6000) + "\n"
    started = time.monotonic()
    out = redact(text, {}, LIMIT, hash_token(token))
    assert time.monotonic() - started < 30
    assert calls[0] <= transcripts.WINDOW_HASH_BUDGET
    assert "UNSCANNED_TOKEN_RUN" in out


def test_the_budget_is_per_transcript(monkeypatch):
    token = generate_token()
    monkeypatch.setattr(transcripts, "WINDOW_HASH_BUDGET", 100)
    run = "a" * 100
    first = redact(f"{run}\n{run}", {}, LIMIT, hash_token(token))
    second = redact(run, {}, LIMIT, hash_token(token))
    assert "UNSCANNED_TOKEN_RUN" in first
    assert second == run
