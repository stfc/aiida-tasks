"""Session transcripts: v1 redaction and storage as a `SinglefileData` node.

A transcript is JSONL (one `{role, content, tool?}` per line) or plain text, and mixed input is
read line by line: a line that parses as a message object is redacted and capped structurally, any
other line is text. Redaction does three things. Known secret values (raw and JSON-escaped) are
replaced with `[REDACTED:<name>]`, and so is any token-like substring that hashes to the approver
token. Long output is cut to its first and last lines: tool output at `max_tool_output` bytes, and
every other message, `tool_calls` and text line at 4 times that (one call's arguments at twice).
Text inside content blocks is cut the same way. Any other oversized block is replaced by a block
that keeps its `type`, `name` and `id` and holds the truncation marker as `truncated`.

It is not a general secret scanner. Limits:

- Only literal occurrences are found, in one string at a time: a secret split across two messages,
  lines or JSON strings, or encoded (base64, URL-encoded, hex), is not. Dict keys are redacted like
  values.
- Known secrets are the agent token and the service process's environment variables named like a
  credential (`*_TOKEN`, `*_KEY`, `*_SECRET`, `*PASSWORD*`); values under 8 characters are skipped.
- The approver token is found only as a run of `[A-Za-z0-9_-]` of 32 or more characters, alone or
  inside a run of up to 512. A token-like run over 512 characters is replaced by
  `[REDACTED:LONG_TOKEN_RUN, N chars]` without being searched. Searching a run costs one hash per
  token-length window, so each transcript has a budget of `WINDOW_HASH_BUDGET` hashes; after it is
  spent every further run of 43 to 512 characters is replaced by
  `[REDACTED:UNSCANNED_TOKEN_RUN, N chars]`. Both markers apply only when an approver hash is given.

`check_size`, `known_secrets` and `redact` need no AiiDA and are meant to run off the worker
thread; only `store` runs on it.
"""

from __future__ import annotations

import io
import json
import os
import re
from collections.abc import Mapping
from typing import Any

from aiida import orm

from aiida_tasks.auth import TOKEN_LENGTH, hash_token
from aiida_tasks.config import Settings
from aiida_tasks.investigations import KIND_EXTRA
from aiida_tasks.lifecycle import now
from aiida_tasks.models import TRANSCRIPT_MAX_LENGTH, Issue, TaskError

TRANSCRIPT_KIND = "transcript"
AGENT_TOKEN_NAME = "AGENT_TOKEN"
APPROVER_TOKEN_MARK = "[REDACTED:APPROVER_TOKEN]"
MIN_SECRET_LENGTH = 8
EDGE_LINES = 5
MESSAGE_FACTOR = 4
MAX_WINDOW_RUN = 512
WINDOW_HASH_BUDGET = 2_000_000
LONG_RUN_NAME = "LONG_TOKEN_RUN"
UNSCANNED_RUN_NAME = "UNSCANNED_TOKEN_RUN"
KEPT_BLOCK_KEYS = ("type", "name", "id")
KEPT_VALUE_BYTES = 256
SECRET_NAME = re.compile(r"(_TOKEN|_KEY|_SECRET)$|PASSWORD", re.IGNORECASE)
TOKEN_LIKE = re.compile(r"[A-Za-z0-9_-]{32,}")

Secrets = list[tuple[str, str]]


def message_of(line: str) -> dict[str, Any] | None:
    """The message object on a JSONL line: a JSON object with a string `role` and a `content`."""
    try:
        message = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if not isinstance(message, dict) or not isinstance(message.get("role"), str):
        return None
    return message if "content" in message else None


def is_jsonl(text: str) -> bool:
    """True when every non-blank line is a message object and there is at least one."""
    found = False
    for line in text.split("\n"):
        if not line.strip():
            continue
        if message_of(line) is None:
            return False
        found = True
    return found


def check_size(text: str) -> None:
    """Raises TaskError 422 `transcript_too_large` over `TRANSCRIPT_MAX_LENGTH` characters."""
    if len(text) > TRANSCRIPT_MAX_LENGTH:
        raise TaskError(
            [
                Issue(
                    code="transcript_too_large",
                    message=f"the transcript is over {TRANSCRIPT_MAX_LENGTH} characters",
                    field="transcript",
                    hint="send the part that matters, or shorten long tool output first",
                )
            ],
            status=422,
        )


def known_secrets(settings: Settings, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The agent token and every environment variable that looks like a credential, by name."""
    secrets: dict[str, str] = {}
    for name, value in (os.environ if environ is None else environ).items():
        if SECRET_NAME.search(name):
            secrets[name] = value
    try:
        secrets[AGENT_TOKEN_NAME] = settings.agent_token_file.read_text().strip()
    except OSError:
        pass
    return secrets


def redact(
    text: str,
    known_secrets: Mapping[str, str],
    max_tool_output: int,
    approver_sha256: str | None = None,
) -> str:
    """Redact a transcript, line by line. Secrets are replaced first, so a cut cannot leave half
    of one. Values shorter than 8 characters are never replaced.

    A message line has its strings redacted, then its size capped: tool-role content over
    `max_tool_output` bytes keeps its first and last lines and gains `[truncated, N bytes]` (N is
    its original size, measured as JSON for content that is not a string); the content of other
    roles, `tool_calls` and other keys are capped at 4 times that. A blank line is dropped when
    the transcript has any message line. Any other line is text: secrets are replaced and the line
    is capped at 4 times `max_tool_output` bytes. `approver_sha256`, when given, also redacts every
    token-like substring that hashes to it. Invalid surrogates become `?`.
    """
    secrets = _secret_forms(known_secrets)
    limit = max_tool_output
    scan = _TokenScan(approver_sha256)
    lines = _clean(text).split("\n")
    jsonl = any(message_of(line) is not None for line in lines)

    def hide(value: str) -> str:
        return scan.hide(_replace(_clean(value), secrets))

    out: list[str] = []
    for line in lines:
        message = message_of(line) if jsonl else None
        if message is not None:
            try:
                shrunk = _shrink(_map_strings(message, hide), limit)
            except RecursionError:
                pass
            else:
                out.append(json.dumps(shrunk, ensure_ascii=False))
                continue
        elif jsonl and not line.strip():
            continue
        out.append(_cap_text(hide(line), MESSAGE_FACTOR * limit))
    return "\n".join(out) + ("\n" if jsonl else "")


def store(
    text: str, *, session: orm.Node, investigation: str, group: orm.Group
) -> orm.SinglefileData:
    """Store redacted transcript `text` as `transcript.jsonl` (when every line is a message) or
    `transcript.txt`, in `group`."""
    filename = "transcript.jsonl" if is_jsonl(text) else "transcript.txt"
    node = orm.SinglefileData(io.BytesIO(_encode(text)), filename=filename)
    node.label = f"transcript of {session.uuid}"
    node.store()
    node.base.extras.set_many(
        {
            "session": session.uuid,
            "investigation": investigation,
            KIND_EXTRA: TRANSCRIPT_KIND,
            "stored_at": now(),
        }
    )
    group.add_nodes(node)
    return node


def _secret_forms(known_secrets: Mapping[str, str]) -> Secrets:
    """Each usable secret as it appears raw and JSON-escaped, longest first."""
    forms: set[tuple[str, str]] = set()
    for name, value in known_secrets.items():
        if len(value) < MIN_SECRET_LENGTH:
            continue
        forms.add((name, value))
        for ensure_ascii in (True, False):
            forms.add((name, json.dumps(value, ensure_ascii=ensure_ascii)[1:-1]))
    return sorted(forms, key=lambda item: (-len(item[1]), item[0]))


def _replace(text: str, secrets: Secrets) -> str:
    for name, value in secrets:
        text = text.replace(value, f"[REDACTED:{name}]")
    return text


class _TokenScan:
    """Hides the approver token in token-like runs, within one transcript's hash budget."""

    def __init__(self, digest: str | None) -> None:
        self._digest = digest
        self._budget = WINDOW_HASH_BUDGET
        self._spent = False

    def hide(self, text: str) -> str:
        if self._digest is None:
            return text
        return TOKEN_LIKE.sub(self._swap, text)

    def _swap(self, match: re.Match[str]) -> str:
        run = match.group()
        size = len(run)
        if size > MAX_WINDOW_RUN:
            return _run_marker(LONG_RUN_NAME, size)
        if size < TOKEN_LENGTH:
            return run
        cost = size - TOKEN_LENGTH + 1
        if self._spent or cost > self._budget:
            self._spent = True
            return _run_marker(UNSCANNED_RUN_NAME, size)
        self._budget -= cost
        for start in range(cost):
            if hash_token(run[start : start + TOKEN_LENGTH]) == self._digest:
                return run[:start] + APPROVER_TOKEN_MARK + run[start + TOKEN_LENGTH :]
        return run


def _run_marker(name: str, size: int) -> str:
    return f"[REDACTED:{name}, {size} chars]"


def _clean(text: str) -> str:
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _encode(text: str) -> bytes:
    return text.encode("utf-8", errors="replace")


def _map_strings(value: Any, fn: Any) -> Any:
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, list):
        return [_map_strings(item, fn) for item in value]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            new = fn(key)
            while new in out:
                new += "'"
            out[new] = _map_strings(item, fn)
        return out
    return value


def _size(value: Any) -> int:
    """Bytes of a string, or of the JSON of anything else."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return len(_encode(text))


def _marker(size: int) -> str:
    return f"[truncated, {size} bytes]"


def _shrink(message: dict[str, Any], limit: int) -> dict[str, Any]:
    """The message with its content, `tool_calls` and other keys capped (see `redact`)."""
    cap = MESSAGE_FACTOR * limit
    out: dict[str, Any] = {}
    for key, value in message.items():
        if key == "role":
            out[key] = value
        elif key == "content":
            text_limit = limit if message["role"] == "tool" else cap
            out[key] = _shrink_content(value, text_limit, cap, limit)
        elif key == "tool_calls":
            out[key] = _shrink_calls(value, cap)
        else:
            out[key] = value if _size(value) <= cap else _marker(_size(value))
    return out


def _shrink_content(content: Any, limit: int, cap: int, tool_limit: int) -> Any:
    """String content over `limit` is cut. List content has its text blocks cut to `limit`, its
    tool results to `tool_limit` and its other oversized blocks replaced by the marker, and the
    whole is cut to `cap` if still larger. Any other content over `limit` becomes the marker."""
    if isinstance(content, str):
        size = _size(content)
        return _truncate(content, limit, size) if size > limit else content
    if isinstance(content, list):
        shrunk = [_shrink_block(block, limit, cap, tool_limit) for block in content]
        size = _size(shrunk)
        return shrunk if size <= cap else _truncate(json.dumps(shrunk), cap, size)
    size = _size(content)
    return content if size <= limit else _marker(size)


def _shrink_block(block: Any, limit: int, cap: int, tool_limit: int) -> Any:
    if isinstance(block, str):
        size = _size(block)
        return _truncate(block, limit, size) if size > limit else block
    if isinstance(block, dict):
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str):
            return {**block, "text": _shrink_block(block["text"], limit, cap, tool_limit)}
        if kind == "tool_result" and "content" in block:
            content = _shrink_content(block["content"], tool_limit, cap, tool_limit)
            return {**block, "content": content}
    size = _size(block)
    if size <= limit:
        return block
    if isinstance(block, dict):
        return _truncated_block(block, size)
    return _marker(size)


def _truncated_block(block: dict[str, Any], size: int) -> dict[str, Any]:
    """The identity of an oversized block (`type`, `name`, `id`, when short strings) and the marker."""
    kept = {
        key: block[key]
        for key in KEPT_BLOCK_KEYS
        if isinstance(block.get(key), str) and _size(block[key]) <= KEPT_VALUE_BYTES
    }
    return {**kept, "truncated": _marker(size)}


def _shrink_calls(calls: Any, cap: int) -> Any:
    """Each call's string arguments cut to half of `cap`; the list becomes the marker if it is
    still over `cap`."""
    if isinstance(calls, list):
        calls = [_shrink_call(call, cap) for call in calls]
    size = _size(calls)
    return calls if size <= cap else _marker(size)


def _shrink_call(call: Any, cap: int) -> Any:
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict):
        return call
    arguments = function.get("arguments")
    if isinstance(arguments, str) and _size(arguments) > cap // 2:
        function = {**function, "arguments": _truncate(arguments, cap // 2, _size(arguments))}
        return {**call, "function": function}
    return call


def _cap_text(line: str, cap: int) -> str:
    size = _size(line)
    return _truncate(line, cap, size) if size > cap else line


def _truncate(content: str, limit: int, original_size: int) -> str:
    lines = content.splitlines()
    if len(lines) > 2 * EDGE_LINES:
        head, tail = "\n".join(lines[:EDGE_LINES]), "\n".join(lines[-EDGE_LINES:])
    else:
        head = tail = content
    budget = limit // 2
    return f"{_first_bytes(head, budget)}\n{_marker(original_size)}\n{_last_bytes(tail, budget)}"


def _first_bytes(text: str, count: int) -> str:
    return _encode(text)[:count].decode(errors="ignore")


def _last_bytes(text: str, count: int) -> str:
    data = _encode(text)
    return data[max(len(data) - count, 0) :].decode(errors="ignore") if count else ""
