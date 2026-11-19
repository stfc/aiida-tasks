"""Session transcripts: v1 redaction and storage as a `SinglefileData` node.

A transcript is JSONL (one `{role, content, tool?}` per line) or plain text. Redaction does two
things: long tool output is cut to its first and last lines, and known secret values are replaced
with `[REDACTED:<name>]`. It is not a general secret scanner. Runs on the worker thread (storage).
"""

from __future__ import annotations

import io
import json
import os
import re
from collections.abc import Mapping
from typing import Any

from aiida import orm

from aiida_tasks.config import Settings
from aiida_tasks.investigations import KIND_EXTRA
from aiida_tasks.lifecycle import now

TRANSCRIPT_KIND = "transcript"
AGENT_TOKEN_NAME = "AGENT_TOKEN"
MIN_SECRET_LENGTH = 8
EDGE_LINES = 5
SECRET_NAME = re.compile(r"(_TOKEN|_KEY|_SECRET)$|PASSWORD", re.IGNORECASE)


def parse_jsonl(text: str) -> list[dict[str, Any]] | None:
    """The messages of a JSONL transcript, or None when any non-blank line is not a JSON object
    with a string `role` and a `content`, or there is no line at all."""
    messages: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except ValueError:
            return None
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            return None
        if "content" not in message:
            return None
        messages.append(message)
    return messages or None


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


def redact(text: str, known_secrets: Mapping[str, str], max_tool_output: int) -> str:
    """Redact a transcript. Secrets are replaced first, so a cut cannot leave half of one.

    JSONL: tool-role content over `max_tool_output` bytes keeps its first and last lines, is capped
    to about `max_tool_output` bytes, and gains `[truncated, N bytes]` (N is its original size).
    Plain text: only the secrets are replaced. Values shorter than 8 characters are never replaced.
    """
    ordered = sorted(
        ((name, value) for name, value in known_secrets.items() if len(value) >= MIN_SECRET_LENGTH),
        key=lambda item: len(item[1]),
        reverse=True,
    )
    messages = parse_jsonl(text)
    if messages is None:
        return _replace(text, ordered)
    lines = []
    for message in messages:
        content = message.get("content")
        size = len(content.encode()) if isinstance(content, str) else 0
        redacted: dict[str, Any] = _redact_value(message, ordered)
        if message["role"] == "tool" and isinstance(content, str) and size > max_tool_output:
            redacted["content"] = _truncate(redacted["content"], max_tool_output, size)
        lines.append(json.dumps(redacted, ensure_ascii=False))
    return "\n".join(lines) + "\n"


def store(
    text: str, *, session: orm.Node, investigation: str, group: orm.Group
) -> orm.SinglefileData:
    """Store redacted transcript `text` as `transcript.jsonl` or `transcript.txt`, in `group`."""
    filename = "transcript.jsonl" if parse_jsonl(text) is not None else "transcript.txt"
    node = orm.SinglefileData(io.BytesIO(text.encode()), filename=filename)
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


def _replace(text: str, secrets: list[tuple[str, str]]) -> str:
    for name, value in secrets:
        text = text.replace(value, f"[REDACTED:{name}]")
    return text


def _redact_value(value: Any, secrets: list[tuple[str, str]]) -> Any:
    if isinstance(value, str):
        return _replace(value, secrets)
    if isinstance(value, list):
        return [_redact_value(item, secrets) for item in value]
    if isinstance(value, dict):
        return {key: _redact_value(item, secrets) for key, item in value.items()}
    return value


def _truncate(content: str, limit: int, original_size: int) -> str:
    lines = content.splitlines()
    if len(lines) > 2 * EDGE_LINES:
        head, tail = "\n".join(lines[:EDGE_LINES]), "\n".join(lines[-EDGE_LINES:])
    else:
        head = tail = content
    budget = limit // 2
    marker = f"[truncated, {original_size} bytes]"
    return f"{_first_bytes(head, budget)}\n{marker}\n{_last_bytes(tail, budget)}"


def _first_bytes(text: str, count: int) -> str:
    return text.encode()[:count].decode(errors="ignore")


def _last_bytes(text: str, count: int) -> str:
    data = text.encode()
    return data[max(len(data) - count, 0) :].decode(errors="ignore") if count else ""

