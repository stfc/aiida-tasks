"""The OpenAPI document: the committed snapshot, its enums, and the CLI command that writes it."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from aiida_tasks.models import EVENT_KINDS, PAUSE_CODES, PLAN_STATES, STEP_STATES
from aiida_tasks.transports.cli import main
from aiida_tasks.transports.http import openapi_document

SNAPSHOT = Path(__file__).resolve().parent.parent / "docs" / "openapi.json"
REGENERATE = "regenerate with: make openapi"


def _schemas() -> dict:
    return openapi_document()["components"]["schemas"]


def _enum(schema: dict) -> list | None:
    """The enum of a property, whether it is bare or optional (anyOf with null)."""
    if "enum" in schema:
        return schema["enum"]
    for option in schema.get("anyOf", []):
        if "enum" in option:
            return option["enum"]
    return None


def test_the_committed_snapshot_matches_the_app():
    committed = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert committed == openapi_document(), f"docs/openapi.json is out of date; {REGENERATE}"


def _properties(name: str) -> dict:
    return _schemas()[name]["properties"]


def test_states_pause_codes_and_event_kinds_are_enums():
    assert _enum(_properties("CheckResponse")["state"]) == list(PLAN_STATES)
    assert _enum(_properties("ProposeResponse")["state"]) == list(PLAN_STATES)
    assert _enum(_properties("ChainSummary")["state"]) == list(PLAN_STATES)
    assert _enum(_properties("StepStatus")["state"]) == list(STEP_STATES)
    assert _enum(_properties("CheckResponse")["pause_code"]) == list(PAUSE_CODES)
    assert _enum(_properties("PlanEvent")["kind"]) == list(EVENT_KINDS)
    assert _enum(_properties("Issue")["severity"]) == ["error", "warning"]


def test_next_actions_and_task_documentation_are_in_the_schema():
    schemas = _schemas()
    assert "continue_" in _enum(schemas["NextAction"]["properties"]["action"])
    check = schemas["CheckResponse"]["properties"]
    assert "next_actions" in check
    task_info = schemas["TaskInfo"]["properties"]
    assert {"usage", "examples"} <= set(task_info)


def test_the_cli_prints_the_document_with_no_config_or_profile():
    result = CliRunner().invoke(main, ["openapi"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == openapi_document()


def test_the_cli_writes_the_document_to_a_file(tmp_path):
    target = tmp_path / "openapi.json"
    result = CliRunner().invoke(main, ["openapi", "--output", str(target)])
    assert result.exit_code == 0, result.output
    assert json.loads(target.read_text(encoding="utf-8")) == openapi_document()
