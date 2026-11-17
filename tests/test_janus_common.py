"""janus_common: the janus pin check, the preflight of an MlipTask, and the import rule of the
mlip_* modules."""

from __future__ import annotations

import subprocess
import sys

from packaging.specifiers import SpecifierSet

from aiida_tasks.config import TargetConfig
from aiida_tasks.tasks import janus_common
from aiida_tasks.tasks.janus_common import janus_version_verdict
from aiida_tasks.tasks.mlip_singlepoint import MlipSinglepointTask

REQUIRED = SpecifierSet(">=0.9,<0.10")


def _target(**overrides) -> TargetConfig:
    fields = {
        "name": "local",
        "computer": "localhost",
        "codes": {"janus": "janus@localhost"},
        "resources": {"default": {"num_machines": 1, "num_mpiprocs_per_machine": 1}},
        **overrides,
    }
    return TargetConfig(**fields)


TARGET = _target()


def test_module_import_loads_no_mlip_runtime():
    code = (
        "import sys, aiida_tasks.tasks.janus_common, aiida_tasks.tasks.mlip_md, "
        "aiida_tasks.tasks.mlip_phonon, aiida_tasks.tasks.mlip_relax, "
        "aiida_tasks.tasks.mlip_singlepoint;"
        "bad = [n for n in ('torch', 'mace', 'janus_core') if n in sys.modules];"
        "print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_janus_version_verdict_accepts_a_matching_janus():
    ok, _ = janus_version_verdict(0, "janus-core 0.9.1\n", "janus:0.9", REQUIRED, ["docker"])
    assert ok is True


def test_janus_version_verdict_rejects_a_mismatched_janus():
    ok, _ = janus_version_verdict(0, "janus-core 0.8.0\n", "janus:0.8", REQUIRED, ["docker"])
    assert ok is False


def test_janus_version_verdict_rejects_a_failed_or_silent_run():
    failed, _ = janus_version_verdict(1, "boom", "janus:0.9", REQUIRED, ["docker"])
    silent, _ = janus_version_verdict(0, "no numbers", "janus:0.9", REQUIRED, ["docker"])
    assert failed is False
    assert silent is False


def test_janus_check_reports_a_code_missing_from_the_profile(aiida_profile):
    ok, message = janus_common.janus_check("no-such-janus@localhost")
    assert ok is False
    assert "no-such-janus@localhost" in message


def test_preflight_flags_a_target_without_a_janus_code():
    issues = MlipSinglepointTask().preflight(_target(codes={}))
    assert [issue.code for issue in issues] == ["janus_unavailable"]
    assert issues[0].severity == "error"


def test_preflight_passes_the_target_janus_label_to_the_check(monkeypatch):
    seen = []

    def fake_check(label):
        seen.append(label)
        return True, "janus-core 0.9.1 satisfies"

    monkeypatch.setattr(janus_common, "janus_check", fake_check)
    target = _target(codes={"janus": "janus-scarf@scarf"})

    assert MlipSinglepointTask().preflight(target) == []
    assert seen == ["janus-scarf@scarf"]


def test_preflight_reports_a_failed_check_as_an_error_issue(monkeypatch):
    monkeypatch.setattr(janus_common, "janus_check", lambda label: (False, "janus is too old"))

    issues = MlipSinglepointTask().preflight(TARGET)

    assert [issue.code for issue in issues] == ["janus_unavailable"]
    assert issues[0].message == "janus is too old"
    assert issues[0].severity == "error"


def test_preflight_turns_an_unexpected_exception_into_an_issue(monkeypatch):
    def boom(label):
        raise RuntimeError("docker daemon is down")

    monkeypatch.setattr(janus_common, "janus_check", boom)

    issues = MlipSinglepointTask().preflight(TARGET)

    assert [issue.code for issue in issues] == ["janus_unavailable"]
    assert "docker daemon is down" in issues[0].message
