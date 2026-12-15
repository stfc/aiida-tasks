"""Profile discovery: computers become targets, codes map onto roles, tasks are enabled."""

from __future__ import annotations

from typing import ClassVar

import pytest
import yaml
from aiida import orm
from aiida.manage.configuration import get_profile
from pydantic import BaseModel, create_model

from aiida_tasks.config import PLACEHOLDER_SHA256, load_settings
from aiida_tasks.discover import (
    discover_profile,
    render_config_yaml,
    render_policy_yaml,
    resolve_profile_name,
)
from aiida_tasks.policy import Policy
from aiida_tasks.registry import Registry
from aiida_tasks.task import Task

_INPUTS = create_model("Inputs", n=(int, 1))


class _StubTask(Task):
    input_model: ClassVar[type[BaseModel]] = _INPUTS
    output_types: ClassVar[dict[str, str]] = {"result": "Int"}
    targets: ClassVar[tuple[str, ...]] = ("local",)
    quantities: ClassVar[tuple[str, ...]] = ("calcjobs",)

    @classmethod
    def process_class(cls):
        raise NotImplementedError

    def validate_inputs(self, inputs, ctx):
        return []

    def predict(self, inputs, ctx):
        raise NotImplementedError

    def build_inputs(self, inputs, ctx):
        raise NotImplementedError

    def classify(self, node):
        return "finished"

    def summarise(self, node):
        raise NotImplementedError

    def flags(self, node):
        return {}


def _task(task_id: str, **attrs) -> type[Task]:
    body = {"id": task_id, "version": 1, "description": "stub", **attrs}
    return type(f"Task_{task_id.replace('.', '_')}", (_StubTask,), body)


class _EntryPoint:
    def __init__(self, cls):
        self.name = cls.id
        self.dist = None
        self._cls = cls

    def load(self):
        return self._cls


def _registry(*classes: type[Task]) -> Registry:
    return Registry(entries=[_EntryPoint(cls) for cls in classes])


ALPHA = _task(
    "t.alpha.v1",
    code_roles=("alpha",),
    role_plugins={"alpha": "eng.*"},
    targets=("local", "remote"),
)
BETA = _task(
    "t.beta.v1", code_roles=("beta", "extra"), optional_code_roles=("extra",),
    role_plugins={"beta": "core.exact"},
)
GAMMA = _task("t.gamma.v1", code_roles=("gamma",))
FREE = _task("t.free.v1")


def _code(label: str, computer, plugin: str | None = None) -> orm.InstalledCode:
    code = orm.InstalledCode(
        label=label,
        computer=computer,
        filepath_executable="/bin/true",
        default_calc_job_plugin=plugin,
    )
    return code.store()


@pytest.fixture
def remote(aiida_computer):
    return aiida_computer(label="remote")


def test_codes_map_by_plugin_glob_exact_match_and_label(aiida_profile_clean, aiida_localhost):
    _code("first", aiida_localhost, "eng.sp")
    _code("second", aiida_localhost, "core.exact")
    _code("gamma", aiida_localhost)
    report = discover_profile(registry=_registry(ALPHA, BETA, GAMMA), load=False)
    assert report.profile == get_profile().name
    assert report.targets == {
        "local": {
            "computer": "localhost",
            "codes": {
                "alpha": "first@localhost",
                "beta": "second@localhost",
                "gamma": "gamma@localhost",
            },
        }
    }
    assert report.unmapped_roles == {"extra": []}


def test_a_plugin_match_beats_a_label_match_and_the_first_label_wins(
    aiida_profile_clean, aiida_localhost
):
    _code("alpha", aiida_localhost, "other.plugin")
    _code("b-code", aiida_localhost, "eng.b")
    _code("a-code", aiida_localhost, "eng.a")
    report = discover_profile(registry=_registry(ALPHA), load=False)
    assert report.targets["local"]["codes"] == {"alpha": "a-code@localhost"}


def test_a_role_declared_with_several_patterns_matches_any_of_them(
    aiida_profile_clean, aiida_localhost
):
    other = _task("t.other.v1", code_roles=("alpha",), role_plugins={"alpha": "second.*"})
    _code("only", aiida_localhost, "second.run")
    report = discover_profile(registry=_registry(ALPHA, other), load=False)
    assert report.targets["local"]["codes"] == {"alpha": "only@localhost"}


def test_a_remote_computer_is_a_target_named_by_its_label(
    aiida_profile_clean, aiida_localhost, remote
):
    _code("r", remote, "eng.sp")
    report = discover_profile(registry=_registry(ALPHA, GAMMA), load=False)
    assert report.targets == {
        "local": {"computer": "localhost", "codes": {}},
        "remote": {"computer": "remote", "codes": {"alpha": "r@remote"}},
    }
    assert set(report.enabled_tasks) == {"t.alpha.v1@1"}
    entry = report.enabled_tasks["t.alpha.v1@1"]
    assert (entry["targets"], entry["default_target"]) == (["remote"], "remote")


def test_local_is_the_default_target_when_it_qualifies(
    aiida_profile_clean, aiida_localhost, remote
):
    _code("l", aiida_localhost, "eng.sp")
    _code("r", remote, "eng.sp")
    report = discover_profile(registry=_registry(ALPHA), load=False)
    entry = report.enabled_tasks["t.alpha.v1@1"]
    assert (entry["targets"], entry["default_target"]) == (["local", "remote"], "local")


def test_localhost_keeps_its_label_when_another_computer_is_named_local(
    aiida_profile_clean, aiida_localhost, aiida_computer
):
    aiida_computer(label="local")
    report = discover_profile(registry=_registry(FREE), load=False)
    assert set(report.targets) == {"localhost"}


def test_the_first_computer_is_the_target_when_nothing_is_mapped_and_no_localhost(
    aiida_profile_clean, aiida_computer
):
    aiida_computer(label="zeta")
    aiida_computer(label="beta")
    report = discover_profile(registry=_registry(ALPHA), load=False)
    assert report.targets == {"beta": {"computer": "beta", "codes": {}}}


def test_a_profile_with_no_computers_has_no_targets(aiida_profile_clean):
    report = discover_profile(registry=_registry(FREE), load=False)
    assert report.targets == {}
    assert set(report.excluded_tasks) == {"t.free.v1@1"}


def test_enabled_and_excluded_tasks_say_why(aiida_profile_clean, aiida_localhost):
    _code("second", aiida_localhost, "core.exact")
    report = discover_profile(registry=_registry(ALPHA, BETA, GAMMA, FREE), load=False)
    assert set(report.enabled_tasks) == {"t.beta.v1@1", "t.free.v1@1"}
    assert report.excluded_tasks["t.alpha.v1@1"] == "target 'local' lacks code role(s) ['alpha']"
    assert report.excluded_tasks["t.gamma.v1@1"] == "target 'local' lacks code role(s) ['gamma']"
    assert report.unmapped_roles == {"alpha": ["eng.*"], "extra": [], "gamma": []}


def test_a_task_whose_targets_were_not_discovered_is_excluded(aiida_profile_clean, aiida_localhost):
    elsewhere = _task("t.elsewhere.v1", targets=("scarf",))
    report = discover_profile(registry=_registry(elsewhere), load=False)
    assert "scarf" in report.excluded_tasks["t.elsewhere.v1@1"]


def test_default_limits_and_allowlists(aiida_profile_clean, aiida_localhost):
    _code("alpha", aiida_localhost)
    with_codes = _task(
        "t.codes.v1",
        code_roles=("alpha",),
        quantities=("calcjobs", "natoms"),
        allowlisted_fields={"model": "model"},
    )
    no_calcjobs = _task("t.nocalc.v1", quantities=("natoms",))
    report = discover_profile(registry=_registry(with_codes, FREE, no_calcjobs), load=False)
    enabled = report.enabled_tasks
    assert enabled["t.codes.v1@1"]["limits"] == {"calcjobs": 1}
    assert enabled["t.codes.v1@1"]["allow"] == {"model": []}
    assert enabled["t.free.v1@1"]["limits"] == {"calcjobs": 0}
    assert enabled["t.nocalc.v1@1"]["limits"] == {}


def test_a_task_in_the_packaged_example_policy_reuses_its_limits(
    aiida_profile_clean, aiida_localhost
):
    _code("janus", aiida_localhost)
    md = _task(
        "mlip.md.v1",
        code_roles=("janus",),
        quantities=("natoms", "steps", "calcjobs"),
        allowlisted_fields={"model": "model"},
    )
    report = discover_profile(registry=_registry(md), load=False)
    assert report.enabled_tasks["mlip.md.v1@1"] == {
        "targets": ["local"],
        "default_target": "local",
        "limits": {"natoms": 200, "steps": 100000, "calcjobs": 1},
        "allow": {"model": ["mace-mp-0-medium"]},
    }


def test_skipped_tasks_are_reported_and_left_out_of_the_policy(
    aiida_profile_clean, aiida_localhost
):
    missing = _task("t.missing.v1", is_available=classmethod(lambda cls: False))
    registry = _registry(FREE, missing)
    report = discover_profile(registry=registry, load=False)
    assert list(report.skipped_tasks) == ["t.missing.v1"]
    assert "t.missing.v1@1" not in render_policy_yaml(report)
    assert set(report.enabled_tasks) == {"t.free.v1@1"}


def test_discovery_is_deterministic(aiida_profile_clean, aiida_localhost, remote):
    _code("z", aiida_localhost, "eng.z")
    _code("a", aiida_localhost, "eng.a")
    _code("r", remote, "eng.r")
    registry = _registry(ALPHA, FREE)
    first = discover_profile(registry=registry, load=False)
    assert first.summary() == discover_profile(registry=registry, load=False).summary()


def test_rendered_files_load_and_agree_with_the_tasks(
    aiida_profile_clean, aiida_localhost, remote, tmp_path
):
    _code("alpha", aiida_localhost)
    _code("r", remote, "eng.sp")
    registry = _registry(ALPHA, BETA, GAMMA, FREE)
    report = discover_profile(registry=registry, load=False)
    (tmp_path / "config.yaml").write_text(render_config_yaml(report, tmp_path))
    (tmp_path / "policy.yaml").write_text(render_policy_yaml(report))

    settings = load_settings(tmp_path / "config.yaml")
    assert settings.profile == report.profile
    assert settings.approver_token_sha256 == PLACEHOLDER_SHA256
    assert settings.plan_db == tmp_path / "plans.sqlite"
    assert settings.policy_path == tmp_path / "policy.yaml"
    assert settings.agent_token_file == tmp_path / "agent.token"
    assert set(settings.targets) == {"local", "remote"}
    assert settings.targets["remote"].codes == {"alpha": "r@remote"}
    policy = Policy.load(settings.policy_path)
    assert policy.problems(registry) == []
    policy.check_targets(settings.targets)


def test_rendered_policy_of_the_real_tasks_has_no_problems(
    aiida_profile_clean, aiida_localhost, tmp_path
):
    registry = Registry()
    for label, plugin in (
        ("janus", "mlip.md"),
        ("f", "feff.feff"),
        ("python", None),
        ("pwx", "quantumespresso.pw"),
        ("sh", "core.shell"),
    ):
        _code(label, aiida_localhost, plugin)
    report = discover_profile(registry=registry, load=False)
    assert report.targets["local"]["codes"] == {
        "janus": "janus@localhost",
        "feff": "f@localhost",
        "python": "python@localhost",
        "pw": "pwx@localhost",
        "script": "sh@localhost",
    }
    assert report.unmapped_roles == {}
    assert {"mlip.md.v1@1", "dft.scf.v1@1", "exafs.ensemble.v1@1", "script.shell.v1@1"} <= set(
        report.enabled_tasks
    )
    (tmp_path / "config.yaml").write_text(render_config_yaml(report, tmp_path))
    (tmp_path / "policy.yaml").write_text(render_policy_yaml(report))
    settings = load_settings(tmp_path / "config.yaml")
    policy = Policy.load(settings.policy_path)
    assert policy.problems(registry) == []
    policy.check_targets(settings.targets)
    assert yaml.safe_load((tmp_path / "policy.yaml").read_text())["tasks"] == report.enabled_tasks


def test_rendered_files_of_an_empty_profile_still_load(aiida_profile_clean, tmp_path):
    registry = _registry(FREE)
    report = discover_profile(registry=registry, load=False)
    (tmp_path / "config.yaml").write_text(render_config_yaml(report, tmp_path))
    (tmp_path / "policy.yaml").write_text(render_policy_yaml(report))
    assert load_settings(tmp_path / "config.yaml").targets == {}
    assert Policy.load(tmp_path / "policy.yaml").tasks == {}


def test_load_uses_the_named_or_the_default_profile(aiida_profile_clean, aiida_localhost):
    name = get_profile().name
    registry = _registry(FREE)
    assert discover_profile(name, registry=registry).profile == name
    assert discover_profile(None, registry=registry).profile == name
    assert discover_profile("", registry=registry).profile == name


def test_an_unknown_profile_is_a_value_error(aiida_profile_clean):
    with pytest.raises(ValueError, match="cannot load AiiDA profile 'no-such-profile'"):
        discover_profile("no-such-profile", registry=_registry(FREE))


def test_resolve_profile_name_prefers_the_argument(aiida_profile_clean):
    assert resolve_profile_name("given") == "given"
    assert resolve_profile_name(None) == get_profile().name


def test_target_map_maps_custom_computers_to_declared_task_targets(
    aiida_profile_clean, aiida_localhost, aiida_computer
):
    cluster = aiida_computer(label="cluster1")
    _code("eng-code", cluster, "eng.sp")
    report = discover_profile(
        registry=_registry(ALPHA), target_map={"remote": "cluster1"}, load=False
    )
    assert report.targets == {
        "local": {"computer": "localhost", "codes": {}},
        "remote": {"computer": "cluster1", "codes": {"alpha": "eng-code@cluster1"}},
    }
    assert report.enabled_tasks["t.alpha.v1@1"]["targets"] == ["remote"]
    assert report.enabled_tasks["t.alpha.v1@1"]["default_target"] == "remote"


def test_target_map_to_local_does_not_collide_with_localhost(
    aiida_profile_clean, aiida_localhost, aiida_computer
):
    box = aiida_computer(label="mybox")
    _code("eng-code", box, "eng.sp")
    report = discover_profile(
        registry=_registry(ALPHA), target_map={"local": "mybox"}, load=False
    )
    assert report.targets["local"] == {"computer": "mybox", "codes": {"alpha": "eng-code@mybox"}}
    assert report.targets["localhost"] == {"computer": "localhost", "codes": {}}
    assert report.enabled_tasks["t.alpha.v1@1"]["targets"] == ["local"]


def test_target_map_rejects_an_unknown_computer(aiida_profile_clean, aiida_localhost):
    with pytest.raises(ValueError, match="unknown computer 'ghost'"):
        discover_profile(registry=_registry(ALPHA), target_map={"remote": "ghost"}, load=False)


def test_tasks_dir_manifests_participate_in_discovery_and_rendered_config(
    aiida_profile_clean, aiida_computer, tmp_path
):
    from aiida_tasks.registry import PACKAGED_MANIFESTS_DIR

    tasks_dir = tmp_path / "manifests"
    tasks_dir.mkdir()
    data = yaml.safe_load((PACKAGED_MANIFESTS_DIR / "dft_scf.yaml").read_text(encoding="utf-8"))
    data["id"] = "custom.scf.v1"
    data["targets"] = ["cluster1"]
    (tasks_dir / "custom.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")

    cluster = aiida_computer(label="cluster1")
    _code("pwx", cluster, "quantumespresso.pw")
    report = discover_profile(tasks_dir=tasks_dir, load=False)
    assert "custom.scf.v1@1" in report.enabled_tasks
    assert report.enabled_tasks["custom.scf.v1@1"]["targets"] == ["cluster1"]

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(render_config_yaml(report, tmp_path))
    assert load_settings(cfg_path).tasks_dir == tasks_dir


def test_resolve_profile_name_needs_a_default(aiida_profile_clean, monkeypatch):
    from aiida.manage import configuration

    config = configuration.get_config()
    monkeypatch.setattr(type(config), "default_profile_name", property(lambda self: None))
    with pytest.raises(ValueError, match="no default profile"):
        resolve_profile_name(None)
