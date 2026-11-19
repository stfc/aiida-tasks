"""WorkChainTask against a fake two-code WorkChain: scheduler options per role at every namespace
path, strict overrides, mutable defaults, pinned inputs and headline specs. Builds only; nothing
runs."""

from __future__ import annotations

import functools
import warnings
from typing import Any, ClassVar

import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import CalcJob, ProcessState, WorkChain
from stubs import make_registry

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import Model, TaskError
from aiida_tasks.task import BuildContext, Prediction
from aiida_tasks.tasks.workchain import WorkChainTask


class FakeCalc(CalcJob):
    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("parameters", valid_type=orm.Dict)


class InnerChain(WorkChain):
    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.expose_inputs(FakeCalc, namespace="inner")
        spec.expose_inputs(FakeCalc, namespace="other")
        spec.outline(cls.noop)

    def noop(self):
        pass


class TwoCodeChain(WorkChain):
    """Namespaces first (a CalcJob), second.inner and second.other (CalcJobs under a workchain)."""

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("structure", valid_type=orm.StructureData)
        spec.expose_inputs(FakeCalc, namespace="first")
        spec.expose_inputs(InnerChain, namespace="second")
        spec.outline(cls.noop)

    def noop(self):
        pass

    @classmethod
    def get_builder_from_protocol(
        cls,
        code_a,
        code_b=None,
        structure=None,
        protocol=None,
        overrides=None,
        extra_parameters={},  # noqa: B006 - the plugin pitfall under test
    ):
        for key in overrides or {}:
            if key not in ("first", "second"):
                warnings.warn(f"Found unrecognised key in overrides: {key}")
        extra_parameters.setdefault("calls", []).append(1)
        system = {"ecut": 30}
        system.update((overrides or {}).get("first") or {})
        parameters = {"SYSTEM": system, "calls": len(extra_parameters["calls"])}

        builder = cls.get_builder()
        builder.structure = structure
        builder.first.code = code_a
        builder.first.parameters = orm.Dict(parameters)
        if code_b is not None:
            builder.second.inner.code = code_b
            builder.second.other.code = code_b
        builder.second.inner.parameters = orm.Dict(parameters)
        builder.second.other.parameters = orm.Dict(parameters)
        return builder


class FakeInputs(Model):
    wallclock: int | None = None
    threads: int | None = None
    overrides: dict[str, Any] | None = None


class FakeChainTask(WorkChainTask):
    id: ClassVar[str] = "fake.chain.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = "A fake two-code workchain."
    usage: ClassVar[str] = "Test double."
    input_model: ClassVar[type[Model]] = FakeInputs
    targets: ClassVar[tuple[str, ...]] = ("local",)
    code_roles: ClassVar[tuple[str, ...]] = ("a", "b")
    optional_code_roles: ClassVar[tuple[str, ...]] = ("b",)
    output_types: ClassVar[dict[str, str]] = {"output_parameters": "Dict", "energy": "Float"}
    quantities: ClassVar[tuple[str, ...]] = ("calcjobs",)
    units: ClassVar[dict[str, str]] = {"total": "eV", "lowest": "eV", "nothing": "eV"}
    pins: ClassVar[dict[str, Any]] = {"protocol": "fast"}
    options_paths: ClassVar[dict[str, tuple[str, ...]]] = {
        "a": ("first",),
        "b": ("second.inner", "second.other"),
    }
    pinned: ClassVar[dict[str, tuple[str, ...]]] = {
        "first.parameters": ("SYSTEM.ecut",),
        "second.inner.parameters": ("SYSTEM.ecut", "calls"),
    }
    headlines: ClassVar[dict[str, Any]] = {
        "total": "output_parameters.energy",
        "lowest": lambda node: min(node.outputs.output_parameters.get_dict()["levels"]),
        "nothing": "output_parameters.absent",
    }
    shared_extra: ClassVar[dict[str, Any] | None] = None

    @classmethod
    def process_class(cls) -> type:
        return TwoCodeChain

    def validate_inputs(self, inputs, ctx):
        return []

    def predict(self, inputs, ctx):
        return Prediction(quantities={"calcjobs": 3.0})

    def scheduler_overrides(self, inputs, role):
        return {"max_wallclock_seconds": inputs.wallclock} if role == "a" else {}

    def omp_threads(self, inputs, role):
        return inputs.threads if role == "b" else None

    def make_builder(self, inputs, ctx):
        extra = {} if self.shared_extra is None else {"extra_parameters": self.shared_extra}
        return self.protocol_builder(
            TwoCodeChain,
            ctx,
            code_args={"a": "code_a", "b": "code_b"},
            protocol="fast",
            overrides=inputs.overrides,
            **extra,
        )


def _variant(**attrs: Any) -> type[FakeChainTask]:
    return type("Variant", (FakeChainTask,), attrs)


@pytest.fixture
def clean_db(aiida_profile_clean):
    return aiida_profile_clean


@pytest.fixture
def code(clean_db, aiida_localhost):
    return orm.InstalledCode(
        label="fake", computer=aiida_localhost, filepath_executable="/bin/true"
    ).store()


@pytest.fixture
def structure(clean_db):
    return orm.StructureData(cell=[[3, 0, 0], [0, 3, 0], [0, 0, 3]]).store()


def _target() -> TargetConfig:
    return TargetConfig(
        name="local",
        computer="localhost",
        codes={"a": "fake@localhost", "b": "fake@localhost"},
        resources={
            "a": {"num_machines": 1, "queue_name": "qa", "max_wallclock_seconds": 600},
            "b": {"num_machines": 2, "num_mpiprocs_per_machine": 4, "queue_name": "qb"},
        },
    )


def _build(task: WorkChainTask, code, structure, inputs=None, roles=("a", "b")):
    ctx = BuildContext(target=_target(), structure=structure, codes={role: code for role in roles})
    return task.build_inputs(inputs or FakeInputs(), ctx)


def test_protocol_builder_records_the_protocol_and_the_overrides_it_was_given(code, structure):
    overrides = {"first": {"parameters": {"SYSTEM": {"ecut": 30.0}}}}
    ctx = BuildContext(target=_target(), structure=structure, codes={"a": code, "b": code})
    FakeChainTask().build_inputs(FakeInputs(overrides=overrides), ctx)

    assert ctx.provenance["protocol"] == "fast"
    assert ctx.provenance["overrides"] == overrides
    assert ctx.provenance["overrides"] is not overrides


class CleanableChain(TwoCodeChain):
    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("clean_workdir", valid_type=orm.Bool, default=lambda: orm.Bool(False))


class CleanableTask(FakeChainTask):
    @classmethod
    def process_class(cls) -> type:
        return CleanableChain

    def make_builder(self, inputs, ctx):
        return self.protocol_builder(
            CleanableChain,
            ctx,
            code_args={"a": "code_a", "b": "code_b"},
            protocol="fast",
            overrides=inputs.overrides,
        )


@pytest.mark.parametrize("wanted", [True, False])
def test_clean_workdir_comes_from_the_target_when_the_process_has_the_input(
    code, structure, wanted
):
    target = _target().model_copy(update={"clean_workdir": wanted})
    ctx = BuildContext(target=target, structure=structure, codes={"a": code, "b": code})

    builder = CleanableTask().build_inputs(FakeInputs(), ctx)

    assert builder.clean_workdir.value is wanted
    assert ctx.provenance["clean_workdir"] is wanted
    assert CleanableChain.spec().inputs.validate(builder._inputs(prune=True)) is None


def test_a_process_without_clean_workdir_is_left_alone_and_recorded_unsupported(code, structure):
    ctx = BuildContext(target=_target(), structure=structure, codes={"a": code, "b": code})

    builder = FakeChainTask().build_inputs(FakeInputs(), ctx)

    assert "clean_workdir" not in builder
    assert ctx.provenance["clean_workdir"] == "unsupported"


def test_no_task_input_can_set_clean_workdir():
    assert "clean_workdir" not in FakeInputs.model_fields


@pytest.mark.parametrize("recorded", [True, False, "unsupported"])
def test_the_recorded_clean_workdir_is_stamped_on_the_process(tmp_path, recorded):
    from stubs import make_settings

    from aiida_tasks.models import PlanSpec, StepSpec
    from aiida_tasks.plans import PlanRecord
    from aiida_tasks.provenance import TaskRecord, stamps

    spec = PlanSpec(investigation="inv", steps=[StepSpec(task_id="t", version=1)])
    plan = PlanRecord(plan_id="p", investigation="inv", spec=spec.model_dump(mode="json"))
    task_record = TaskRecord("t", 1, "fp", recorded={"clean_workdir": recorded})

    extras = stamps(make_settings(tmp_path), plan, 0, None, None, task_record)

    assert extras["clean_workdir"] == recorded


def test_scheduler_options_reach_every_path_of_every_role(code, structure):
    inputs = FakeInputs(wallclock=1200, threads=3)
    builder = _build(FakeChainTask(), code, structure, inputs)

    first = builder.first.metadata.options
    assert first.queue_name == "qa"
    assert first.max_wallclock_seconds == 1200
    assert first.resources == {"num_machines": 1}
    assert "prepend_text" not in first
    for options in (builder.second.inner.metadata.options, builder.second.other.metadata.options):
        assert options.queue_name == "qb"
        assert options.resources == {"num_machines": 2, "num_mpiprocs_per_machine": 4}
        assert options.prepend_text == "export OMP_NUM_THREADS=3"
        assert "max_wallclock_seconds" not in options


def test_an_unmapped_optional_role_is_left_alone(code, structure):
    builder = _build(FakeChainTask(), code, structure, roles=("a",))

    assert builder.first.metadata.options.queue_name == "qa"
    assert "queue_name" not in builder.second.inner.metadata.options


def test_a_per_step_override_outside_the_whitelist_is_refused(code, structure):
    class Bad(FakeChainTask):
        def scheduler_overrides(self, inputs, role):
            return {"queue_name": "fast"}

    with pytest.raises(ValueError, match="not overridable"):
        _build(Bad(), code, structure)


@pytest.mark.parametrize(
    "path",
    ["nonexistent", "second", "second.inner.parameters", "first.metadata"],
)
def test_an_options_path_the_builder_lacks_is_an_error(code, structure, path):
    task = _variant(options_paths={"a": ("first", path)})()

    with pytest.raises(TaskError) as excinfo:
        _build(task, code, structure)
    (issue,) = excinfo.value.issues
    assert issue.code == "options_path_missing"
    assert path in issue.message


def test_an_unknown_override_is_an_error_every_time(code, structure):
    inputs = FakeInputs(overrides={"frist": {"ecut": 1}})

    for _ in range(2):  # a second identical warning must not slip past Python's registry
        with pytest.raises(TaskError) as excinfo:
            _build(FakeChainTask(), code, structure, inputs)
        (issue,) = excinfo.value.issues
        assert issue.code == "unknown_override"
        assert "frist" in issue.message


def test_a_known_override_is_applied(code, structure):
    builder = _build(
        FakeChainTask(), code, structure, FakeInputs(overrides={"first": {"ecut": 55}})
    )

    assert builder.first.parameters.get_dict()["SYSTEM"]["ecut"] == 55


def test_other_warnings_pass_through(code, structure, monkeypatch):
    original = TwoCodeChain.get_builder_from_protocol.__func__

    @functools.wraps(original)
    def noisy(cls, *args, **kwargs):
        warnings.warn("something unrelated", UserWarning)
        return original(cls, *args, **kwargs)

    monkeypatch.setattr(TwoCodeChain, "get_builder_from_protocol", classmethod(noisy))
    with pytest.warns(UserWarning, match="something unrelated"):
        _build(FakeChainTask(), code, structure)


def test_a_mutable_default_argument_does_not_leak_between_builds(code, structure):
    first = _build(FakeChainTask(), code, structure)
    second = _build(FakeChainTask(), code, structure)

    assert first.first.parameters.get_dict()["calls"] == 1
    assert second.first.parameters.get_dict()["calls"] == 1
    assert TwoCodeChain.get_builder_from_protocol.__func__.__defaults__[-1] == {}


def test_mutable_arguments_the_caller_passes_are_not_mutated(code, structure):
    shared: dict[str, Any] = {"calls": [1, 1]}
    task = _variant(shared_extra=shared)()

    builder = _build(task, code, structure)

    assert builder.first.parameters.get_dict()["calls"] == 3
    assert shared == {"calls": [1, 1]}


def test_pinned_inputs_are_merged_into_the_fingerprinted_pins():
    assert FakeChainTask.pins == {
        "protocol": "fast",
        "pinned_inputs": {
            "first.parameters": ["SYSTEM.ecut"],
            "second.inner.parameters": ["SYSTEM.ecut", "calls"],
        },
    }


def _fingerprint(cls: type[FakeChainTask]) -> str:
    registry = make_registry(cls)
    return registry.fingerprint(registry.list()[0])


def test_the_pinned_keys_are_part_of_the_fingerprint():
    changed = _variant(pinned={"first.parameters": ("calls",)})
    assert _fingerprint(FakeChainTask) == _fingerprint(_variant())
    assert _fingerprint(FakeChainTask) != _fingerprint(changed)


@pytest.mark.parametrize(
    "pinned",
    [
        {"first.parameters": ("SYSTEM.missing",)},
        {"first.parameters": ("SYSTEM.ecut", "SYSTEM.missing")},
        {"second.other.nothing": ("SYSTEM.ecut",)},
        {"second.inner.metadata.options": ("queue_name",)},
    ],
)
def test_a_pinned_key_the_builder_does_not_set_is_an_error(code, structure, pinned):
    with pytest.raises(TaskError) as excinfo:
        _build(_variant(pinned=pinned)(), code, structure)
    assert [i.code for i in excinfo.value.issues] == ["pinned_input_missing"]


def _node(*, energy: float | None = 1.5, levels=(3.0, 1.0, 2.0)):
    node = orm.WorkChainNode().store()
    node.set_process_state(ProcessState.FINISHED)
    node.set_exit_status(0)
    if energy is not None:
        data = {"energy": energy, "levels": list(levels)}
        output = orm.Dict(data).store()
        output.base.links.add_incoming(node, LinkType.RETURN, "output_parameters")
    return node


def test_headlines_read_dotted_outputs_and_callables(clean_db):
    node = _node()
    envelope = FakeChainTask().summarise(node)

    cite = f"fake.chain.v1 [[aiida:{node.uuid}]] (pk={node.pk})"
    assert envelope.headline == {
        "total": {"value": 1.5, "unit": "eV", "cite": cite},
        "lowest": {"value": 1.0, "unit": "eV", "cite": cite},
    }
    assert envelope.flags == {"completed": True}
    assert envelope.status == "finished"
    assert "output_parameters" in envelope.outputs


def test_headline_spec_reads_the_value_of_a_basic_output_node(clean_db):
    node = _node(energy=None)
    energy = orm.Float(-2.5).store()
    energy.base.links.add_incoming(node, LinkType.RETURN, "energy")
    task = _variant(headlines={"total": "energy"}, units={"total": "eV"})()

    assert task.summarise(node).headline["total"]["value"] == -2.5


def test_a_run_without_outputs_has_no_headline(clean_db):
    node = _node(energy=None)
    task = _variant(headlines={"total": "output_parameters.energy"})()

    assert task.summarise(node).headline == {}


def test_every_headline_needs_a_unit():
    with pytest.raises(TypeError, match="unit"):
        _variant(headlines={"mystery": "output_parameters.x"})


def test_envelope_warnings_come_from_the_subclass(clean_db):
    task = _variant(envelope_warnings=lambda self, node: ["energy drifted"])()
    assert task.summarise(_node()).warnings == ["energy drifted"]


def test_envelope_warnings_default_to_none(clean_db):
    assert FakeChainTask().summarise(_node()).warnings == []


def test_classify_and_flags_follow_the_exit_status(clean_db):
    ok = _node()
    failed = _node(energy=None)
    failed.set_exit_status(300)

    assert FakeChainTask().classify(ok) == "finished"
    assert FakeChainTask().classify(failed) == "failed"
    assert FakeChainTask().flags(failed) == {"completed": False}
