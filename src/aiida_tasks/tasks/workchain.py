"""Base class for tasks that run an AiiDA WorkChain (or one CalcJob) through its `ProcessBuilder`.

A subclass implements `make_builder` (the plugin-specific part) and declares, as data:

- `options_paths`: where each code role's scheduler options go in the builder.
- `pinned`: inputs the built builder must set explicitly (and which are fingerprinted).
- `headlines`: how the envelope's headline values are read from the outputs.

The base applies the operator's scheduler options for every role at every path, refuses a builder
that lacks one of those paths (some plugins silently ignore the options they are given), checks the
pinned inputs, and builds the envelope. It guards the protocol-builder call against two plugin
pitfalls: unknown override keys (a warning the plugin then ignores) and mutable default arguments
that the plugin mutates.
"""

from __future__ import annotations

import copy
import inspect
import warnings
from abc import abstractmethod
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from typing import Any, ClassVar

from aiida import orm
from pydantic import BaseModel

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import Envelope, Issue, StepOutcome, StepRef, TaskError
from aiida_tasks.status import derive_status
from aiida_tasks.targets import metadata_options
from aiida_tasks.task import BuildContext, PredictedStructure, StepContext, Task

#: A dotted lookup into the outputs ("output_parameters.energy": output port, then keys of its
#: Dict) or a callable node -> value for derived values. None means "not available" and omits the
#: headline, so a callable must return None, not raise, for a run that has no results.
HeadlineSpec = str | Callable[[Any], Any]

#: Plugins report an unrecognised override key as a plain `UserWarning` naming the overrides.
_OVERRIDE_WARNING = "override"


class WorkChainTask(Task):
    """A task over one WorkChain or CalcJob class. See the module docstring.

    Subclasses must also set the `Task` declarations and implement `process_class`,
    `validate_inputs`, `predict` and `make_builder`. `classify`, `flags` and `summarise` have
    defaults for a workchain that finishes OK or fails.
    """

    #: role -> dotted builder paths of the namespaces that own a `metadata.options`. The options
    #: go to `<path>.metadata.options` (path "" is the builder itself). A role whose code is not
    #: in `BuildContext.codes` (an unmapped optional role) is skipped.
    options_paths: ClassVar[dict[str, tuple[str, ...]]] = {}
    #: dotted builder path of a Dict-like input -> dotted keys inside it that must be set, for
    #: example {"pw.parameters": ("CONTROL.etot_conv_thr",)}. Merged into `pins` as `pinned_inputs`,
    #: so the key names are fingerprinted.
    pinned: ClassVar[dict[str, tuple[str, ...]]] = {}
    #: headline name -> spec. Every name needs a unit in `Task.units`.
    headlines: ClassVar[dict[str, HeadlineSpec]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.pinned:
            cls.pins = {
                **cls.pins,
                "pinned_inputs": {path: list(keys) for path, keys in cls.pinned.items()},
            }
        unitless = sorted(set(cls.headlines) - set(cls.units))
        if unitless:
            raise TypeError(f"{cls.__name__}: headlines without a unit in `units`: {unitless}")

    # ---- the plugin-specific part ------------------------------------------------------

    @abstractmethod
    def make_builder(self, inputs: BaseModel, ctx: BuildContext) -> Any:
        """The unstored `ProcessBuilder`, without the scheduler options (the base applies them).
        Use `protocol_builder` for a plugin with `get_builder_from_protocol`, else assemble it."""

    def scheduler_overrides(self, inputs: BaseModel, role: str) -> dict[str, Any]:
        """Per-step overrides of `role`'s scheduler options: keys of `targets.OVERRIDABLE`, None
        values ignored. Default: none."""
        return {}

    def omp_threads(self, inputs: BaseModel, role: str) -> int | None:
        """OpenMP threads per rank for `role` (becomes OMP_NUM_THREADS). Default: not set."""
        return None

    def scheduler_options(
        self, inputs: BaseModel, target: TargetConfig
    ) -> dict[str, dict[str, Any]]:
        """The options `build_inputs` applies, per role of `options_paths` mapped on `target`."""
        return {
            role: metadata_options(
                target,
                role,
                omp_threads=self.omp_threads(inputs, role),
                **self.scheduler_overrides(inputs, role),
            )
            for role in self.options_paths
            if role in target.codes
        }

    def require_structure(self, ctx: BuildContext) -> Any:
        if ctx.structure is None:
            raise ValueError(f"{self.id} needs the stored structure in ctx.structure")
        return ctx.structure

    # ---- the structure input -----------------------------------------------------------

    def structure_prediction(
        self, inputs: BaseModel, ctx: StepContext
    ) -> PredictedStructure | None:
        """The structure the step runs on: the derived upstream prediction for a chained
        structure, else the resolved one. None when it cannot be known yet."""
        if self.structure_field is None:
            return None
        ref = getattr(inputs, self.structure_field)
        if isinstance(ref, StepRef):
            upstream = ctx.upstream.get(ref.step)
            if upstream is None or upstream.structure is None:
                return None
            return self.derive_prediction(upstream.structure, inputs)
        if ctx.structure is None:
            return None
        atoms = ctx.structure.atoms
        cell = [[float(x) for x in row] for row in atoms.cell[:]]
        return PredictedStructure(
            natoms=len(atoms), cell=cell, symbols=atoms.get_chemical_symbols()
        )

    def structure_source_issues(self, inputs: BaseModel, ctx: StepContext) -> list[Issue]:
        """`upstream_structure_missing` for a step reference whose producer predicts no
        structure, `structure_unresolved` for a source that did not resolve."""
        if self.structure_field is None:
            return []
        ref = getattr(inputs, self.structure_field)
        if isinstance(ref, StepRef):
            upstream = ctx.upstream.get(ref.step)
            if upstream is None or upstream.structure is None:
                return [
                    Issue(
                        code="upstream_structure_missing",
                        message=f"step {ref.step} does not predict a structure",
                        field=self.structure_field,
                        hint="Reference an earlier step that outputs a StructureData.",
                    )
                ]
            return []
        if ctx.structure is None:
            return [
                Issue(
                    code="structure_unresolved",
                    message="The structure could not be resolved.",
                    field=self.structure_field,
                    hint="Give a valid mp_id, cif or uuid source.",
                )
            ]
        return []

    def protocol_builder(
        self,
        process_class: type,
        ctx: BuildContext,
        *,
        code_args: Mapping[str, str],
        structure_arg: str | None = "structure",
        protocol: str | None = None,
        overrides: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """`process_class.get_builder_from_protocol(...)` with the step's codes and structure.

        `code_args` maps a code role to the keyword the plugin takes it by ({"pw": "code"}); a
        role missing from `ctx.codes` (unmapped optional role) is not passed. `structure_arg` is
        the keyword for `ctx.structure` (None: the plugin takes none). Containers in `overrides`
        and `kwargs`, and mutable defaults of arguments left out, are copied so the plugin cannot
        mutate state shared between builds. The protocol and the overrides as given are recorded
        in `ctx.provenance`.

        Raises:
            TaskError: `unknown_override`, when the plugin warns about an unrecognised override.
            ValueError: The plugin rejected its inputs; the caller may translate it.
        """
        call: dict[str, Any] = {key: _copy_containers(value) for key, value in kwargs.items()}
        for role, argument in code_args.items():
            if role in ctx.codes:
                call[argument] = ctx.codes[role]
        if structure_arg is not None:
            call[structure_arg] = self.require_structure(ctx)
        call["protocol"] = protocol
        call["overrides"] = None if overrides is None else _copy_containers(dict(overrides))
        recorded = None if overrides is None else _copy_containers(dict(overrides))
        ctx.record(protocol=protocol, overrides=recorded)
        factory = process_class.get_builder_from_protocol
        for name, default in _mutable_defaults(factory).items():
            call.setdefault(name, default)
        with strict_overrides(self.id):
            return factory(**call)

    # ---- the Task build path -----------------------------------------------------------

    def build_inputs(self, inputs: BaseModel, ctx: BuildContext) -> Any:
        builder = self.make_builder(inputs, ctx)
        check_pinned(self.id, builder, self.pinned)
        apply_clean_workdir(self.process_class(), builder, ctx)
        resolved = self.scheduler_options(inputs, ctx.target)
        for role, paths in self.options_paths.items():
            if role not in ctx.codes:
                continue
            options = resolved[role]
            for path in paths:
                owner = _options_namespace(builder, path)
                if owner is None:
                    raise TaskError([self._options_path_missing(role, path)])
                owner.update(options)
        return builder

    def _options_path_missing(self, role: str, path: str) -> Issue:
        where = f"{path}.metadata.options" if path else "metadata.options"
        return Issue(
            code="options_path_missing",
            message=(
                f"{self.id}: the builder has no `{where}` namespace for role {role!r}, so its "
                "scheduler options would be ignored"
            ),
            hint="fix `options_paths` in the task: each path must name a CalcJob namespace",
        )

    # ---- results -----------------------------------------------------------------------

    def classify(self, node: Any) -> StepOutcome:
        return "finished" if node.is_finished_ok else "failed"

    def flags(self, node: Any) -> dict[str, bool | None]:
        if not node.is_terminated:
            return {"completed": None}
        return {"completed": node.is_finished_ok}

    def envelope_extra(self, node: Any) -> dict[str, Any]:
        """Task-specific `Envelope.extra`. Default: none."""
        return {}

    def envelope_warnings(self, node: Any) -> list[str]:
        """Task-specific `Envelope.warnings`. Default: none."""
        return []

    def summarise(self, node: Any) -> Envelope:
        cite = citation(self.id, node)
        headline: dict[str, dict[str, Any]] = {}
        for name, spec in self.headlines.items():
            value = spec(node) if callable(spec) else _output_value(node, spec)
            if value is not None:
                headline[name] = {"value": value, "unit": self.units[name], "cite": cite}

        exit_code = node.exit_status
        return Envelope(
            task_id=self.id,
            task_version=self.version,
            uuid=node.uuid,
            pk=node.pk,
            status=derive_status(node),
            exit={
                "code": exit_code,
                "message": _exit_message(self.process_class(), exit_code, node.exit_message),
            },
            headline=headline,
            flags=self.flags(node),
            outputs={
                link.link_label: link.node.uuid
                for link in node.base.links.get_outgoing().all()
                if link.link_label in self.output_types
            },
            warnings=self.envelope_warnings(node),
            extra=self.envelope_extra(node),
        )


def apply_clean_workdir(process_class: type, builder: Any, ctx: BuildContext) -> None:
    """Set the builder's `clean_workdir` input from the target config, when the process has that
    input, and record the value in `ctx.provenance`. A process without it records "unsupported" and
    its builder is left alone. Only the operator's target config decides: no task input can."""
    if "clean_workdir" in process_class.spec().inputs:
        builder.clean_workdir = orm.Bool(ctx.target.clean_workdir)
        ctx.record(clean_workdir=ctx.target.clean_workdir)
    else:
        ctx.record(clean_workdir="unsupported")


def citation(task_id: str, node: Any) -> str:
    """The `cite` string of a headline value: the task, the node's UUID as a `[[aiida:...]]`
    reference and its pk."""
    return f"{task_id} [[aiida:{node.uuid}]] (pk={node.pk})"


@contextmanager
def strict_overrides(task_id: str) -> Iterator[None]:
    """Turn the plugin's warnings about unrecognised override keys into a `TaskError`.

    Other warnings raised inside are passed on unchanged. Warnings are recorded with the "always"
    filter, so a repeated warning is not swallowed by Python's once-per-location registry.

    Raises:
        TaskError: `unknown_override`, one issue per warning.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    problems: list[str] = []
    for item in caught:
        if issubclass(item.category, UserWarning) and _OVERRIDE_WARNING in str(item.message):
            problems.append(str(item.message))
        else:
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    if problems:
        raise TaskError(
            [
                Issue(
                    code="unknown_override",
                    message=f"{task_id}: {message}",
                    hint="remove the override or correct its spelling; the plugin ignores it",
                )
                for message in problems
            ]
        )


def check_pinned(task_id: str, builder: Any, pinned: Mapping[str, tuple[str, ...]]) -> None:
    """Raise `pinned_input_missing` unless every pinned key is set in the built `builder`.

    Raises:
        TaskError: One issue per Dict-like input that lacks pinned keys.
    """
    issues = []
    for path, keys in pinned.items():
        values = _dict_at(builder, path)
        missing = [key for key in keys if values is None or not _has_key(values, key)]
        if missing:
            issues.append(
                Issue(
                    code="pinned_input_missing",
                    message=(
                        f"{task_id}: `{path}` does not set {missing}; these values must be explicit"
                    ),
                    hint="the plugin's protocol no longer provides them; review the pins",
                )
            )
    if issues:
        raise TaskError(issues)


def _resolve(root: Any, path: str) -> Any:
    """The value at dotted `path` below `root`, or None when any step is missing."""
    node = root
    for part in filter(None, path.split(".")):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


def _options_namespace(builder: Any, path: str) -> Any:
    """The `metadata.options` namespace of the builder namespace at `path`, or None."""
    options = _resolve(builder, f"{path}.metadata.options" if path else "metadata.options")
    return options if isinstance(options, MutableMapping) else None


def _dict_at(builder: Any, path: str) -> Mapping[str, Any] | None:
    value = _resolve(builder, path)
    if isinstance(value, orm.Dict):
        return value.get_dict()
    return value if isinstance(value, Mapping) else None


def _has_key(values: Mapping[str, Any], dotted: str) -> bool:
    return _resolve(values, dotted) is not None


def _output_value(node: Any, dotted: str) -> Any:
    port, *keys = dotted.split(".")
    if port not in node.outputs:
        return None
    value = node.outputs[port]
    if keys and isinstance(value, orm.Dict):
        value = value.get_dict()
    value = _resolve(value, ".".join(keys)) if keys else value
    if isinstance(value, orm.Dict):
        return value.get_dict()
    return value.value if isinstance(value, orm.BaseType) else value


def _exit_message(process: type, code: int | None, fallback: str | None) -> str | None:
    if code is None:
        return fallback
    for exit_code in process.spec().exit_codes.values():
        if exit_code.status == code and "{" not in exit_code.message:
            return exit_code.message
    return fallback


def _copy_containers(value: Any) -> Any:
    """Copy plain dicts, lists, tuples and sets recursively; leave every other value (AiiDA nodes
    cannot be deep-copied) shared."""
    kind = type(value)
    if kind is dict:
        return {key: _copy_containers(item) for key, item in value.items()}
    if kind in (list, tuple, set):
        return kind(_copy_containers(item) for item in value)
    return value


def _mutable_defaults(function: Callable[..., Any]) -> dict[str, Any]:
    """Fresh copies of the mutable default arguments of `function`."""
    return {
        name: copy.deepcopy(parameter.default)
        for name, parameter in inspect.signature(function).parameters.items()
        if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
        and isinstance(parameter.default, dict | list | set)
    }
