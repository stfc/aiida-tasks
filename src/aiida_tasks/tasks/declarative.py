"""Declarative tasks: a YAML manifest compiled into a `WorkChainTask` subclass.

A manifest (`TaskManifest`) declares what a task over one AiiDA process is: identity, targets, code
roles, inputs, pins, headlines, usage. The compiler derives what the process already knows (the
output types and the namespaces that own each code role's `metadata.options`) from its
`Process.spec()`, builds the strict input model, and returns a task class. Anything a manifest
cannot say goes in an optional hook module (`hook: dotted.module`), whose module-level functions
are looked up when called. Every one is optional and takes the task first:

- `preflight(task, target) -> list[Issue]`
- `validate_inputs(task, inputs, ctx) -> list[Issue]`, called after the structure source checks
- `predict(task, inputs, ctx) -> Prediction`
- `pre_build(task, inputs, ctx) -> None`, called first in `make_builder`; raises `TaskError`
- `overrides(task, inputs, ctx) -> dict | None` and `protocol_kwargs(task, inputs, ctx) -> dict`,
  the protocol builder's `overrides` and extra keyword arguments
- `make_builder(task, inputs, ctx) -> builder`, replacing the default build
- `classify(task, node) -> StepOutcome`, `flags(task, node) -> dict`,
  `envelope_extra(task, node) -> dict` and `envelope_warnings(task, node) -> list[str]`

`Registry` loads packaged manifests (`manifests/*.yaml`) and the operator's `tasks_dir`, through
`manifest_entries`.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar, Literal

import yaml
from aiida import orm
from aiida.plugins import CalculationFactory, WorkflowFactory
from plumpy.ports import PortNamespace
from pydantic import Field, create_model, model_validator

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import (
    Issue,
    Model,
    NodeRef,
    StepOutcome,
    StepRef,
    StructureInput,
    TaskError,
)
from aiida_tasks.registry import PACKAGED_MANIFESTS_DIR, Skipped, entry_point_available
from aiida_tasks.targets import OVERRIDABLE
from aiida_tasks.task import BuildContext, Prediction, StepContext
from aiida_tasks.tasks.workchain import WorkChainTask

__all__ = [
    "PACKAGED_MANIFESTS_DIR",
    "DeclarativeWorkChainTask",
    "TaskManifest",
    "compile_manifest",
    "load_declarative_task",
    "manifest_entries",
    "read_manifest",
]

ENTRY_POINT_GROUPS = {"workflow": "aiida.workflows", "calculation": "aiida.calculations"}
_FACTORIES = {"workflow": WorkflowFactory, "calculation": CalculationFactory}
_TYPES: dict[str, type] = {"int": int, "float": float, "str": str, "bool": bool}
_DEFAULT_STRUCTURE_DESCRIPTION = (
    "Structure to compute: {mp_id}, {cif: text}, {uuid} of a StructureData, or "
    "{step, output} of an earlier step that outputs a StructureData."
)
_SUPERCELL_DESCRIPTION = "Repeats of the cell along its three vectors."


# ---- the manifest schema ---------------------------------------------------------------------


class CodeRoleSpec(Model):
    """`arg` is the keyword the protocol builder takes the role's code by (a direct builder: the
    port name). `options_path` names the builder namespaces that own the role's scheduler options;
    unset, it is derived from the process spec. `plugin` is the calcjob plugin the role's code
    runs."""

    arg: str
    options_path: list[str] | None = None
    plugin: str | None = None


class SchedulerOverrideSpec(Model):
    role: str
    option: str


class InputFieldSpec(Model):
    """One scalar input. At most one of `port`, `dict_port`, `scheduler_override` and
    `omp_threads_role` says where it goes; with none, only hooks read it. A `port` is a builder port
    (dotted for a nested namespace) the value is set on; `dict_port` collects every non-None field
    that names it into one `orm.Dict` port."""

    type: Literal["int", "float", "str", "bool"]
    optional: bool = False
    default: Any = None
    ge: int | float | None = None
    gt: int | float | None = None
    le: int | float | None = None
    lt: int | float | None = None
    choices: list[str | int | float] | None = None
    description: str = ""
    scheduler_override: SchedulerOverrideSpec | None = None
    omp_threads_role: str | None = None
    port: str | None = None
    dict_port: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> InputFieldSpec:
        bounds = [name for name in ("ge", "gt", "le", "lt") if getattr(self, name) is not None]
        if bounds and (self.type not in ("int", "float") or self.choices is not None):
            raise ValueError(f"bounds {bounds} need a numeric type without choices")
        if self.choices is not None and not self.choices:
            raise ValueError("choices must not be empty")
        routes = [
            name
            for name in ("port", "dict_port", "scheduler_override", "omp_threads_role")
            if getattr(self, name) is not None
        ]
        if len(routes) > 1:
            raise ValueError(
                f"at most one of port, dict_port, scheduler_override, omp_threads_role: {routes}"
            )
        return self


class HeadlineManifestSpec(Model):
    path: str
    unit: str


class TaskManifest(Model):
    id: str
    version: int = Field(ge=1)
    description: str
    process: str
    process_group: Literal["workflow", "calculation"] = "workflow"
    builder: Literal["protocol", "direct"] = "protocol"
    protocol: str | None = None
    targets: list[str] = Field(min_length=1)
    code_roles: dict[str, CodeRoleSpec] = Field(default_factory=dict)
    optional_code_roles: list[str] = Field(default_factory=list)
    structure_field: str | None = None
    structure_description: str = _DEFAULT_STRUCTURE_DESCRIPTION
    supercell_field: str | None = None
    ref_fields: dict[str, str] = Field(default_factory=dict)
    ref_descriptions: dict[str, str] = Field(default_factory=dict)
    allowlisted_fields: dict[str, str] = Field(default_factory=dict)
    inputs: dict[str, InputFieldSpec] = Field(default_factory=dict)
    output_types: dict[str, str] | None = None
    pins: dict[str, Any] = Field(default_factory=dict)
    pinned: dict[str, list[str]] = Field(default_factory=dict)
    quantities: list[str] = Field(default_factory=lambda: ["calcjobs"])
    calcjobs_default: float = 1.0
    partial_exit_codes: list[int] = Field(default_factory=list)
    headlines: dict[str, HeadlineManifestSpec] = Field(default_factory=dict)
    hook: str | None = None
    usage: str = ""
    examples: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> TaskManifest:
        problems: list[str] = []
        if self.builder == "protocol" and self.protocol is None:
            problems.append("a protocol builder needs `protocol`")
        if self.builder == "direct" and self.protocol is not None:
            problems.append("a direct builder takes no `protocol`")
        unknown = sorted(set(self.optional_code_roles) - set(self.code_roles))
        if unknown:
            problems.append(f"optional_code_roles {unknown} are not in code_roles")
        if "calcjobs" not in self.quantities:
            problems.append("quantities must contain 'calcjobs'")
        unknown = sorted(set(self.ref_descriptions) - set(self.ref_fields))
        if unknown:
            problems.append(f"ref_descriptions {unknown} are not in ref_fields")
        names = [
            *([self.structure_field] if self.structure_field else []),
            *([self.supercell_field] if self.supercell_field else []),
            *self.ref_fields,
            *self.inputs,
        ]
        if len(names) != len(set(names)):
            problems.append("structure_field, supercell_field, ref_fields and inputs share a name")
        unknown = sorted(set(self.allowlisted_fields) - set(names))
        if unknown:
            problems.append(f"allowlisted_fields {unknown} are not input fields")
        for name, spec in self.inputs.items():
            if self.builder == "protocol" and (spec.port or spec.dict_port):
                problems.append(f"input {name!r}: a protocol builder has no `port` or `dict_port`")
            roles = [
                (spec.scheduler_override.role if spec.scheduler_override else None),
                spec.omp_threads_role,
            ]
            for role in roles:
                if role is not None and role not in self.code_roles:
                    problems.append(f"input {name!r}: role {role!r} is not in code_roles")
            if spec.scheduler_override and spec.scheduler_override.option not in OVERRIDABLE:
                problems.append(
                    f"input {name!r}: option {spec.scheduler_override.option!r} is not one of "
                    f"{list(OVERRIDABLE)}"
                )
        if problems:
            raise ValueError("; ".join(problems))
        return self


# ---- deriving from the process spec ----------------------------------------------------------


def _classes(valid_type: Any) -> tuple[type, ...]:
    candidates = valid_type if isinstance(valid_type, tuple | list) else (valid_type,)
    return tuple(c for c in candidates if isinstance(c, type) and c is not type(None))


def _primary_type_name(valid_type: Any) -> str | None:
    """The class name of a port's `valid_type` (the first class of a tuple), None when typeless."""
    found = _classes(valid_type)
    return found[0].__name__ if found else None


def derive_output_types(process_class: type) -> dict[str, str]:
    """Output port -> type class name, for every typed port of the spec. A static nested namespace
    is flattened as `namespace__port`; a dynamic one is left to the manifest's `output_types`."""
    derived: dict[str, str] = {}

    def walk(namespace: Any, prefix: str) -> None:
        for name, port in namespace.items():
            if isinstance(port, PortNamespace):
                if not port.dynamic:
                    walk(port, f"{prefix}{name}__")
                continue
            type_name = _primary_type_name(port.valid_type)
            if type_name is not None:
                derived[f"{prefix}{name}"] = type_name

    walk(process_class.spec().outputs, "")
    return derived


def _accepts_code(port: Any) -> bool:
    return not isinstance(port, PortNamespace) and any(
        issubclass(candidate, orm.AbstractCode) for candidate in _classes(port.valid_type)
    )


def _option_owners(namespace: Any, parts: tuple[str, ...] = ()) -> Iterable[tuple[str, Any]]:
    """Every (dotted path, namespace) whose `metadata` has an `options` namespace."""
    metadata = namespace["metadata"] if "metadata" in namespace else None
    if isinstance(metadata, PortNamespace) and "options" in metadata:
        yield ".".join(parts), namespace
    for name, port in namespace.items():
        if isinstance(port, PortNamespace) and name != "metadata":
            yield from _option_owners(port, (*parts, name))


def derive_options_paths(
    process_class: type, code_roles: dict[str, CodeRoleSpec]
) -> dict[str, tuple[str, ...]]:
    """Role -> builder namespaces that own its `metadata.options`.

    A role's explicit `options_path` wins. Otherwise the namespace must own a `metadata.options`
    and a code port named by the role's `arg`, by the role, or `code` when that is its only code
    port.

    Raises:
        ValueError: No namespace, or more than one, matches a role; name `options_path` for it.
    """
    owners = list(_option_owners(process_class.spec().inputs))
    paths: dict[str, tuple[str, ...]] = {}
    for role, spec in code_roles.items():
        if spec.options_path is not None:
            paths[role] = tuple(spec.options_path)
            continue
        matches = []
        for path, namespace in owners:
            ports = [name for name, port in namespace.items() if _accepts_code(port)]
            if spec.arg in ports or role in ports or ports == ["code"]:
                matches.append(path)
        if not matches:
            raise ValueError(
                f"role {role!r}: no namespace of {process_class.__name__} owns scheduler options "
                "and takes a code; set `options_path` for it"
            )
        if len(matches) > 1:
            raise ValueError(
                f"role {role!r}: ambiguous options path, {matches} all match; set `options_path` "
                "to the ones that should get the role's scheduler options"
            )
        paths[role] = (matches[0],)
    return paths


def _field(spec: InputFieldSpec) -> tuple[Any, Any]:
    base: Any = Literal[tuple(spec.choices)] if spec.choices else _TYPES[spec.type]
    bounds = {n: getattr(spec, n) for n in ("ge", "gt", "le", "lt") if getattr(spec, n) is not None}
    annotation = base | None if spec.optional else base
    if spec.default is not None:
        default: Any = spec.default
    elif spec.optional:
        default = None
    else:
        default = ...
    return annotation, Field(default, description=spec.description, **bounds)


def _class_name(task_id: str) -> str:
    return "".join(part.capitalize() for part in re.split(r"[^A-Za-z0-9]+", task_id) if part)


def build_input_model(manifest: TaskManifest) -> type[Model]:
    fields: dict[str, Any] = {}
    if manifest.structure_field:
        fields[manifest.structure_field] = (
            StructureInput,
            Field(description=manifest.structure_description),
        )
    for name in manifest.ref_fields:
        fields[name] = (
            StepRef | NodeRef,
            Field(description=manifest.ref_descriptions.get(name, "")),
        )
    if manifest.supercell_field:
        fields[manifest.supercell_field] = (
            tuple[int, int, int],
            Field((1, 1, 1), description=_SUPERCELL_DESCRIPTION),
        )
    for name, spec in manifest.inputs.items():
        fields[name] = _field(spec)
    return create_model(f"{_class_name(manifest.id)}Inputs", __base__=Model, **fields)


# ---- the task ---------------------------------------------------------------------------------


def _set_port(builder: Any, dotted: str, value: Any) -> None:
    *parents, last = dotted.split(".")
    node = builder
    for part in parents:
        node = node[part]
    node[last] = value


class DeclarativeWorkChainTask(WorkChainTask):
    """A `WorkChainTask` whose declarations come from a `TaskManifest` (see `compile_manifest`).
    The behaviour is the manifest's defaults, or its hook module's functions where it has them."""

    _manifest: ClassVar[TaskManifest]
    _hook: ClassVar[ModuleType | None] = None

    @classmethod
    def process_class(cls) -> type:
        return _FACTORIES[cls._manifest.process_group](cls._manifest.process)

    @classmethod
    def is_available(cls) -> bool:
        group = ENTRY_POINT_GROUPS[cls._manifest.process_group]
        return entry_point_available(group, cls._manifest.process)

    def _hooked(self, name: str) -> Any:
        return getattr(self._hook, name, None) if self._hook is not None else None

    def preflight(self, target: TargetConfig) -> list[Issue]:
        hook = self._hooked("preflight")
        return [] if hook is None else hook(self, target)

    def validate_inputs(self, inputs: Model, ctx: StepContext) -> list[Issue]:
        issues = self.structure_source_issues(inputs, ctx)
        hook = self._hooked("validate_inputs")
        return issues if issues or hook is None else hook(self, inputs, ctx)

    def predict(self, inputs: Model, ctx: StepContext) -> Prediction:
        hook = self._hooked("predict")
        if hook is not None:
            return hook(self, inputs, ctx)
        quantities = {"calcjobs": float(self._manifest.calcjobs_default)}
        if "natoms" in self._manifest.quantities:
            structure = self.structure_prediction(inputs, ctx)
            if structure is not None:
                quantities["natoms"] = float(structure.natoms)
        return Prediction(quantities=quantities)

    def scheduler_overrides(self, inputs: Model, role: str) -> dict[str, Any]:
        return {
            spec.scheduler_override.option: getattr(inputs, name)
            for name, spec in self._manifest.inputs.items()
            if spec.scheduler_override is not None and spec.scheduler_override.role == role
        }

    def omp_threads(self, inputs: Model, role: str) -> int | None:
        for name, spec in self._manifest.inputs.items():
            if spec.omp_threads_role == role:
                return getattr(inputs, name)
        return None

    # ---- the builder -------------------------------------------------------------------------

    def make_builder(self, inputs: Model, ctx: BuildContext) -> Any:
        pre_build = self._hooked("pre_build")
        if pre_build is not None:
            pre_build(self, inputs, ctx)
        hook = self._hooked("make_builder")
        if hook is not None:
            return hook(self, inputs, ctx)
        if self._manifest.builder == "protocol":
            return self._protocol_builder(inputs, ctx)
        return self._direct_builder(inputs, ctx)

    def _protocol_builder(self, inputs: Model, ctx: BuildContext) -> Any:
        manifest = self._manifest
        overrides_hook = self._hooked("overrides")
        kwargs_hook = self._hooked("protocol_kwargs")
        overrides = None if overrides_hook is None else overrides_hook(self, inputs, ctx)
        kwargs = {} if kwargs_hook is None else kwargs_hook(self, inputs, ctx)
        try:
            return self.protocol_builder(
                self.process_class(),
                ctx,
                code_args={role: spec.arg for role, spec in manifest.code_roles.items()},
                structure_arg=manifest.structure_field,
                protocol=manifest.protocol,
                overrides=overrides,
                **kwargs,
            )
        except ValueError as exc:
            raise TaskError(
                [
                    Issue(
                        code="structure_unsupported",
                        message=str(exc),
                        field=manifest.structure_field,
                    )
                ]
            ) from exc

    def _direct_builder(self, inputs: Model, ctx: BuildContext) -> Any:
        """Codes, structure, refs, `port` fields and one `orm.Dict` per `dict_port`. The recorded
        overrides are every `dict_port` entry (flat) and every `port` value, by port name."""
        manifest = self._manifest
        builder = self.process_class().get_builder()
        for role, spec in manifest.code_roles.items():
            if role in ctx.codes:
                _set_port(builder, spec.arg, ctx.codes[role])
        if manifest.structure_field:
            _set_port(builder, manifest.structure_field, self.require_structure(ctx))
        for name in manifest.ref_fields:
            _set_port(builder, name, ctx.refs[name])
        overrides: dict[str, Any] = {}
        dicts: dict[str, dict[str, Any]] = {}
        for name, spec in manifest.inputs.items():
            value = getattr(inputs, name)
            if spec.dict_port is not None:
                group = dicts.setdefault(spec.dict_port, {})
                if value is not None:
                    group[name] = value
            elif spec.port is not None and value is not None:
                _set_port(builder, spec.port, orm.to_aiida_type(value))
                overrides[spec.port] = value
        for port, group in dicts.items():
            _set_port(builder, port, orm.Dict(group))
            overrides.update(group)
        ctx.record(protocol=None, overrides=overrides)
        return builder

    # ---- results -----------------------------------------------------------------------------

    def classify(self, node: Any) -> StepOutcome:
        hook = self._hooked("classify")
        if hook is not None:
            return hook(self, node)
        if node.is_finished_ok:
            return "finished"
        return "partial" if node.exit_status in self._manifest.partial_exit_codes else "failed"

    def flags(self, node: Any) -> dict[str, bool | None]:
        hook = self._hooked("flags")
        return super().flags(node) if hook is None else hook(self, node)

    def envelope_extra(self, node: Any) -> dict[str, Any]:
        hook = self._hooked("envelope_extra")
        return {} if hook is None else hook(self, node)

    def envelope_warnings(self, node: Any) -> list[str]:
        hook = self._hooked("envelope_warnings")
        return [] if hook is None else hook(self, node)


# ---- loading ----------------------------------------------------------------------------------


def read_manifest(path: Path) -> TaskManifest:
    """Parse and validate the YAML manifest at `path`.

    Raises:
        ValueError: Not YAML, not a mapping, or not a valid manifest.
    """
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return TaskManifest.model_validate(data)


def compile_manifest(manifest: TaskManifest) -> type[DeclarativeWorkChainTask]:
    """The task class a manifest declares. Imports the process class and the hook module.

    Raises:
        ValueError: A role's options path is missing or ambiguous.
        ImportError: The process or hook module cannot be imported.
    """
    process_class = _FACTORIES[manifest.process_group](manifest.process)
    output_types = {**derive_output_types(process_class), **(manifest.output_types or {})}
    options_paths = derive_options_paths(process_class, manifest.code_roles)
    hook = importlib.import_module(manifest.hook) if manifest.hook else None
    attributes: dict[str, Any] = {
        "__module__": __name__,
        "__doc__": manifest.description,
        "id": manifest.id,
        "version": manifest.version,
        "description": manifest.description,
        "targets": tuple(manifest.targets),
        "code_roles": tuple(manifest.code_roles),
        "optional_code_roles": tuple(manifest.optional_code_roles),
        "role_plugins": {
            role: spec.plugin for role, spec in manifest.code_roles.items() if spec.plugin
        },
        "structure_field": manifest.structure_field,
        "supercell_field": manifest.supercell_field,
        "ref_fields": dict(manifest.ref_fields),
        "allowlisted_fields": dict(manifest.allowlisted_fields),
        "input_model": build_input_model(manifest),
        "output_types": output_types,
        "quantities": tuple(manifest.quantities),
        "units": {name: spec.unit for name, spec in manifest.headlines.items()},
        "pins": dict(manifest.pins),
        "pinned": {path: tuple(keys) for path, keys in manifest.pinned.items()},
        "options_paths": options_paths,
        "headlines": {name: spec.path for name, spec in manifest.headlines.items()},
        "usage": manifest.usage,
        "examples": tuple(manifest.examples),
        "_manifest": manifest,
        "_hook": hook,
    }
    name = f"{_class_name(manifest.id)}Task"
    return type(DeclarativeWorkChainTask)(name, (DeclarativeWorkChainTask,), attributes)


def _process_entry_point(manifest: TaskManifest) -> importlib.metadata.EntryPoint:
    """The AiiDA entry point of the manifest's process. Checked before anything is imported.

    Raises:
        Skipped: The plugin that provides it is not installed.
    """
    group = ENTRY_POINT_GROUPS[manifest.process_group]
    for entry_point in importlib.metadata.entry_points(group=group):
        if entry_point.name == manifest.process:
            return entry_point
    raise Skipped(f"missing {group} entry point {manifest.process!r}")


def _hook_distributions(hook: str | None) -> list[tuple[str, str]]:
    """Sorted `(name, version)` of installed distributions that provide `hook`'s top-level
    package, empty when `hook` is unset or comes from an unpackaged module."""
    if not hook:
        return []
    top = hook.split(".", 1)[0]
    names = importlib.metadata.packages_distributions().get(top, ())
    found: list[tuple[str, str]] = []
    for name in sorted(set(names)):
        try:
            found.append((name, importlib.metadata.version(name)))
        except importlib.metadata.PackageNotFoundError:
            continue
    return found


def _manifest_fingerprint_data(manifest: TaskManifest) -> dict[str, Any]:
    """Every behaviour field of `manifest`, leaving out documentation (`description`, `usage`,
    `examples`) and discovery hints (`code_roles.*.plugin`)."""
    data = manifest.model_dump(mode="json", exclude={"description", "usage", "examples"})
    for role in data["code_roles"].values():
        role.pop("plugin", None)
    hook_dists = _hook_distributions(manifest.hook)
    if hook_dists:
        data["hook_distributions"] = [
            {"name": name, "version": version} for name, version in hook_dists
        ]
    return data


def load_declarative_task(path: Path) -> type[DeclarativeWorkChainTask]:
    """Read, check and compile the manifest at `path`.

    Raises:
        Skipped: The process's plugin is not installed.
    """
    manifest = read_manifest(path)
    _process_entry_point(manifest)
    return compile_manifest(manifest)


@dataclass
class _ManifestEntry:
    """An entry-point look-alike for `Registry`. `dist` is the distribution of the AiiDA plugin
    that provides the process, known once loaded, so the fingerprint follows the plugin.
    `fingerprint_extra` carries the manifest's behaviour fields (and any hook distribution)."""

    path: Path
    dist: Any = None
    fingerprint_extra: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        return str(self.path)

    def load(self) -> type[DeclarativeWorkChainTask]:
        manifest = read_manifest(self.path)
        self.dist = _process_entry_point(manifest).dist
        cls = compile_manifest(manifest)
        self.fingerprint_extra = _manifest_fingerprint_data(manifest)
        return cls


def manifest_entries(paths: Iterable[Path]) -> list[_ManifestEntry]:
    return [_ManifestEntry(Path(path)) for path in paths]
