"""janus helpers shared by the tasks that run aiida-mlip CalcJobs: the model registry, the check
of the janus image against aiida-mlip's pin, and `MlipTask`, the base of those tasks.

Every aiida-mlip CalcJob runs `janus` in the janus container behind the `janus` code role. These
modules build inputs and read stored outputs; they never import MLIP runtimes.
"""

from __future__ import annotations

import re
import subprocess
from importlib import metadata
from typing import Any, ClassVar

import numpy as np
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from pydantic import Field

from aiida_tasks.config import TargetConfig
from aiida_tasks.models import Issue, Model, StructureInput
from aiida_tasks.task import BuildContext, StepContext
from aiida_tasks.tasks.workchain import WorkChainTask

MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "mace-mp-0-medium": {
        "family": "mace",
        "uri": (
            "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/"
            "2023-12-03-mace-128-L1_epoch-199.model"
        ),
        "architecture": "mace",
    },
}

DEVICE = "cpu"
MAX_WALLCLOCK_S = 12 * 3600
JANUS_ROLE = "janus"
JANUS_DIST = "janus-core"
MLIP_DIST = "aiida-mlip"
JANUS_CHECK_TIMEOUT_S = 120
VERSION_PATTERN = re.compile(r"(\d+\.\d+(?:\.\d+)?[^\s]*)")
#: eV/Å^3 to GPa.
EV_PER_A3_TO_GPA = 160.21766208

#: Output ports every aiida-mlip CalcJob has.
JANUS_OUTPUTS: dict[str, str] = {
    "remote_folder": "RemoteData",
    "remote_stash": "RemoteStashData",
    "retrieved": "FolderData",
    "std_output": "SinglefileData",
    "log_output": "SinglefileData",
    "results_dict": "Dict",
}


def janus_unavailable(message: str) -> Issue:
    return Issue(
        code="janus_unavailable",
        message=message,
        field="target",
        hint=(
            "fix the janus code label on this target, or rebuild the janus image with a "
            f"{JANUS_DIST} that satisfies {MLIP_DIST}'s pin"
        ),
    )


def janus_check(label: str) -> tuple[bool, str]:
    """Run `janus --version` in the janus image and compare it with aiida-mlip's pin.

    Calls the docker CLI directly. Needs the AiiDA profile loaded on the calling thread.
    """
    from aiida import orm
    from aiida.common.exceptions import NotExistent

    try:
        code = orm.load_code(label)
    except NotExistent:
        return False, f"janus code {label!r} does not exist in the AiiDA profile"
    if not isinstance(code, orm.ContainerizedCode):
        return False, f"janus code {label!r} is not a containerized code"
    try:
        required = janus_requirement()
    except RuntimeError as exc:
        return False, str(exc)
    cmd = ["docker", "run", "--rm", code.image_name, str(code.filepath_executable), "--version"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=JANUS_CHECK_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"could not run {' '.join(cmd)}: {exc}"
    output = f"{result.stdout}\n{result.stderr}"
    return janus_version_verdict(result.returncode, output, code.image_name, required, cmd)


def janus_version_verdict(
    returncode: int, output: str, image: str, required: SpecifierSet, cmd: list[str]
) -> tuple[bool, str]:
    command = " ".join(cmd)
    if returncode != 0:
        return False, f"{command} exited {returncode}: {output.strip()}"
    match = VERSION_PATTERN.search(output)
    if match is None:
        return False, f"no version number in the output of {command}: {output.strip()}"
    found = match.group(1)
    try:
        found_version = Version(found)
    except ValueError:
        return False, f"unparseable janus version {found!r} from image {image!r}"
    if found_version not in required:
        return False, (
            f"{JANUS_DIST} {found} in image {image!r} does not satisfy {MLIP_DIST} "
            f"{metadata.version(MLIP_DIST)}'s requirement {required}; rebuild the janus image "
            f"with a matching {JANUS_DIST}"
        )
    return True, f"{JANUS_DIST} {found} in image {image!r} satisfies {required}"


def janus_requirement() -> SpecifierSet:
    try:
        lines = metadata.requires(MLIP_DIST) or []
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"{MLIP_DIST} is not installed, so the janus pin cannot be read"
        ) from exc
    for line in lines:
        req = Requirement(line)
        if req.name == JANUS_DIST and req.marker is None:
            return req.specifier
    raise RuntimeError(f"{MLIP_DIST} declares no unconditional {JANUS_DIST} requirement")


def janus_results(node: Any) -> tuple[dict[str, Any], str | None]:
    """`results_dict` of a run and the architecture prefix janus gave its result keys
    (`<arch>_energy`, `<arch>_forces`, `<arch>_stress`)."""
    results = node.outputs.results_dict.get_dict() if "results_dict" in node.outputs else {}
    arch = node.inputs.arch.value if "arch" in node.inputs else None
    return results, arch


def total_energy(node: Any) -> float | None:
    """The `<arch>_energy` janus wrote for the output structure, in eV."""
    results, arch = janus_results(node)
    value = results.get("info", {}).get(f"{arch}_energy")
    return None if value is None else float(value)


def max_atomic_force(node: Any) -> float | None:
    """The largest atomic force norm in the output structure's `<arch>_forces`, in eV/Å."""
    results, arch = janus_results(node)
    forces = results.get(f"{arch}_forces")
    if forces is None:
        return None
    return float(np.linalg.norm(np.asarray(forces, dtype=float), axis=-1).max())


def pressure(node: Any) -> float | None:
    """Pressure from the output structure's `<arch>_stress`, in GPa. ASE's stress is tensile
    positive, so the pressure is minus the mean of the diagonal."""
    results, arch = janus_results(node)
    stress = results.get("info", {}).get(f"{arch}_stress")
    if stress is None:
        return None
    values = np.asarray(stress, dtype=float)
    diagonal = values[:3] if values.shape == (6,) else np.diag(values.reshape(3, 3))
    return float(-diagonal.mean() * EV_PER_A3_TO_GPA)


class MlipInputs(Model):
    """The inputs every `MlipTask` takes: a structure and an allowlisted model."""

    structure: StructureInput = Field(
        description=(
            "Structure to compute: {mp_id}, {cif: text}, {uuid} of a StructureData, or "
            "{step, output} of an earlier step that outputs a StructureData."
        )
    )
    model: str = Field(
        "mace-mp-0-medium",
        description=f"MLIP model name. One of: {', '.join(MODEL_REGISTRY)}.",
    )


class MlipTask(WorkChainTask):
    """A task over one aiida-mlip CalcJob that runs janus on one structure.

    A subclass declares `id`, `version`, `targets`, `input_model` (an `MlipInputs`), its outputs
    (`JANUS_OUTPUTS` plus its own), headlines, units and pins, and implements `process_class`,
    `predict` and `make_builder` (`janus_builder` sets the fields every CalcJob shares). Flags
    read from a finished run are named in `run_flags` and computed by `run_flag_values`.
    """

    code_roles: ClassVar[tuple[str, ...]] = (JANUS_ROLE,)
    role_plugins: ClassVar[dict[str, str]] = {JANUS_ROLE: "mlip.*"}
    structure_field: ClassVar[str | None] = "structure"
    allowlisted_fields: ClassVar[dict[str, str]] = {"model": "model"}
    options_paths: ClassVar[dict[str, tuple[str, ...]]] = {JANUS_ROLE: ("",)}
    pins: ClassVar[dict[str, Any]] = {"models": MODEL_REGISTRY, "device": DEVICE}
    #: Flags beyond `completed`, known once the run finishes OK and None until then.
    run_flags: ClassVar[tuple[str, ...]] = ()

    def preflight(self, target: TargetConfig) -> list[Issue]:
        label = target.codes.get(JANUS_ROLE)
        if label is None:
            return [janus_unavailable(f"target {target.name!r} has no janus code")]
        try:
            ok, message = janus_check(label)
        except Exception as exc:
            return [janus_unavailable(f"janus check raised {type(exc).__name__}: {exc}")]
        return [] if ok else [janus_unavailable(message)]

    def validate_inputs(self, inputs: MlipInputs, ctx: StepContext) -> list[Issue]:
        issues = self.structure_source_issues(inputs, ctx)
        if inputs.model not in MODEL_REGISTRY:
            issues.append(
                Issue(
                    code="unknown_model",
                    message=f"Unknown model {inputs.model!r}.",
                    field="model",
                    hint=f"Use one of: {', '.join(MODEL_REGISTRY)}.",
                )
            )
        return issues

    def scheduler_overrides(self, inputs: MlipInputs, role: str) -> dict[str, Any]:
        return {"max_wallclock_seconds": MAX_WALLCLOCK_S}

    def janus_builder(self, inputs: MlipInputs, ctx: BuildContext) -> Any:
        """The CalcJob builder with the structure, code, model, architecture and device set."""
        from aiida.orm import Str
        from aiida_mlip.data.model import ModelData

        structure = self.require_structure(ctx)
        entry = MODEL_REGISTRY[inputs.model]
        builder = self.process_class().get_builder()
        builder.struct = structure
        builder.code = ctx.codes[JANUS_ROLE]
        builder.model = ModelData.from_uri(entry["uri"], architecture=entry["architecture"])
        builder.arch = Str(entry["architecture"])
        builder.device = Str(self.pins["device"])
        return builder

    def run_flag_values(self, node: Any) -> dict[str, bool | None]:
        """The `run_flags` of a run that finished OK. Default: none."""
        return {}

    def flags(self, node: Any) -> dict[str, bool | None]:
        if not node.is_terminated:
            return {"completed": None, **dict.fromkeys(self.run_flags)}
        completed = node.is_finished_ok
        values = self.run_flag_values(node) if completed else {}
        return {"completed": completed, **{name: values.get(name) for name in self.run_flags}}

    def envelope_extra(self, node: Any) -> dict[str, Any]:
        return {"model_hash": node.inputs.model.model_hash if "model" in node.inputs else None}
