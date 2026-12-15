"""Operator-registered script on a structure (`script.shell.v1`) over aiida-shell's `ShellJob`.

The executable is whatever code the operator maps to the `script` role on a target; this module
never names one. The structure is written to `structure.xyz` in the job's working directory, and
`{structure}` in an argument stands for that file name. Each requested output file is retrieved
as a SinglefileData, alongside `stdout` and `stderr`. The registered code is the trust boundary:
the task only bounds the shape of the arguments and output names.
"""

from __future__ import annotations

import io
import re
from typing import Any, ClassVar

from aiida import orm
from aiida_shell import ShellJob
from aiida_shell.parsers.shell import ShellParser
from ase.io import write
from pydantic import Field

from aiida_tasks.models import Envelope, Issue, Model, StepRef, StructureInput
from aiida_tasks.task import BuildContext, Prediction, StepContext
from aiida_tasks.tasks.workchain import WorkChainTask

SCRIPT_ROLE = "script"
STRUCTURE_FILE = "structure.xyz"
STRUCTURE_PLACEHOLDER = "{structure}"
MAX_ARGUMENTS = 32
MAX_ARGUMENT_LENGTH = 512
MAX_OUTPUTS = 16
MAX_WALLCLOCK_S = 24 * 3600
OUTPUT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
RESERVED_FILES = (ShellJob.FILENAME_STDOUT, ShellJob.FILENAME_STDERR, ShellJob.FILENAME_STATUS)
#: Output link labels the process owns, which a retrieved file must not shadow.
RESERVED_LABELS = ("stdout", "stderr", "retrieved", "remote_folder", "remote_stash")


class ScriptShellInputs(Model):
    structure: StructureInput = Field(
        description=(
            "Structure the script runs on: {mp_id}, {cif: text}, {uuid} of a StructureData, or "
            f"{{step, output}} of an earlier step. It is written to {STRUCTURE_FILE} in the "
            "working directory."
        )
    )
    arguments: list[str] = Field(
        default_factory=list,
        description=(
            f"Command-line arguments, at most {MAX_ARGUMENTS} of at most {MAX_ARGUMENT_LENGTH} "
            f"characters, without control characters. {STRUCTURE_PLACEHOLDER} is replaced by "
            f"the structure file name ({STRUCTURE_FILE}); no other braces are allowed."
        ),
    )
    outputs: list[str] = Field(
        default_factory=list,
        description=(
            f"Names of files the script writes, to retrieve (at most {MAX_OUTPUTS}). Plain file "
            "names in the working directory; each becomes an output named after the file with "
            "non-alphanumeric characters turned into underscores (out.txt -> out_txt)."
        ),
    )
    max_wallclock_seconds: int | None = Field(
        default=None,
        ge=1,
        le=MAX_WALLCLOCK_S,
        description="Wall-clock limit in seconds. Default: the target's setting for the script.",
    )


def _argument_issues(inputs: ScriptShellInputs) -> list[Issue]:
    issues: list[Issue] = []
    if len(inputs.arguments) > MAX_ARGUMENTS:
        issues.append(
            Issue(
                code="too_many_arguments",
                message=f"{len(inputs.arguments)} arguments given; the limit is {MAX_ARGUMENTS}.",
                field="arguments",
                hint=f"give at most {MAX_ARGUMENTS} arguments",
            )
        )
    for position, argument in enumerate(inputs.arguments[:MAX_ARGUMENTS]):
        field = f"arguments[{position}]"
        if len(argument) > MAX_ARGUMENT_LENGTH:
            issues.append(
                Issue(
                    code="argument_too_long",
                    message=f"{field} has {len(argument)} characters; the limit is "
                    f"{MAX_ARGUMENT_LENGTH}.",
                    field=field,
                    hint="shorten the argument",
                )
            )
        if any(ord(char) < 32 or ord(char) == 127 for char in argument):
            issues.append(
                Issue(
                    code="argument_control_character",
                    message=f"{field} contains a control character (newline, tab, NUL, ...).",
                    field=field,
                    hint="arguments are single words of printable text",
                )
            )
        if argument in ("<", ">"):
            issues.append(
                Issue(
                    code="argument_redirect",
                    message=f"{field} is a shell redirect, which ShellJob does not allow.",
                    field=field,
                    hint="stdout is always captured; write files and list them in `outputs`",
                )
            )
        if re.search(r"[{}]", argument.replace(STRUCTURE_PLACEHOLDER, "")):
            issues.append(
                Issue(
                    code="argument_braces",
                    message=f"{field} contains braces other than {STRUCTURE_PLACEHOLDER}.",
                    field=field,
                    hint=f"remove them; only {STRUCTURE_PLACEHOLDER} is substituted",
                )
            )
    return issues


def _output_issues(inputs: ScriptShellInputs) -> list[Issue]:
    issues: list[Issue] = []
    if len(inputs.outputs) > MAX_OUTPUTS:
        issues.append(
            Issue(
                code="too_many_outputs",
                message=f"{len(inputs.outputs)} output files given; the limit is {MAX_OUTPUTS}.",
                field="outputs",
                hint=f"retrieve at most {MAX_OUTPUTS} files",
            )
        )
    seen: dict[str, str] = {}
    for position, name in enumerate(inputs.outputs[:MAX_OUTPUTS]):
        field = f"outputs[{position}]"
        if not OUTPUT_NAME.fullmatch(name) or name in RESERVED_FILES:
            reason = (
                f"{name!r} is reserved by the job"
                if name in RESERVED_FILES
                else f"{name!r} is not a plain file name"
            )
            issues.append(
                Issue(
                    code="output_name_invalid",
                    message=f"{field}: {reason}.",
                    field=field,
                    hint="use letters, digits, '.', '_' and '-' (at most 64, starting with a "
                    f"letter or digit), not {', '.join(RESERVED_FILES)}",
                )
            )
            continue
        label = ShellParser.format_link_label(name)
        if label in RESERVED_LABELS or label in seen:
            clash = "a reserved output" if label in RESERVED_LABELS else repr(seen[label])
            issues.append(
                Issue(
                    code="output_name_clash",
                    message=f"{field}: {name!r} would be stored as output {label!r}, which "
                    f"clashes with {clash}.",
                    field=field,
                    hint="rename the file the script writes",
                )
            )
            continue
        seen[label] = name
    return issues


def _structure_file(structure: Any) -> orm.SinglefileData:
    """The structure as an unstored SinglefileData, since ShellJob takes no StructureData."""
    text = io.StringIO()
    write(text, structure.get_ase(), format="extxyz")
    node = orm.SinglefileData(io.BytesIO(text.getvalue().encode()), filename=STRUCTURE_FILE)
    node.base.attributes.set("source_structure_uuid", structure.uuid)
    return node


class ScriptShellTask(WorkChainTask):
    """A CalcJob task: `options_paths` with path "" puts the scheduler options on the builder."""

    id: ClassVar[str] = "script.shell.v1"
    version: ClassVar[int] = 1
    description: ClassVar[str] = (
        "Run the operator's registered script on a structure and retrieve its stdout and the "
        "output files you name."
    )
    targets: ClassVar[tuple[str, ...]] = ("local",)
    code_roles: ClassVar[tuple[str, ...]] = (SCRIPT_ROLE,)
    role_plugins: ClassVar[dict[str, str]] = {SCRIPT_ROLE: "core.shell"}
    input_model: ClassVar[type[Model]] = ScriptShellInputs
    structure_field: ClassVar[str | None] = "structure"
    output_types: ClassVar[dict[str, str]] = {
        "stdout": "SinglefileData",
        "stderr": "SinglefileData",
        "retrieved": "FolderData",
    }
    quantities: ClassVar[tuple[str, ...]] = ("calcjobs",)
    units: ClassVar[dict[str, str]] = {"exit_status": "1"}
    pins: ClassVar[dict[str, Any]] = {
        "structure_file": STRUCTURE_FILE,
        "structure_format": "extxyz",
        "max_arguments": MAX_ARGUMENTS,
        "max_argument_length": MAX_ARGUMENT_LENGTH,
        "max_outputs": MAX_OUTPUTS,
        "max_wallclock_seconds": MAX_WALLCLOCK_S,
    }
    options_paths: ClassVar[dict[str, tuple[str, ...]]] = {SCRIPT_ROLE: ("",)}
    headlines: ClassVar[dict[str, Any]] = {"exit_status": lambda node: node.exit_status}
    usage: ClassVar[str] = (
        "Runs the executable the operator registered for the script role on a structure; the "
        "task never names the executable. The structure ({mp_id}, {cif}, {uuid}, or {step, "
        "output} of an earlier StructureData) is written to structure.xyz (extended XYZ) in the "
        "working directory, and {structure} in an argument is replaced by that file name. "
        "arguments is a list of words (at most 32, no control characters, no braces besides "
        "{structure}). outputs lists files the script writes that you want back; each becomes "
        "an output named after the file with non-alphanumeric characters turned into "
        "underscores (out.txt becomes out_txt). Always returned: stdout and stderr "
        "(SinglefileData). A non-zero exit, or any text on stderr, fails the step. "
        "max_wallclock_seconds overrides the target's limit. Headline: exit_status (the "
        "process exit status, 0 when the script succeeded). Flag: completed."
    )
    examples: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "task_id": "script.shell.v1",
            "version": 1,
            "inputs": {
                "structure": {"mp_id": "mp-13"},
                "arguments": ["inspecting", "{structure}"],
            },
        },
        {
            "task_id": "script.shell.v1",
            "version": 1,
            "inputs": {
                "structure": {"step": 0, "output": "final_structure"},
                "arguments": ["{structure}", "--out", "result.json"],
                "outputs": ["result.json"],
                "max_wallclock_seconds": 600,
            },
        },
    )

    @classmethod
    def process_class(cls) -> type:
        return ShellJob

    def validate_inputs(self, inputs: ScriptShellInputs, ctx: StepContext) -> list[Issue]:
        issues = _argument_issues(inputs) + _output_issues(inputs)
        if ctx.structure is None and not isinstance(inputs.structure, StepRef):
            issues.append(
                Issue(
                    code="structure_unresolved",
                    message="The structure could not be resolved.",
                    field="structure",
                    hint="Give a valid mp_id, cif or uuid source.",
                )
            )
        return issues

    def predict(self, inputs: ScriptShellInputs, ctx: StepContext) -> Prediction:
        return Prediction(quantities={"calcjobs": 1.0})

    def scheduler_overrides(self, inputs: ScriptShellInputs, role: str) -> dict[str, Any]:
        return {"max_wallclock_seconds": inputs.max_wallclock_seconds}

    def make_builder(self, inputs: ScriptShellInputs, ctx: BuildContext) -> Any:
        builder = ShellJob.get_builder()
        builder.code = ctx.codes[SCRIPT_ROLE]
        builder.arguments = orm.List(list(inputs.arguments))
        builder.nodes.structure = _structure_file(self.require_structure(ctx))
        builder.filenames = orm.Dict({"structure": STRUCTURE_FILE})
        if inputs.outputs:
            builder.outputs = orm.List(list(inputs.outputs))
        return builder

    def envelope_extra(self, node: Any) -> dict[str, Any]:
        arguments = node.inputs.arguments.get_list() if "arguments" in node.inputs else []
        return {"arguments": arguments, "output_files": _output_files(node)}

    def summarise(self, node: Any) -> Envelope:
        envelope = super().summarise(node)
        envelope.outputs.update(
            {
                link.link_label: link.node.uuid
                for link in node.base.links.get_outgoing().all()
                if isinstance(link.node, orm.SinglefileData | orm.FolderData)
            }
        )
        return envelope


def _output_files(node: Any) -> dict[str, str]:
    """Output link label -> file name, for the files the script produced besides stdout/stderr."""
    return {
        link.link_label: link.node.filename
        for link in node.base.links.get_outgoing().all()
        if isinstance(link.node, orm.SinglefileData) and link.link_label not in ("stdout", "stderr")
    }
