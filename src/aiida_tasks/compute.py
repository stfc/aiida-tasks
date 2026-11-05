"""AiiDA Computers and Codes for the compute presets (handoff section 13).

Every function needs a loaded AiiDA profile and must run on the thread that owns it.
Existing Computers and Codes are skipped, so applying the presets twice changes nothing.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from aiida import orm
from aiida.common.exceptions import NotExistent

PRESET_PATH = Path(__file__).parent / "presets" / "compute.yaml"
SSH_OPTIONS = frozenset({"data_node_host", "max_io_allowed", "use_sftp", "backend"})
_SAFE_NAME = re.compile(r"[A-Za-z0-9._-]+")


def apply_presets(
    path_or_dict: str | os.PathLike[str] | dict[str, Any],
    *,
    work_dir_base: str | os.PathLike[str],
) -> dict[str, list[str]]:
    """Create the Computers, then the Codes, described by a preset YAML file or dict.

    `work_dir_base` becomes the work directory of computers whose preset sets `workdir: null`.
    Returns the labels created and the labels that already existed, per kind.
    """
    presets = _load_presets(path_or_dict)
    report: dict[str, list[str]] = {
        "computers_created": [],
        "computers_existing": [],
        "codes_created": [],
        "codes_existing": [],
    }
    for label, spec in presets.get("computers", {}).items():
        created = _ensure_computer(label, spec, work_dir_base)
        report["computers_created" if created else "computers_existing"].append(label)
    for key, spec in presets.get("codes", {}).items():
        label, computer_label = _split_code_key(key)
        created = _ensure_code(label, computer_label, spec)
        report["codes_created" if created else "codes_existing"].append(key)
    return report


def configure_ssh(computer_label: str, username: str, ssh_alias: str, **options: Any) -> None:
    """Store the SSH host alias for the default user of an `core.ssh_async` computer.

    `ssh_alias` is a Host entry in ~/.ssh/config, which holds the key path and user. AiiDA stores
    the alias and the remote username only. Key material is refused, not stored.
    """
    unknown = sorted(set(options) - SSH_OPTIONS)
    if unknown:
        raise ValueError(
            f"SSH option(s) {unknown} are not allowed; allowed: {sorted(SSH_OPTIONS)}. "
            "Keys stay in ~/.ssh or the ssh agent and are never passed to aiida-tasks."
        )
    for name, value in (("username", username), ("ssh_alias", ssh_alias)):
        if not _SAFE_NAME.fullmatch(value):
            raise ValueError(f"{name} {value!r} may only contain letters, digits, '.', '_', '-'")
    computer = orm.load_computer(computer_label)
    if computer.transport_type != "core.ssh_async":
        raise ValueError(
            f"computer {computer_label!r} uses {computer.transport_type!r}, not core.ssh_async"
        )
    computer.configure(host=ssh_alias, **options)
    computer.set_property("remote_username", username)


def probe_computer(computer_label: str) -> tuple[bool, str]:
    """Open the transport, run a command, check the remote user and query the scheduler.

    Returns (passed, report) with one line per check, like `verdi computer test`.
    """
    computer = orm.load_computer(computer_label)
    if not computer.is_configured:
        return False, f"[Failed] computer {computer_label!r} is not configured for the default user"
    lines: list[str] = []
    passed = True
    try:
        transport = computer.get_transport()
        with transport:
            lines.append("[OK] opening connection")
            passed &= _check(lines, "spurious output", lambda: _echo_check(transport))
            passed &= _check(lines, "remote username", lambda: _username_check(transport, computer))
            scheduler = computer.get_scheduler()
            scheduler.set_transport(transport)
            passed &= _check(lines, "scheduler jobs", lambda: _scheduler_check(scheduler))
    except Exception as exc:
        passed = False
        lines.append(f"[Failed] opening connection: {type(exc).__name__}: {exc}")
    return passed, "\n".join(lines)


def _check(lines: list[str], name: str, run: Any) -> bool:
    try:
        ok, message = run()
    except Exception as exc:
        ok, message = False, f"{type(exc).__name__}: {exc}"
    status = "[OK]" if ok else "[Failed]"
    lines.append(f"{status} {name}: {message}")
    return ok


def _echo_check(transport: Any) -> tuple[bool, str]:
    _, stdout, _ = transport.exec_command_wait("echo aiida-tasks-ok")
    ok = stdout.strip() == "aiida-tasks-ok"
    return ok, "clean" if ok else f"unexpected output {stdout.strip()!r}"


def _username_check(transport: Any, computer: orm.Computer) -> tuple[bool, str]:
    _, stdout, _ = transport.exec_command_wait("whoami")
    remote = stdout.strip()
    expected = computer.get_property("remote_username", None)
    if expected is None:
        return True, f"{remote} (no username stored; run compute configure)"
    if remote != expected:
        return False, f"remote user {remote!r} differs from configured {expected!r}"
    return True, remote


def _scheduler_check(scheduler: Any) -> tuple[bool, str]:
    jobs = scheduler.get_jobs()
    return True, f"{len(list(jobs))} job(s) in the queue"


def _load_presets(path_or_dict: str | os.PathLike[str] | dict[str, Any]) -> dict[str, Any]:
    if isinstance(path_or_dict, dict):
        return path_or_dict
    data = yaml.safe_load(Path(path_or_dict).expanduser().read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path_or_dict}: top level must be a mapping")
    return data


def _ensure_computer(
    label: str, spec: dict[str, Any], work_dir_base: str | os.PathLike[str]
) -> bool:
    try:
        orm.load_computer(label)
        return False
    except NotExistent:
        pass
    workdir = spec.get("workdir")
    if workdir is None:
        workdir = str(Path(work_dir_base).expanduser())
        Path(workdir).mkdir(parents=True, exist_ok=True)
    computer = orm.Computer(
        label=label,
        hostname=spec["hostname"],
        description=spec.get("description", ""),
        transport_type=spec["transport"],
        scheduler_type=spec["scheduler"],
        workdir=workdir,
    )
    computer.store()
    computer.set_prepend_text(spec.get("prepend_text", ""))
    if spec["transport"] == "core.local":
        computer.configure()
    return True


def _ensure_code(label: str, computer_label: str, spec: dict[str, Any]) -> bool:
    try:
        orm.load_code(f"{label}@{computer_label}")
        return False
    except NotExistent:
        pass
    common: dict[str, Any] = {
        "label": label,
        "computer": orm.load_computer(computer_label),
        "filepath_executable": spec["filepath_executable"],
        "description": spec.get("description", ""),
        "prepend_text": spec.get("prepend_text", ""),
    }
    if spec.get("kind", "installed") == "containerized":
        code: orm.InstalledCode = orm.ContainerizedCode(
            engine_command=spec["engine_command"], image_name=spec["image_name"], **common
        )
    elif spec.get("kind", "installed") == "installed":
        code = orm.InstalledCode(**common)
    else:
        raise ValueError(f"code {label}@{computer_label}: unknown kind {spec.get('kind')!r}")
    if spec.get("default_calc_job_plugin"):
        code.default_calc_job_plugin = spec["default_calc_job_plugin"]
    code.store()
    return True


def _split_code_key(key: str) -> tuple[str, str]:
    label, sep, computer_label = key.partition("@")
    if not sep or not label or not computer_label:
        raise ValueError(f"code key {key!r} must be 'label@computer'")
    return label, computer_label
