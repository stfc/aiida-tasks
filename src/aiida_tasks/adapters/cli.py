"""`aiida-tasks` command line. Agent and approver commands call the HTTP API through `TasksClient`.

`serve`, `token`, `init-config`, `compute`, `doctor` and `mcp` run in this process. Output is JSON
on stdout for scripts (`--pretty` indents it; `doctor --pretty` prints a table). Errors are JSON
on stderr with exit code 1.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Callable

import click
import httpx
from pydantic import BaseModel, ValidationError

from aiida_tasks.auth import Tokens, generate_token, load_tokens
from aiida_tasks.config import DEFAULT_CONFIG_PATH, Settings, load_settings
from aiida_tasks.models import PlanSpec, TaskError

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
CONTAINER_BIND_ENV = "AIIDA_TASKS_ALLOW_CONTAINER_BIND"
PRESET_DIR = Path(__file__).parent.parent / "presets"
PROFILE_ENV = "AIIDA_TASKS_PROFILE"
DEFAULT_PROFILE = "aiida-tasks"

log = logging.getLogger(__name__)


def make_client(settings: Settings, token: str) -> Any:
    """A `TasksClient` for the configured base URL. Tests replace this factory."""
    from aiida_tasks.client import TasksClient

    return TasksClient(settings.base_url, token)


@click.group()
@click.option(
    "--config",
    "config_path",
    type=click.Path(dir_okay=False),
    default=None,
    help="Config YAML. Defaults to $AIIDA_TASKS_CONFIG, then ~/.config/aiida-tasks/config.yaml.",
)
@click.option("--pretty", is_flag=True, help="Indent JSON output and print doctor as a table.")
@click.pass_context
def main(ctx: click.Context, config_path: str | None, pretty: bool) -> None:
    """Plan, approve and run AiiDA task chains."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = config_path
    ctx.obj["pretty"] = pretty


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8765, type=click.IntRange(1, 65535), show_default=True)
@click.option("--tls-certfile", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--tls-keyfile", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--skip-janus-check", is_flag=True, help="Do not run janus --version in the image.")
@click.pass_context
def serve(
    ctx: click.Context,
    host: str,
    port: int,
    tls_certfile: str | None,
    tls_keyfile: str | None,
    skip_janus_check: bool,
) -> None:
    """Run the HTTP API, the approval page, /mcp and the reconciler."""
    if bool(tls_certfile) != bool(tls_keyfile):
        raise click.UsageError("pass both --tls-certfile and --tls-keyfile, or neither")
    tls = bool(tls_certfile and tls_keyfile)
    if host not in LOOPBACK_HOSTS and not tls:
        if os.environ.get(CONTAINER_BIND_ENV) != "1":
            raise click.UsageError(
                f"refusing to bind {host}: off-host access needs --tls-certfile and "
                f"--tls-keyfile (handoff section 4.2). Inside a container with the port "
                f"published on 127.0.0.1, set {CONTAINER_BIND_ENV}=1."
            )
        log.warning(
            "binding %s without TLS because %s=1; the port must only be published on 127.0.0.1",
            host,
            CONTAINER_BIND_ENV,
        )
    settings = _settings(ctx)
    import uvicorn

    from aiida_tasks.service import build_service

    _core, app, reconciler = build_service(settings, skip_janus_check=skip_janus_check)
    reconciler.start()
    try:
        uvicorn.run(app, host=host, port=port, ssl_certfile=tls_certfile, ssl_keyfile=tls_keyfile)
    finally:
        reconciler.stop()


@main.command()
@click.argument("query", required=False)
@click.pass_context
def search(ctx: click.Context, query: str | None) -> None:
    """List tasks, optionally filtered by text."""
    _run(ctx, "agent", lambda client: client.search_tasks(query))


@main.command()
@click.argument("plan_file", type=click.Path(exists=True, dir_okay=False))
@click.pass_context
def propose(ctx: click.Context, plan_file: str) -> None:
    """Propose a plan from a JSON file (a PlanSpec)."""
    try:
        spec = PlanSpec.model_validate_json(Path(plan_file).read_text())
    except ValidationError as exc:
        raise click.ClickException(str(exc)) from exc
    _run(ctx, "agent", lambda client: client.propose_run(spec))


@main.command()
@click.argument("plan_id")
@click.pass_context
def check(ctx: click.Context, plan_id: str) -> None:
    """Show a plan's status and finished-step envelopes."""
    _run(ctx, "agent", lambda client: client.check(plan_id))


@main.command("list")
@click.option("--active", is_flag=True, help="Only plans awaiting approval, running or paused.")
@click.pass_context
def list_plans(ctx: click.Context, active: bool) -> None:
    """List plans, newest first."""
    _run(ctx, "agent", lambda client: client.list_chains(active=active))


@main.command()
@click.argument("uuid")
@click.pass_context
def result(ctx: click.Context, uuid: str) -> None:
    """Fetch one result envelope by node or process UUID."""
    _run(ctx, "agent", lambda client: client.get_result(uuid))


@main.command()
@click.argument("plan_id")
@click.pass_context
def approve(ctx: click.Context, plan_id: str) -> None:
    """Approve a proposed plan (approver token)."""
    _run(ctx, "approver", lambda client: client.approve(plan_id))


@main.command("continue")
@click.argument("plan_id")
@click.option("--override", "override_flags", multiple=True, help="Flag to override (repeatable).")
@click.pass_context
def continue_plan(ctx: click.Context, plan_id: str, override_flags: tuple[str, ...]) -> None:
    """Continue a plan paused on flags (approver token)."""
    flags = list(override_flags) or None
    _run(ctx, "approver", lambda client: client.continue_(plan_id, override_flags=flags))


@main.command()
@click.argument("plan_id")
@click.pass_context
def stop(ctx: click.Context, plan_id: str) -> None:
    """Stop a plan and kill its running step (approver token)."""
    _run(ctx, "approver", lambda client: client.stop(plan_id))


@main.command()
@click.pass_context
def mcp(ctx: click.Context) -> None:
    """Serve the agent tools over stdio, proxying to the HTTP API with the agent token."""
    from aiida_tasks.adapters.mcp import mcp_stdio_main

    settings = _settings(ctx)
    client = make_client(settings, _tokens(settings).agent)
    mcp_stdio_main(client)


@main.group()
def token() -> None:
    """Bearer token files."""


@token.command("generate")
@click.option("--role", type=click.Choice(["agent", "approver"]), required=True)
@click.option("--show", is_flag=True, help="Print the token. Never printed otherwise.")
@click.pass_context
def token_generate(ctx: click.Context, role: str, show: bool) -> None:
    """Create the token file for a role at its configured path, if it is missing."""
    settings = _settings(ctx)
    path = settings.agent_token_file if role == "agent" else settings.approver_token_file
    created = _write_token_file(path)
    payload: dict[str, Any] = {"role": role, "path": str(path), "created": created}
    if show:
        payload["token"] = path.read_text().strip()
    _emit(ctx, payload)


@main.command("init-config")
@click.option(
    "--dir",
    "config_dir",
    type=click.Path(file_okay=False),
    default=str(DEFAULT_CONFIG_PATH.parent),
    show_default=True,
)
@click.option("--force", is_flag=True, help="Overwrite an existing config.yaml and policy.yaml.")
@click.pass_context
def init_config(ctx: click.Context, config_dir: str, force: bool) -> None:
    """Write config.yaml and policy.yaml into a directory, and create missing token files."""
    base = Path(config_dir).expanduser().absolute()
    base.mkdir(parents=True, exist_ok=True)
    config_path = base / "config.yaml"
    policy_path = base / "policy.yaml"
    written: list[str] = []
    if force or not config_path.exists():
        config_path.write_text(_config_text(base, os.environ.get(PROFILE_ENV) or DEFAULT_PROFILE))
        written.append(str(config_path))
    if force or not policy_path.exists():
        policy_path.write_text(_preset_text("policy.example.yaml"))
        written.append(str(policy_path))
    settings = load_settings(config_path)
    tokens = {
        "agent": {"path": str(settings.agent_token_file)},
        "approver": {"path": str(settings.approver_token_file)},
    }
    tokens["agent"]["created"] = _write_token_file(settings.agent_token_file)
    tokens["approver"]["created"] = _write_token_file(settings.approver_token_file)
    _emit(ctx, {"config": str(config_path), "written": written, "tokens": tokens})


@main.group()
def compute() -> None:
    """Apply compute presets and configure SSH access to remote computers."""


@compute.command("apply")
@click.option(
    "--presets",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Preset YAML. Defaults to the packaged presets/compute.yaml.",
)
@click.option(
    "--work-dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Work directory for the localhost computer. Defaults to work_dir in the config.",
)
@click.pass_context
def compute_apply(ctx: click.Context, presets: str | None, work_dir: str | None) -> None:
    """Create the Computers and Codes in the presets, skipping existing labels."""
    from aiida_tasks.compute import PRESET_PATH, apply_presets

    settings = _settings(ctx)
    _load_profile(settings.profile)
    base = Path(work_dir).expanduser() if work_dir else settings.work_dir
    report = apply_presets(presets or PRESET_PATH, work_dir_base=base)
    _emit(ctx, report)


@compute.group("configure")
def compute_configure() -> None:
    """Per-user setup of a remote computer."""


@compute_configure.command("scarf")
@click.option("--username", required=True, help="Your SCARF login name.")
@click.option("--ssh-alias", required=True, help="Host entry in ~/.ssh/config (keys stay there).")
@click.pass_context
def configure_scarf(ctx: click.Context, username: str, ssh_alias: str) -> None:
    """Store the SSH alias and username for the scarf computer, then test the connection."""
    from aiida_tasks.compute import configure_ssh, probe_computer

    settings = _settings(ctx)
    _load_profile(settings.profile)
    try:
        configure_ssh("scarf", username, ssh_alias)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    passed, report = probe_computer("scarf")
    _emit(
        ctx,
        {
            "computer": "scarf",
            "username": username,
            "ssh_alias": ssh_alias,
            "tested": passed,
            "report": report.splitlines(),
        },
    )
    if not passed:
        ctx.exit(1)


@main.command()
@click.pass_context
def doctor(ctx: click.Context) -> None:
    """Check the config, profile, daemon, broker, codes, janus version and policy."""
    checks = _doctor_checks(ctx.obj["config"])
    if ctx.obj["pretty"]:
        click.echo(_table(checks))
    else:
        click.echo(json.dumps(checks, indent=None))
    if not all(item["ok"] for item in checks):
        ctx.exit(1)


def _settings(ctx: click.Context) -> Settings:
    try:
        return load_settings(ctx.obj["config"])
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


def _tokens(settings: Settings) -> Tokens:
    try:
        return load_tokens(settings)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


def _run(ctx: click.Context, principal: str, call: Callable[[Any], Any]) -> None:
    """Call the API with the principal's token, print the result, exit 1 on a TaskError."""
    settings = _settings(ctx)
    tokens = _tokens(settings)
    token_value = tokens.approver if principal == "approver" else tokens.agent
    client = make_client(settings, token_value)
    try:
        result_value = call(client)
    except TaskError as exc:
        click.echo(_dumps({"errors": exc.issues}, ctx), err=True)
        ctx.exit(1)
    except httpx.HTTPError as exc:
        raise click.ClickException(f"cannot reach {settings.base_url}: {exc}") from exc
    _emit(ctx, result_value)


def _emit(ctx: click.Context, payload: Any) -> None:
    click.echo(_dumps(payload, ctx))


def _dumps(payload: Any, ctx: click.Context) -> str:
    return json.dumps(payload, default=_json_default, indent=2 if ctx.obj["pretty"] else None)


def _json_default(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def _write_token_file(path: Path) -> bool:
    """Write a new random token with mode 0600. Returns False and changes nothing if it exists."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(generate_token() + "\n")
    return True


def _config_text(base: Path, profile: str) -> str:
    """The example config with profile, plan DB, policy and token paths set under `base`."""
    text = _preset_text("config.example.yaml")
    values = {
        "profile": profile,
        "plan_db": str(base / "plans.sqlite"),
        "policy_path": str(base / "policy.yaml"),
        "agent_token_file": str(base / "agent.token"),
        "approver_token_file": str(base / "approver.token"),
    }
    for key, value in values.items():
        text, count = re.subn(rf"^{key}:.*$", f"{key}: {json.dumps(value)}", text, flags=re.M)
        if count != 1:
            raise click.ClickException(f"config template has no single '{key}:' line")
    return text


def _preset_text(name: str) -> str:
    return (PRESET_DIR / name).read_text()


def _load_profile(profile: str) -> None:
    from aiida import load_profile

    try:
        load_profile(profile)
    except Exception as exc:
        raise click.ClickException(f"cannot load AiiDA profile {profile!r}: {exc}") from exc


def _doctor_checks(config_path: str | None) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    try:
        settings = load_settings(config_path)
    except (FileNotFoundError, ValueError) as exc:
        add("config", False, str(exc))
        return checks
    add("config", True, str(config_path or DEFAULT_CONFIG_PATH))
    try:
        load_tokens(settings)
        add("tokens", True, "agent and approver token files are 0600 and non-empty")
    except (OSError, ValueError) as exc:
        add("tokens", False, str(exc))
    try:
        from aiida_tasks.policy import Policy

        policy = Policy.load(settings.policy_path)
        add("policy", True, f"{len(policy.tasks)} task(s), {len(policy.models)} model(s)")
    except Exception as exc:
        add("policy", False, f"{type(exc).__name__}: {exc}")
    try:
        from aiida import load_profile

        load_profile(settings.profile)
        add("profile", True, settings.profile)
    except Exception as exc:
        add("profile", False, f"{type(exc).__name__}: {exc}")
        return checks
    _aiida_checks(settings, add)
    return checks


def _aiida_checks(settings: Settings, add: Callable[[str, bool, str], None]) -> None:
    from aiida import orm
    from aiida.manage import get_manager

    from aiida_tasks.core import daemon_probe_for

    if settings.daemon_check:
        try:
            running = daemon_probe_for(settings)()
            if running:
                detail = "running"
            elif settings.daemon_heartbeat_file is None:
                detail = "not running; start with verdi daemon start"
            else:
                detail = f"no recent heartbeat in {settings.daemon_heartbeat_file}"
            add("daemon", running, detail)
        except Exception as exc:
            add("daemon", False, f"{type(exc).__name__}: {exc}")
    try:
        get_manager().get_communicator()
        add("broker", True, "communicator available")
    except Exception as exc:
        add("broker", False, f"{type(exc).__name__}: {exc}")
    for role, label in sorted(settings.codes.items()):
        try:
            code = orm.load_code(label)
        except Exception as exc:
            add(f"code {role}", False, f"{label}: {type(exc).__name__}: {exc}")
            continue
        computer = code.computer
        if not computer.is_configured:
            add(f"code {role}", False, f"{label}: computer {computer.label} is not configured")
            continue
        if computer.transport_type == "core.local":
            add(f"code {role}", True, f"{label}: present, local computer configured")
            continue
        from aiida_tasks.compute import probe_computer

        passed, _report = probe_computer(computer.label)
        add(f"code {role}", passed, f"{label}: connection test {'passed' if passed else 'failed'}")
    if "janus" in settings.codes:
        from aiida_tasks.service import check_janus_version

        ok, message = check_janus_version(settings)
        add("janus version", ok, message)


def _table(checks: list[dict[str, Any]]) -> str:
    width = max((len(item["check"]) for item in checks), default=5)
    lines = [f"{'check'.ljust(width)}  status  detail"]
    for item in checks:
        status = "OK" if item["ok"] else "FAIL"
        lines.append(f"{item['check'].ljust(width)}  {status.ljust(6)}  {item['detail']}")
    return "\n".join(lines)
