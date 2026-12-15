"""`aiida-tasks` command line. Agent and approver commands call the HTTP API through `TasksClient`.

`serve`, `token`, `approver-token`, `init-config`, `compute`, `doctor`, `openapi`, `skill` and `mcp`
run in this process. `approve`, `continue`, `stop` and `reload` read the approver token from a
terminal prompt and refuse to run without one; `approve` and `continue` then ask for the approver's
name.
`approver-token` prints a token and refuses unless stdout is a terminal. Output is
JSON on stdout for scripts (`--pretty` indents it; `doctor --pretty` prints a table). Errors are
JSON on stderr with exit code 1.
"""

from __future__ import annotations

import getpass
import json
import logging
import os
import re
import signal
import sys
import threading
from pathlib import Path
from typing import Any, Callable, get_args

import click
import httpx
from pydantic import BaseModel, ValidationError

from aiida_tasks.auth import Tokens, generate_token, hash_token, load_tokens
from aiida_tasks.config import (
    CONFIG_ENV,
    DEFAULT_CONFIG_PATH,
    PLACEHOLDER_SHA256,
    Settings,
    load_settings,
)
from aiida_tasks.models import (
    APPROVED_VIA_CLI,
    CHAINS_DEFAULT_LIMIT,
    CHAINS_MAX_LIMIT,
    DEFAULT_APPROVER_NAME,
    EVENTS_DEFAULT_LIMIT,
    EVENTS_MAX_LIMIT,
    PLAN_STATES,
    InvestigationSpec,
    InvestigationStatus,
    InvestigationUpdate,
    Issue,
    PlanSpec,
    SessionStart,
    TaskError,
)
from aiida_tasks.policy import Policy
from aiida_tasks.registry import Registry
from aiida_tasks.targets import role_issues

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
CONTAINER_BIND_ENV = "AIIDA_TASKS_ALLOW_CONTAINER_BIND"
PRESET_DIR = Path(__file__).parent.parent / "presets"
SKILL_FILE = Path(__file__).parent.parent / "skills" / "aiida-tasks" / "SKILL.md"
PROFILE_ENV = "AIIDA_TASKS_PROFILE"
DEFAULT_PROFILE = "aiida-tasks"

log = logging.getLogger(__name__)


def make_client(settings: Settings, token: str) -> Any:
    """A `TasksClient` for the configured base URL. Tests replace this factory."""
    from aiida_tasks.client import TasksClient

    return TasksClient(settings.base_url, token, via=APPROVED_VIA_CLI)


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
@click.pass_context
def serve(
    ctx: click.Context,
    host: str,
    port: int,
    tls_certfile: str | None,
    tls_keyfile: str | None,
) -> None:
    """Run the HTTP API, the approval page, /mcp and the reconciler.

    SIGHUP reloads tasks, views and the policy instead of terminating the process (use SIGINT or
    SIGTERM to stop a foreground server).
    """
    if bool(tls_certfile) != bool(tls_keyfile):
        raise click.UsageError("pass both --tls-certfile and --tls-keyfile, or neither")
    tls = bool(tls_certfile and tls_keyfile)
    if host not in LOOPBACK_HOSTS and not tls:
        if os.environ.get(CONTAINER_BIND_ENV) != "1":
            raise click.UsageError(
                f"refusing to bind {host}: off-host access needs --tls-certfile and "
                f"--tls-keyfile. Inside a container with the port "
                f"published on 127.0.0.1, set {CONTAINER_BIND_ENV}=1."
            )
        log.warning(
            "binding %s without TLS because %s=1; the port must only be published on 127.0.0.1",
            host,
            CONTAINER_BIND_ENV,
        )
    settings = _settings(ctx)
    if settings.approver_token_sha256 == PLACEHOLDER_SHA256:
        log.warning(
            "approver_token_sha256 is the placeholder: no approver token matches, so nothing "
            "can be approved. Create one in a terminal with "
            "`aiida-tasks approver-token --config <file>`, then restart"
        )
    import uvicorn

    from aiida_tasks.service import build_service

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s:     %(name)s: %(message)s")
    logging.getLogger("aiida_tasks").setLevel(logging.INFO)

    api, app, reconciler = build_service(settings)
    reconciler.start()
    previous = _install_reload_handler(api)
    try:
        uvicorn.run(app, host=host, port=port, ssl_certfile=tls_certfile, ssl_keyfile=tls_keyfile)
    finally:
        if previous is not None:
            signal.signal(signal.SIGHUP, previous)
        reconciler.stop()


def _install_reload_handler(api: Any) -> Any:
    """Reload the tasks and policy on SIGHUP, off the signal handler's thread. Returns the previous
    handler to restore, or None where there is no SIGHUP or handlers cannot be set here."""
    if not hasattr(signal, "SIGHUP"):
        return None

    def reload_now() -> None:
        try:
            response = api.reload()
        except Exception:
            log.exception("reload on SIGHUP failed; keeping the loaded tasks and policy")
        else:
            log.info("reloaded on SIGHUP: %d task version(s)", len(response.loaded))

    def on_sighup(signum: int, frame: Any) -> None:
        threading.Thread(target=reload_now, name="aiida-tasks-reload", daemon=True).start()

    try:
        previous = signal.signal(signal.SIGHUP, on_sighup)
    except ValueError:
        return None
    return signal.SIG_DFL if previous is None else previous


@main.command()
@click.argument("query", required=False)
@click.option("--full", is_flag=True, help="Include input_schema, usage and examples.")
@click.pass_context
def search(ctx: click.Context, query: str | None, full: bool) -> None:
    """List tasks, optionally filtered by text (summary by default)."""
    detail = "full" if full else "summary"
    _run(ctx, "agent", lambda client: client.search_tasks(query, detail=detail))


@main.command()
@click.argument("plan_file", type=click.Path(exists=True, dir_okay=False))
@click.option("--investigation", default=None, help="Investigation slug; overrides the file's.")
@click.option("--session", "session_id", default=None, help="Session id; overrides the file's.")
@click.pass_context
def propose(
    ctx: click.Context, plan_file: str, investigation: str | None, session_id: str | None
) -> None:
    """Propose a plan from a JSON file (a PlanSpec). The file may leave out the investigation
    and session when --investigation and --session give them."""
    try:
        data = json.loads(Path(plan_file).read_text())
        if not isinstance(data, dict):
            raise click.ClickException(f"{plan_file}: top level must be a JSON object")
        if investigation is not None:
            data["investigation"] = investigation
        if session_id is not None:
            data["session_id"] = session_id
        spec = PlanSpec.model_validate(data)
    except (ValueError, ValidationError) as exc:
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
@click.option(
    "--state",
    "states",
    multiple=True,
    type=click.Choice(PLAN_STATES),
    help="Only plans in this state (repeatable).",
)
@click.option("--since", default=None, help="ISO 8601 timestamp; plans created at or after it.")
@click.option("--investigation", default=None, help="Only plans of this investigation slug.")
@click.option("--element", default=None, help="Only plans containing this element (e.g. Au).")
@click.option("--query", default=None, help="Substring match over investigation, formulas, notes.")
@click.option("--task-id", default=None, help="Only plans containing this task ID.")
@click.option(
    "--limit",
    default=CHAINS_DEFAULT_LIMIT,
    type=click.IntRange(min=1, max=CHAINS_MAX_LIMIT),
    show_default=True,
)
@click.pass_context
def list_plans(
    ctx: click.Context,
    active: bool,
    states: tuple[str, ...],
    since: str | None,
    investigation: str | None,
    element: str | None,
    query: str | None,
    task_id: str | None,
    limit: int,
) -> None:
    """List plans, newest first."""
    _run(
        ctx,
        "agent",
        lambda client: client.list_chains(
            states=list(states) if states else None,
            task_id=task_id,
            since=since,
            active=active,
            investigation=investigation,
            element=element,
            query=query,
            limit=limit,
        ),
    )


@main.command()
@click.argument("uuid")
@click.pass_context
def result(ctx: click.Context, uuid: str) -> None:
    """Fetch one result envelope by node or process UUID."""
    _run(ctx, "agent", lambda client: client.get_result(uuid))


@main.command()
@click.argument("uuid")
@click.argument("name")
@click.option(
    "--param", "params", multiple=True, metavar="KEY=VALUE", help="View parameter (repeatable)."
)
@click.pass_context
def view(ctx: click.Context, uuid: str, name: str, params: tuple[str, ...]) -> None:
    """Render one view of a result, named as listed in its views."""
    values = dict(_parse_param(item) for item in params) or None
    _run(ctx, "agent", lambda client: client.get_view(uuid, name, values))


@main.command()
@click.argument("plan_id")
@click.pass_context
def advance(ctx: click.Context, plan_id: str) -> None:
    """Submit the plan's next step if it is due (agent token)."""
    _run(ctx, "agent", lambda client: client.advance(plan_id))


@main.command()
@click.option("--plan", "plan_id", default=None, help="Only the events of this plan.")
@click.option(
    "--after",
    default=0,
    type=click.IntRange(min=0),
    show_default=True,
    help="Return events with a seq above this (the next_after of the previous page).",
)
@click.option(
    "--limit",
    default=EVENTS_DEFAULT_LIMIT,
    type=click.IntRange(min=1, max=EVENTS_MAX_LIMIT),
    show_default=True,
)
@click.pass_context
def events(ctx: click.Context, plan_id: str | None, after: int, limit: int) -> None:
    """List events in seq order, across all plans or for one plan with --plan."""
    if plan_id is None:
        _run(ctx, "agent", lambda client: client.events(after=after, limit=limit))
    else:
        _run(ctx, "agent", lambda client: client.plan_events(plan_id, after=after, limit=limit))


@main.command()
@click.pass_context
def capabilities(ctx: click.Context) -> None:
    """Show the workspace, policy mode, allowed actions, approval rule per transport and limits."""
    _run(ctx, "agent", lambda client: client.capabilities())


@main.command("create-investigation")
@click.argument("slug")
@click.option("--goal", default="", help="What the investigation is for.")
@click.option("--session", "session_id", default=None, help="Your session id.")
@click.pass_context
def create_investigation(ctx: click.Context, slug: str, goal: str, session_id: str | None) -> None:
    """Create an investigation."""
    spec = _model(InvestigationSpec, slug=slug, goal=goal, session_id=session_id)
    _run(ctx, "agent", lambda client: client.create_investigation(spec))


@main.command("list-investigations")
@click.pass_context
def list_investigations(ctx: click.Context) -> None:
    """List investigations, oldest first."""
    _run(ctx, "agent", lambda client: client.list_investigations())


@main.command("get-investigation")
@click.argument("slug")
@click.pass_context
def get_investigation(ctx: click.Context, slug: str) -> None:
    """Show one investigation."""
    _run(ctx, "agent", lambda client: client.get_investigation(slug))


@main.command("update-investigation")
@click.argument("slug")
@click.option("--goal", default=None, help="New goal.")
@click.option("--status", type=click.Choice(get_args(InvestigationStatus)), default=None)
@click.option("--session", "session_id", default=None, help="Your session id.")
@click.pass_context
def update_investigation(
    ctx: click.Context, slug: str, goal: str | None, status: str | None, session_id: str | None
) -> None:
    """Change an investigation's goal or status."""
    update = _model(InvestigationUpdate, goal=goal, status=status, session_id=session_id)
    _run(ctx, "agent", lambda client: client.update_investigation(slug, update))


@main.command("session-start")
@click.argument("investigation")
@click.option("--harness", required=True, help="The agent harness, e.g. opencode.")
@click.option("--harness-version", default="")
@click.option("--model", default="")
@click.option("--skill", "skills", multiple=True, metavar="NAME=VERSION", help="Repeatable.")
@click.option("--mcp", "mcp_servers", multiple=True, metavar="NAME=VERSION", help="Repeatable.")
@click.option("--goal", default=None, help="What the session is for.")
@click.pass_context
def session_start(
    ctx: click.Context,
    investigation: str,
    harness: str,
    harness_version: str,
    model: str,
    skills: tuple[str, ...],
    mcp_servers: tuple[str, ...],
    goal: str | None,
) -> None:
    """Start a session in an investigation and print its session_id."""
    start = _model(
        SessionStart,
        investigation=investigation,
        harness=harness,
        harness_version=harness_version,
        model=model,
        skills=dict(_parse_param(item, "--skill") for item in skills),
        mcp=dict(_parse_param(item, "--mcp") for item in mcp_servers),
        goal=goal,
    )
    _run(ctx, "agent", lambda client: client.session_start(start))


@main.command("session-end")
@click.argument("session_id")
@click.option(
    "--transcript",
    "transcript_file",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Transcript to store: JSONL of {role, content, tool?} lines, or plain text.",
)
@click.pass_context
def session_end(ctx: click.Context, session_id: str, transcript_file: str | None) -> None:
    """End a session, storing its transcript if given."""
    transcript = Path(transcript_file).read_text() if transcript_file else None
    _run(ctx, "agent", lambda client: client.session_end(session_id, transcript))


@main.command("what-changed")
@click.argument("investigation")
@click.option(
    "--after",
    "after_seq",
    default=0,
    type=click.IntRange(min=0),
    show_default=True,
    help="Return events with a seq above this (the next_after of the previous page).",
)
@click.option(
    "--limit",
    default=EVENTS_DEFAULT_LIMIT,
    type=click.IntRange(min=1, max=EVENTS_MAX_LIMIT),
    show_default=True,
)
@click.option(
    "--session",
    "session_id",
    default=None,
    help="Your session id; polling with it keeps the session from timing out.",
)
@click.pass_context
def what_changed(
    ctx: click.Context, investigation: str, after_seq: int, limit: int, session_id: str | None
) -> None:
    """List the events of one investigation in seq order."""
    _run(
        ctx,
        "agent",
        lambda client: client.what_changed(
            investigation, after_seq=after_seq, limit=limit, session_id=session_id
        ),
    )


@main.command()
@click.argument("plan_id")
@click.pass_context
def approve(ctx: click.Context, plan_id: str) -> None:
    """Approve a proposed plan (prompts for the approver token and your name)."""
    _run(
        ctx,
        "approver",
        lambda client, name: client.approve(plan_id, approver_name=name),
        named=True,
    )


@main.command("continue")
@click.argument("plan_id")
@click.option("--override", "override_flags", multiple=True, help="Flag to override (repeatable).")
@click.pass_context
def continue_plan(ctx: click.Context, plan_id: str, override_flags: tuple[str, ...]) -> None:
    """Continue a paused plan (prompts for the approver token and your name). On a pause because
    a step differs from what was approved, this approves it again under your name."""
    flags = list(override_flags) or None
    _run(
        ctx,
        "approver",
        lambda client, name: client.continue_(plan_id, override_flags=flags, approver_name=name),
        named=True,
    )


@main.command()
@click.argument("plan_id")
@click.pass_context
def stop(ctx: click.Context, plan_id: str) -> None:
    """Stop a plan and kill its running step (prompts for the approver token)."""
    _run(ctx, "approver", lambda client: client.stop(plan_id))


@main.command()
@click.pass_context
def reload(ctx: click.Context) -> None:
    """Reload tasks, views and the policy in the running service (prompts for the approver token).

    Picks up a newly installed plugin, an edited task manifest in tasks_dir and an edited policy
    file. A plan that was approved for a task that has since changed pauses at its next advance.
    The operator config is not re-read. `kill -HUP <pid>` on the service does the same.
    """
    _run(ctx, "approver", lambda client: client.reload())


@main.command()
@click.pass_context
def mcp(ctx: click.Context) -> None:
    """Serve the agent tools over stdio, proxying to the HTTP API with the agent token."""
    from aiida_tasks.transports.mcp import mcp_stdio_main

    settings = _settings(ctx)
    client = make_client(settings, _tokens(settings).agent)
    mcp_stdio_main(client)


@main.group()
def token() -> None:
    """The agent token file."""


@token.command("generate")
@click.option("--show", is_flag=True, help="Print the token. Never printed otherwise.")
@click.pass_context
def token_generate(ctx: click.Context, show: bool) -> None:
    """Create the agent token file at its configured path, if it is missing."""
    settings = _settings(ctx)
    path = settings.agent_token_file
    created = _write_token_file(path)
    payload: dict[str, Any] = {"path": str(path), "created": created}
    if show:
        payload["token"] = path.read_text().strip()
    _emit(ctx, payload)


@main.command("approver-token")
@click.option(
    "--config",
    "config_file",
    type=click.Path(dir_okay=False, exists=True),
    default=None,
    help="Config YAML to update in place with the new approver_token_sha256.",
)
def approver_token(config_file: str | None) -> None:
    """Create an approver token: print it once, with the SHA-256 line the config needs.

    The server stores only the hash. Keep the token away from agents; it is typed at the
    `approve`, `continue` and `stop` prompts and on the approval page. Replacing the hash in
    the config revokes the old token (restart the service to apply it). Refuses unless stdout is a
    terminal, so the token never lands in a log, a pipe or a file.
    """
    if not _stdout_is_tty():
        raise click.ClickException(
            "approver-token prints the token and needs an interactive terminal: run it with a "
            "TTY (docker compose run --rm -it service aiida-tasks approver-token --config "
            "/config/config.yaml), not through a pipe, a redirect or a log"
        )
    approver = generate_token()
    digest = hash_token(approver)
    if config_file is not None:
        _set_config_key(Path(config_file), "approver_token_sha256", digest)
        click.echo(f"updated approver_token_sha256 in {config_file}", err=True)
    else:
        click.echo("put the line below in the config as is; the token is shown only once", err=True)
    click.echo(approver)
    click.echo(f"approver_token_sha256: {digest}")


@main.command("init-config")
@click.option(
    "--dir",
    "config_dir",
    type=click.Path(file_okay=False),
    default=str(DEFAULT_CONFIG_PATH.parent),
    show_default=True,
)
@click.option("--force", is_flag=True, help="Overwrite an existing config.yaml and policy.yaml.")
@click.option(
    "--from-profile",
    "from_profile",
    is_flag=False,
    flag_value="",
    default=None,
    metavar="[PROFILE]",
    help="Inspect an existing AiiDA profile (default profile when omitted) and generate "
    "config.yaml and policy.yaml from its computers and codes.",
)
@click.option(
    "--target",
    "targets",
    multiple=True,
    metavar="TARGET=COMPUTER",
    help="Map a task target name to a computer label (with --from-profile; repeatable).",
)
@click.option(
    "--tasks-dir",
    "tasks_dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Directory of YAML task manifests to include in --from-profile discovery "
    "(also written to config.yaml).",
)
@click.pass_context
def init_config(
    ctx: click.Context,
    config_dir: str,
    force: bool,
    from_profile: str | None,
    targets: tuple[str, ...],
    tasks_dir: str | None,
) -> None:
    """Write config.yaml and policy.yaml into a directory, and create a missing agent token file.

    The config carries a placeholder approver hash; set a real one with `approver-token`.
    With --from-profile the targets and the enabled tasks come from the profile's computers and
    codes instead of the example presets.
    """
    if from_profile is None and (targets or tasks_dir is not None):
        raise click.UsageError("--target and --tasks-dir require --from-profile")
    target_map = dict(_parse_param(item, "--target") for item in targets) or None
    resolved_tasks_dir = Path(tasks_dir).expanduser().absolute() if tasks_dir is not None else None
    base = Path(config_dir).expanduser().absolute()
    config_path = base / "config.yaml"
    policy_path = base / "policy.yaml"
    write_config = force or not config_path.exists()
    write_policy = force or not policy_path.exists()
    discovery = None
    config_text = ""
    policy_text = ""
    if write_config or write_policy:
        if from_profile is None:
            config_text = _config_text(base, os.environ.get(PROFILE_ENV) or DEFAULT_PROFILE)
            policy_text = _preset_text("policy.example.yaml")
        else:
            from aiida_tasks.discover import (
                discover_profile,
                render_config_yaml,
                render_policy_yaml,
            )

            try:
                discovery = discover_profile(
                    from_profile or None,
                    tasks_dir=resolved_tasks_dir,
                    target_map=target_map,
                )
            except Exception as exc:
                raise click.ClickException(str(exc)) from exc
            config_text = render_config_yaml(discovery, base)
            policy_text = render_policy_yaml(discovery)
    base.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    if write_config:
        config_path.write_text(config_text)
        written.append(str(config_path))
    if write_policy:
        policy_path.write_text(policy_text)
        written.append(str(policy_path))
    settings = load_settings(config_path)
    agent = {
        "path": str(settings.agent_token_file),
        "created": _write_token_file(settings.agent_token_file),
    }
    payload: dict[str, Any] = {
        "config": str(config_path),
        "written": written,
        "tokens": {"agent": agent},
    }
    if discovery is not None:
        payload["discovery"] = discovery.summary()
    _emit(ctx, payload)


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
    """Check the config, tokens, tasks, policy, profile, daemon, broker, target codes and tasks."""
    checks = _doctor_checks(ctx.obj["config"])
    if ctx.obj["pretty"]:
        click.echo(_table(checks))
    else:
        click.echo(json.dumps(checks, indent=None))
    if not all(item["ok"] for item in checks):
        ctx.exit(1)


@main.command()
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False),
    default=None,
    help="Write the document to this file instead of stdout.",
)
def openapi(output_path: str | None) -> None:
    """Print the HTTP API's OpenAPI document (JSON, keys sorted). Needs no config or profile."""
    from aiida_tasks.transports.http import openapi_document

    text = json.dumps(openapi_document(), indent=2, sort_keys=True) + "\n"
    if output_path is None:
        click.echo(text, nl=False)
    else:
        Path(output_path).write_text(text, encoding="utf-8")


@main.command()
@click.option(
    "--install",
    "install_dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Write <DIR>/aiida-tasks/SKILL.md, for a skills directory such as ~/.agents/skills.",
)
def skill(install_dir: str | None) -> None:
    """Print the runtime skill that teaches an agent to use aiida-tasks, or install it.

    Needs no config or profile.
    """
    text = SKILL_FILE.read_text(encoding="utf-8")
    if install_dir is None:
        click.echo(text, nl=False)
        return
    target = Path(install_dir).expanduser() / SKILL_FILE.parent.name / SKILL_FILE.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    click.echo(str(target))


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


def _stdin_is_tty() -> bool:
    return sys.stdin.isatty()


def _stdout_is_tty() -> bool:
    return sys.stdout.isatty()


def _prompt_approver_token() -> str:
    """Read the approver token from the terminal. Refuses when stdin is not a TTY, so a script or
    an agent's shell cannot supply it through a pipe, a file or the environment."""
    if not _stdin_is_tty():
        raise click.ClickException(
            "approve, continue and stop need an interactive terminal: the approver token is "
            "typed at a prompt and is never read from a file, a pipe or the environment"
        )
    value = getpass.getpass("approver token: ").strip()
    if not value:
        raise click.ClickException("no approver token entered")
    return value


def _prompt_approver_name() -> str:
    """Ask who is approving. Free text until accounts exist; empty keeps the default."""
    name = click.prompt("approver name", default=DEFAULT_APPROVER_NAME).strip()
    return name or DEFAULT_APPROVER_NAME


def _run(
    ctx: click.Context, principal: str, call: Callable[..., Any], *, named: bool = False
) -> None:
    """Call the API with the principal's token, print the result, exit 1 on a TaskError.

    With `named`, `call` also takes the approver's name, asked for after the token."""
    name = None
    if principal == "approver":
        token_value = _prompt_approver_token()
        if named:
            name = _prompt_approver_name()
        settings = _settings(ctx)
    else:
        settings = _settings(ctx)
        token_value = _tokens(settings).agent
    client = make_client(settings, token_value)
    try:
        result_value = call(client, name) if named else call(client)
    except TaskError as exc:
        click.echo(_dumps({"errors": exc.issues}, ctx), err=True)
        ctx.exit(1)
    except httpx.HTTPError as exc:
        raise click.ClickException(f"cannot reach {settings.base_url}: {exc}") from exc
    _emit(ctx, result_value)


def _parse_param(item: str, hint: str = "--param") -> tuple[str, str]:
    key, sep, value = item.partition("=")
    if not sep or not key:
        raise click.BadParameter(f"expected KEY=VALUE, got {item!r}", param_hint=hint)
    return key, value


def _model(cls: type[BaseModel], /, **values: Any) -> Any:
    try:
        return cls.model_validate(values)
    except ValidationError as exc:
        raise click.ClickException(str(exc)) from exc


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


def _set_config_key(path: Path, key: str, value: str) -> None:
    """Set a top-level scalar key in a YAML file in place, keeping the rest of the text."""
    text = path.read_text()
    line = f"{key}: {json.dumps(value)}"
    text, count = re.subn(rf"^{key}:.*$", lambda _: line, text, flags=re.M)
    if count == 0:
        text = text.rstrip("\n") + f"\n{line}\n"
    path.write_text(text)


def _config_text(base: Path, profile: str) -> str:
    """The example config with profile, plan DB, policy and token paths set under `base`."""
    text = _preset_text("config.example.yaml")
    values = {
        "profile": profile,
        "plan_db": str(base / "plans.sqlite"),
        "policy_path": str(base / "policy.yaml"),
        "agent_token_file": str(base / "agent.token"),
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
    add("config", True, str(config_path or os.environ.get(CONFIG_ENV) or DEFAULT_CONFIG_PATH))
    try:
        inline = settings.effective_approval_mode == "elicitation"
        placeholder = settings.approver_token_sha256 == PLACEHOLDER_SHA256
        if placeholder and not inline:
            raise ValueError(
                "approver_token_sha256 is the placeholder; run aiida-tasks approver-token"
            )
        load_tokens(settings)
        if placeholder:
            add(
                "tokens",
                True,
                "inline elicitation mode (no approver token required); agent token file is "
                "0600 and non-empty",
            )
        else:
            add("tokens", True, "agent token file is 0600 and non-empty; approver hash is set")
    except (OSError, ValueError) as exc:
        add("tokens", False, str(exc))
    registry = Registry(tasks_dir=settings.tasks_dir)
    for key, reason in sorted(registry.delisted.items()):
        add(f"task {key}", False, f"delisted: {reason}")
    for key, reason in sorted(registry.skipped.items()):
        add(f"task {key}", True, f"skipped: {reason}")
    summary = f"{len(registry.list())} loaded"
    if registry.skipped:
        summary += f", {len(registry.skipped)} skipped"
    add("tasks", True, summary)
    policy = _doctor_policy(settings, registry, add)
    try:
        from aiida import load_profile

        load_profile(settings.profile)
        add("profile", True, settings.profile)
    except Exception as exc:
        add("profile", False, f"{type(exc).__name__}: {exc}")
        return checks
    _aiida_checks(settings, registry, policy, add)
    return checks


def _doctor_policy(
    settings: Settings, registry: Registry, add: Callable[[str, bool, str], None]
) -> Policy | None:
    try:
        policy = Policy.load(settings.policy_path)
    except Exception as exc:
        add("policy", False, f"{type(exc).__name__}: {exc}")
        return None
    add("policy", True, f"{len(policy.tasks)} task version(s)")
    problems = policy.problems(registry)
    add("policy consistency", not problems, "; ".join(problems) or "matches the loaded tasks")
    return policy


def _aiida_checks(
    settings: Settings,
    registry: Registry,
    policy: Policy | None,
    add: Callable[[str, bool, str], None],
) -> None:
    from aiida.manage import get_manager

    from aiida_tasks.execution import daemon_probe_for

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
    _code_checks(settings, add)
    _target_checks(settings, registry, add)


def _code_checks(settings: Settings, add: Callable[[str, bool, str], None]) -> None:
    probed: dict[str, tuple[bool, str]] = {}
    for target in settings.targets.values():
        for role, label in sorted(target.codes.items()):
            if label not in probed:
                probed[label] = _probe_code(label)
            ok, detail = probed[label]
            add(f"code {target.name}/{role}", ok, detail)


def _probe_code(label: str) -> tuple[bool, str]:
    from aiida import orm

    try:
        code = orm.load_code(label)
    except Exception as exc:
        return False, f"{label}: {type(exc).__name__}: {exc}"
    computer = code.computer
    if not computer.is_configured:
        return False, f"{label}: computer {computer.label} is not configured"
    if computer.transport_type == "core.local":
        return True, f"{label}: present, local computer configured"
    from aiida_tasks.compute import probe_computer

    passed, _report = probe_computer(computer.label)
    return passed, f"{label}: connection test {'passed' if passed else 'failed'}"


def _target_checks(
    settings: Settings, registry: Registry, add: Callable[[str, bool, str], None]
) -> None:
    """Each task on each target it may run on: missing role codes and preflight errors, the
    same reasons `search_tasks` reports as `unavailable`."""
    for task in registry.list():
        for target in settings.targets.values():
            if target.name not in task.targets:
                continue
            issues: list[Issue] = role_issues(task, target)
            try:
                issues += task.preflight(target)
            except Exception as exc:
                issues.append(
                    Issue(code="preflight_raised", message=f"{type(exc).__name__}: {exc}")
                )
            errors = [issue.message for issue in issues if issue.severity == "error"]
            add(
                f"task {task.id}@{task.version} on {target.name}",
                not errors,
                "; ".join(errors) or "ready",
            )


def _table(checks: list[dict[str, Any]]) -> str:
    width = max((len(item["check"]) for item in checks), default=5)
    lines = [f"{'check'.ljust(width)}  status  detail"]
    for item in checks:
        status = "OK" if item["ok"] else "FAIL"
        lines.append(f"{item['check'].ljust(width)}  {status.ljust(6)}  {item['detail']}")
    return "\n".join(lines)
