"""Assembles the running service from Settings: worker, policy, plans, core and transports."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import subprocess
from collections.abc import AsyncIterator, Callable, Mapping
from importlib.metadata import PackageNotFoundError, requires, version
from typing import Any

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from aiida_tasks.auth import Tokens
from aiida_tasks.config import Settings

ALLOWED_HOSTS_ENV = "AIIDA_TASKS_ALLOWED_HOSTS"
RECONCILE_INTERVAL_S = 30
MD_TASK_ID = "md.mlip.v1"
JANUS_DIST = "janus-core"
MLIP_DIST = "aiida-mlip"
JANUS_CHECK_TIMEOUT_S = 120
VERSION_PATTERN = re.compile(r"(\d+\.\d+(?:\.\d+)?[^\s]*)")

log = logging.getLogger(__name__)

Runner = Callable[..., subprocess.CompletedProcess[str]]


def build_service(settings: Settings, *, skip_janus_check: bool = False) -> tuple[Any, Any, Any]:
    """Return (core, app, reconciler). The caller starts and stops the reconciler.

    Holds the AiiDA profile on the worker thread. Unless `skip_janus_check`, compares the janus
    version in the janus image with aiida-mlip's requirement and blocks `md.mlip.v1` on mismatch.
    """
    from aiida_tasks.auth import load_tokens
    from aiida_tasks.core import AiidaTasks
    from aiida_tasks.plans import PlanStore
    from aiida_tasks.policy import Policy
    from aiida_tasks.reconciler import Reconciler
    from aiida_tasks.registry import Registry
    from aiida_tasks.worker import AiiDAWorker

    worker = AiiDAWorker()
    worker.load_profile(settings.profile)
    tokens = load_tokens(settings)
    policy = Policy.load(settings.policy_path)
    settings.plan_db.parent.mkdir(parents=True, exist_ok=True)
    core = AiidaTasks(
        settings,
        registry=Registry(),
        policy=policy,
        store=PlanStore(settings.plan_db),
        worker=worker,
    )
    if not skip_janus_check:
        apply_janus_gate(core, worker, settings)
    app = assemble_app(core, tokens, allowed_hosts_from_env())
    reconciler = Reconciler(core, interval_seconds=RECONCILE_INTERVAL_S)
    return core, app, reconciler


def apply_janus_gate(
    core: Any, worker: Any, settings: Settings, runner: Runner = subprocess.run
) -> bool:
    """Run the janus check on the worker. On any failure, block `md.mlip.v1` and log why.

    Never raises: a missing Docker engine or an unexpected error blocks the MD task, and the
    rest of the service keeps running. Returns whether the check passed.
    """
    try:
        ok, message = worker.run(check_janus_version, settings, runner=runner)
    except Exception as exc:
        ok, message = False, f"janus check raised {type(exc).__name__}: {exc}"
    if not ok:
        log.warning("blocking %s: %s", MD_TASK_ID, message)
        core.block_task(MD_TASK_ID, message)
    return ok


def assemble_app(core: Any, tokens: Tokens, allowed_hosts: list[str] | None = None) -> Any:
    """The HTTP app with the MCP app mounted at /mcp and both lifespans run.

    A parent app does not run a mounted sub-app's lifespan, and the MCP session manager starts in
    that lifespan, so the parent's lifespan enters it.
    """
    from aiida_tasks.adapters.http import create_app
    from aiida_tasks.adapters.mcp import mounted_app

    app = create_app(core, tokens)
    mcp_app = mounted_app(core, tokens, allowed_hosts)
    app.mount("/mcp", mcp_app)
    http_lifespan = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(app_: Any) -> AsyncIterator[None]:
        async with http_lifespan(app_):
            async with mcp_app.router.lifespan_context(mcp_app):
                yield

    app.router.lifespan_context = lifespan
    return app


def allowed_hosts_from_env(environ: Mapping[str, str] | None = None) -> list[str] | None:
    """Extra Host values from AIIDA_TASKS_ALLOWED_HOSTS (comma-separated), or None if unset."""
    raw = (os.environ if environ is None else environ).get(ALLOWED_HOSTS_ENV, "")
    hosts = [host.strip() for host in raw.split(",") if host.strip()]
    return hosts or None


def check_janus_version(settings: Settings, runner: Runner = subprocess.run) -> tuple[bool, str]:
    """Run `janus --version` in the janus image and compare it with aiida-mlip's requirement.

    Calls the docker CLI directly, not the code's engine_command, which aiida-core shell-quotes.
    Returns (ok, message). Needs the AiiDA profile loaded on the calling thread.
    """
    from aiida import orm
    from aiida.common.exceptions import NotExistent

    label = settings.codes.get("janus")
    if label is None:
        return False, "no janus code in the config's codes"
    try:
        code = orm.load_code(label)
    except NotExistent:
        return False, f"janus code {label!r} does not exist in the AiiDA profile"
    if not isinstance(code, orm.ContainerizedCode):
        return False, f"janus code {label!r} is not a containerized code"
    try:
        required = _janus_requirement()
    except RuntimeError as exc:
        return False, str(exc)
    image = code.image_name
    cmd = ["docker", "run", "--rm", image, str(code.filepath_executable), "--version"]
    try:
        result = runner(cmd, capture_output=True, text=True, timeout=JANUS_CHECK_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"could not run {' '.join(cmd)}: {exc}"
    output = f"{result.stdout}\n{result.stderr}"
    if result.returncode != 0:
        return False, f"{' '.join(cmd)} exited {result.returncode}: {output.strip()}"
    match = VERSION_PATTERN.search(output)
    if match is None:
        return False, f"no version number in the output of {' '.join(cmd)}: {output.strip()}"
    found = match.group(1)
    try:
        found_version = Version(found)
    except ValueError:
        return False, f"unparseable janus version {found!r} from image {image!r}"
    mlip_version = version(MLIP_DIST)
    if found_version not in required:
        return False, (
            f"janus-core {found} in image {image!r} does not satisfy {MLIP_DIST} {mlip_version}'s "
            f"requirement {required}; rebuild the janus image with a matching janus-core"
        )
    return True, f"janus-core {found} in image {image!r} satisfies {required}"


def _janus_requirement() -> SpecifierSet:
    try:
        lines = requires(MLIP_DIST) or []
    except PackageNotFoundError as exc:
        raise RuntimeError(
            f"{MLIP_DIST} is not installed, so the janus pin cannot be read"
        ) from exc
    for line in lines:
        req = Requirement(line)
        if req.name == JANUS_DIST and req.marker is None:
            return req.specifier
    raise RuntimeError(f"{MLIP_DIST} declares no unconditional {JANUS_DIST} requirement")
