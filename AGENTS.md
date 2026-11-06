# aiida-tasks

Prototype of the service in `docs/handoff.md` (read it; section numbers below refer to it).
Everything runs in containers. **Never install anything on the host** (no pip/uv/venv/brew).
Never push to GitHub.

## Running things

```bash
make build                      # builds aiida-tasks-dev:latest (needs the two local plugin checkouts)
podman run --rm -v $PWD:/app aiida-tasks-dev:latest pytest -q tests/test_x.py
podman run --rm -v $PWD:/app aiida-tasks-dev:latest ruff check src tests   # if ruff is missing: uv pip install --system ruff inside a throwaway container run
```

The host repo is bind-mounted over `/app`; the install is editable, so new `.py` files are picked
up without a rebuild. New entry points or dependencies need `make build`. Podman machine has 2GiB
RAM: unit tests only, use the in-process `aiida_profile` fixture (`aiida.tools.pytest_fixtures`,
sqlite backend, no broker). Do not start RabbitMQ/Postgres in tests.
The image is arm64 on the Mac. The bundled FEFF binary is x86_64-only, so real FEFF cannot run
there; tests use a fake FEFF script as aiida-feff's own tests do (`tests/test_ensemble_run.py` in
`/opt/aiida-feff`).

## Style

Python 3.12, ruff `E,F,I`, line length 100, snake_case, domain modules (no `utils.py`), factual
docstrings, comments only where non-obvious. Pydantic models live in `models.py`. One clear API: no
compat shims. Tests assert behaviour, not text.

## Module map and ownership (`src/aiida_tasks/`)

| Module | Role |
|---|---|
| `models.py`, `tasks/base.py` | the shared contract. Do not change signatures without telling the coordinator. |
| `config.py` | `Settings` (pydantic) loaded from the YAML at `$AIIDA_TASKS_CONFIG` (default `~/.config/aiida-tasks/config.yaml`): `profile`, `plan_db`, `policy_path`, `agent_token_file`, `approver_token_file`, `base_url`, `codes: {role: code_label}` (roles `janus`, `feff`, `python`, `pw`), `mp_api_key_env`, `daemon_check: bool`. `load_settings(path=None)`. |
| `auth.py` | `load_tokens(settings)`, `authenticate(authorization_header) -> "agent"|"approver"|None`, constant-time compare, files must be mode 0600 (refuse otherwise). The approver token is also accepted for agent operations. `generate_token()`. |
| `worker.py` | `AiidaWorker`: ONE thread; `run(fn, *args, **kw)` runs `fn` on it and returns/raises. `load_profile` is called on that thread. All AiiDA access goes through it. |
| `registry.py` | `Registry`: loads entry-point group `aiida_tasks.tasks`; a broken task is delisted and logged, never fatal. `get(task_id, version=None)`, `list()`, `taskset_hash` (sha256 of sorted `id:version`), `delisted: dict[id, error]`. |
| `policy.py` | `Policy` from YAML (handoff section 8). `check_step(task_id, target, inputs_model, prediction) -> list[Issue]` (hard gates are `severity="error"`: max_natoms, max_steps, max_feff_jobs, target allowed, model licence/`hosted_use_allowed`), `default_target(task_id)`, `describe()`. `hosted` flag in Policy decides if `hosted_use_allowed: false` models are blocked (default: blocked). |
| `structure.py` | `ResolvedStructure(atoms: ase.Atoms, source: dict, summary: dict)`; `resolve_structure(source: dict, supercell=(1,1,1), *, mp_fetcher=None, uuid_loader=None)` raises `TaskError`; rejects partial occupancy/disorder, empty, non-3D; `summary` has `formula, natoms, cell, pbc, supercell`; `to_structure_data(resolved) -> aiida StructureData` (unstored; keeps atom order). MP fetch uses httpx to `https://api.materialsproject.org/materials/summary/?material_ids=...&_fields=structure` with header `X-API-KEY`, injectable. |
| `plans.py` | `PlanStore` over stdlib `sqlite3` (see below). |
| `status.py` | `derive_status(node) -> str` (handoff section 6, step states) and `derive_plan_state` helpers. |
| `tasks/md_mlip.py` | `MdMlipTask` (`md.mlip.v1`). |
| `tasks/exafs_ensemble.py` | `ExafsEnsembleTask` (`exafs.ensemble.v1`). |
| `tasks/dft_scf.py` | `DftScfTask` (`dft.scf.v1`), Quantum ESPRESSO SCF over aiida-quantumespresso. |
| `core.py` | `AiidaTasks`: the Python API (`search_tasks, propose_run, approve, check, advance, list_chains, get_result, continue_, stop`) + `reconciler.py`. |
| `adapters/http.py`, `adapters/mcp.py`, `adapters/cli.py`, `approve_page.html` | thin transports. |
| `presets/*.yaml` | compute presets, example policy, example config. |

### PlanStore (stdlib sqlite3, one file, WAL, single writer)

`PlanStore(path)`; `create(plan: PlanRecord)`, `get(plan_id) -> PlanRecord | None`,
`update(plan_id, **fields)`, `list(states=None, task_id=None, since=None) -> list[PlanRecord]`,
`add_event(plan_id, kind, detail: dict)`, `events(plan_id)`. `PlanRecord` (dataclass): `plan_id,
state, created, correlation_id, spec (PlanSpec json), resolved (list of ResolvedStep json),
structure (resolved-structure source+summary json), taskset_hash, step_pids: list[str|None]
(process_uuid per step), approved_at, approved_flags_overridden: list, stop_requested: bool,
pause_reason, superseded_by, supersedes`. JSON columns are (de)serialised inside the store.
Plan IDs: `plan_` + 12 hex.

## Conventions the tasks must follow (handoff section 6)

- `id`/`version` from the plugin's exported `TASK_ID` where it exists (`aiida_feff.summary.TASK_ID`).
- Validate AiiDA-side with `process_class.spec().inputs.validate(...)`; writes nothing.
- Units come from `Task.units`; every headline value is `{"value","unit","cite"}` with
  `cite = "<task_id> pk=<pk>"`.
- Tasks never submit and never store nodes (the builder may hold unstored nodes).
- The daemon env must never import torch/mace/janus calculators. `import janus_core` of the CLI
  entry is not needed; the MD task only builds aiida-mlip inputs.

## Rules for implementation subagents

Read `AGENTS.md`, `models.py`, `tasks/base.py`, and the relevant parts of `docs/handoff.md` first.
Do not edit files owned by other modules; `models.py` / `tasks/base.py` signatures are fixed (if you
think one must change, don't change it, describe the needed change in your report). Run at most ONE
test container at a time (exit 137 = OOM: retry once, then report). Write focused pytest tests for
your modules, make them pass, run ruff on your files. Don't ask the user questions. On a
significant problem (contract can't be satisfied, a plugin API differs from the handoff, an arm64
issue) STOP and report precisely rather than improvising. Final report <= 30 lines: files written,
public API actually implemented, test results, deviations/assumptions, decisions needed.
`tests/conftest.py` with `pytest_plugins = ["aiida.tools.pytest_fixtures"]` is created by whichever
agent gets there first; check right before writing, and leave it if it exists.

## Transport design (deviation from handoff section 4, deliberate for the prototype)

One service process holds the AiiDA profile (so plan writes stay serialised on one worker thread).
- `adapters/http.py`: `create_app(core, tokens) -> FastAPI`. Bearer auth. Routes: `POST /search_tasks`,
  `POST /propose_run`, `GET /plans/{id}` (= check), `GET /plans?states=&task_id=&since=&active=`,
  `GET /results/{uuid}`, approver-only `POST /plans/{id}/approve|continue|stop`, `GET /health`,
  `GET /approve/{plan_id}` (approval page, no auth to load; the person pastes the approver token
  into the page, which calls the approver routes with it), `GET /openapi.json`. Errors: `ErrorResponse`.
- `client.py`: `TasksClient(base_url, token)` mirroring the core method names
  (`search_tasks, propose_run, check, list_chains, get_result, approve, continue_, stop`), returns the
  same pydantic models, raises `TaskError` from `ErrorResponse`.
- `adapters/mcp.py`: `build_mcp(backend) -> FastMCP` exposing ONLY search_tasks, propose_run, check,
  list_chains, get_result (never approver ops). `backend` is the core or a `TasksClient` (duck-typed).
  Mounted by `serve` at `/mcp` (streamable HTTP, agent token); `aiida-tasks mcp` runs it over stdio
  proxying to the HTTP API with the agent token.
- `adapters/cli.py` (click) talks to the service via `TasksClient`, except admin commands that
  run in-process (`serve`, `token`, `init-config`, `compute`, `doctor`). `approve|continue|stop` read
  the approver token from config. `service.py`: `build_service(settings) -> (core, app, reconciler)`.
- `compute.py`: apply the compute presets (Computers and Codes) with AiiDA's API.

Core API (`core.py`, class `AiidaTasks`), all returning models.py types: `search_tasks(query=None)`,
`propose_run(plan: PlanSpec)`, `approve(plan_id)`, `check(plan_id)`, `advance(plan_id)`,
`continue_(plan_id, override_flags=None)`, `stop(plan_id)`, `list_chains(states=None, task_id=None,
since=None, active=False)`, `get_result(uuid)`, `reconcile()`; `block_task(task_id, reason)`.
`TaskError` carries `.issues` and `.status`.
