# aiida-tasks

Prototype of the service in `docs/handoff.md` (read it; the "Refactor outcome" section at its end is
the current contract). Everything runs in containers. **Never install anything on the host** (no
pip/uv/venv/brew). Never push to GitHub.

## Running things

```bash
make build                      # builds aiida-tasks-dev:latest (needs the two local plugin checkouts)
podman run --rm -v $PWD:/app aiida-tasks-dev:latest pytest -q tests/test_x.py
podman run --rm -v $PWD:/app aiida-tasks-dev:latest ruff check src tests   # if ruff is missing: uv pip install --system ruff inside a throwaway container run
make openapi                    # regenerates docs/openapi.json; commit it with every API change
```

The host repo is bind-mounted over `/app`; the install is editable, so new `.py` files are picked
up without a rebuild. New entry points, entry-point groups or dependencies need `make build`. Podman
machine has 2GiB RAM: unit tests only, use the in-process `aiida_profile` fixture
(`aiida.tools.pytest_fixtures`, sqlite backend, no broker). Do not start RabbitMQ/Postgres in tests.
The image is arm64 on the Mac. The bundled FEFF binary is x86_64-only, so real FEFF cannot run
there; tests use a fake FEFF script as aiida-feff's own tests do (`tests/test_ensemble_run.py` in
`/opt/aiida-feff`).

## Style

Python 3.12, ruff `E,F,I`, line length 100, snake_case, domain modules (no `utils.py`), factual
docstrings, comments only where non-obvious. Pydantic models for wire types live in `models.py`.
One clear API: no compat shims, no migration code, no deprecated aliases (the package is unreleased).
Tests assert behaviour, not text.

## Module map (`src/aiida_tasks/`)

The **kernel** is every module here except `tasks/`, `transports/` and `presets/`. The kernel names no
engine (no MD, MLIP, janus, EXAFS, FEFF, QE, VASP) and no code role. `tests/test_kernel_names.py`
enforces this by scanning the source. Engine knowledge lives in `tasks/` and `presets/`.

| Module | Role |
|---|---|
| `models.py` | Wire types shared by every transport: `PlanSpec`, `StepSpec` (`task_id`, `version` required), `StructureInput` (`MpIdSource`, `CifSource`, `UuidSource`, `StepRef{step, output}`), `NodeRef`, `ResolvedStep` (with its `fingerprint`), `ProposeResponse`, `CheckResponse` (`pause_code`, `queued`, `next_actions`), `NextAction{action, description}`, `Envelope` (with `views`), `NodeDescriptor`, `ViewRef`, `TaskInfo` (with `usage`, `examples`), `ChainSummary`, `PlanEvent` (`seq, plan_id, kind` from `EVENT_KINDS`, `at, detail`), `EventsResponse` (`events, next_after`), `Issue`, `TaskError`, `ErrorResponse`. The enums are `Literal` types (`PlanState`, `StepState`, `PauseCode`, `EventKind`, `StepOutcome`, `Severity`, `NextActionName`); the tuples (`PLAN_STATES`, `STEP_STATES`, `PAUSE_CODES`, `EVENT_KINDS`) are derived with `get_args`, so the OpenAPI document lists them as enums. |
| `task.py` | The plugin contracts: `Task` ABC (with the documentation declarations `usage` and `examples`, and the structure hooks `derive_structure` and `derive_prediction`), `View` ABC, `Prediction`, `PredictedStructure(natoms, cell, symbols)` with `scaled_prediction` (the supercell's prediction), `StepContext`, `BuildContext`. `StepOutcome` is defined in `models.py`. |
| `config.py` | `Settings` from the YAML at `$AIIDA_TASKS_CONFIG` (default `~/.config/aiida-tasks/config.yaml`): `profile`, `plan_db`, `policy_path`, token files, `base_url`, `targets: {name: TargetConfig}`, `mp_api_key_env`, `daemon_check`, `work_dir`, `daemon_heartbeat_file`. `TargetConfig(name, computer, codes{role: label}, resources{role|default: flat options}, max_concurrent)`. `load_settings(path=None)`. |
| `targets.py` | Per-target resolution: `resolve_target` (422 `unknown_target`), `role_issues` (missing role-to-code, names target and role), `load_codes` (AiiDA, worker thread), `resource_options`, `metadata_options` (splits the flat entry into AiiDA's shape and whitelists task overrides). |
| `registry.py` | `Registry` over `aiida_tasks.tasks`: `get(id, version)` (version required), `list()`, `fingerprint(task)`, `distribution(task)`, `taskset_hash` (built from fingerprints), `delisted`. `ViewRegistry` over `aiida_tasks.views`: `get(name)`, `list()`, `for_node(node)`. Duplicate keys delist every claimant. |
| `policy.py` | `Policy` from YAML, keyed `task_id@version`: `load`, `entry(id, version)`, `check_step(task, target, inputs, prediction)` (hard gates, severity error), `default_target(task)`, `describe()`, `problems(registry)` (unknown limit names, unknown allowlists, missing allowlists). |
| `resolved.py` | `ResolvedStructure` (ase.Atoms, source, summary, derivation), `Derivation(atoms, label, parameters)`, `supercell(atoms, repeats)` (None for 1x1x1) and `validate_repeats`. Pure ASE, no AiiDA: the value tasks and the planner pass around. |
| `structure.py` | `resolve_structure(source, derive)` (non-step sources; rejects partial occupancy and disorder; applies the derivation), `resolve_node_structure`, `derive_for` (a task's `derive_structure`, its errors as `derive_failed`), `materialise_structure` and `derived_node` (the kernel-owned derived `StructureData` with provenance, see Conventions), `to_structure_data`, `fetch_mp_structure`, `parse_cif`. |
| `planning.py` | `Planner`: `check(PlanSpec) -> Checked` (issues, resolved steps, pinned spec, structures; stores nothing), `approval_issues`, `materialise`, `search`. Runs `Task.preflight` through `Availability`, a 60 s cache per (task, target). |
| `lifecycle.py` | Pure state transitions over `PlanRecord`: `proposed` (which sets the first `observed`), `check_approvable`, `fingerprint_issues`, paused, resumed, stopped, superseded, `derived_state`, `observation`, `change_detail`, `blocking_flags`, `check_overrides`, `step_verdict`. No AiiDA imports. |
| `plans.py` | `PlanStore` (see below) and `PlanRecord`. |
| `execution.py` | The only module that submits processes: `advance` (submits what is due, then `observe`), `check` (read-only), `observe` (stores the derived snapshot and records `state_changed`), submit with extras, per-target `max_concurrent`, reconcile, `daemon_probe_for(settings)`. |
| `status.py` | `derive_status(node)` and `derive_plan_state`, from AiiDA process state. |
| `guidance.py` | Engine-neutral guidance, the one place its text lives: `next_actions(state, pause_code, delayed, queued)` (on `CheckResponse` and in `state_changed` events) and `render_guide(tasks)` (the MCP prompt, with the lifecycle, the next actions per state and pause code, and the task catalogue). Imports `models` only. |
| `results.py` | `Results(registry, views)`: `get_result`, `envelope(task, node)` (`Task.summarise` plus `views`), `describe_node`, `get_view`. |
| `api.py` | `AiidaTasks(settings, registry, policy, plans, worker, ...)`: the single Python API. Every transport calls it. Returns the `models.py` types. |
| `reconciler.py` | `Reconciler`: the pass every 30 s: `advance` (which also observes) on active plans, delayed reporting, and recovery of processes whose broker tasks were lost. |
| `ops.py` | Data only: `OPERATIONS` (`Operation(name, scope "agent"|"approver", method, path, mcp_name, cli_name)`) and `PAGE_ROUTES`. The only place that says which operations are approver-only. |
| `auth.py` | `load_tokens`, `authenticate`, `permits` (the approver token also satisfies agent operations), constant-time compare, 0600 check, `generate_token`. |
| `worker.py` | `AiiDAWorker`: ONE thread. `run(fn, *args, **kw)` runs `fn` on it and returns or raises. `load_profile` runs on that thread. All AiiDA access goes through it. |
| `service.py` | `build_service(settings) -> (api, app, reconciler)`: assembles the worker, policy, plans, API and transports. |
| `compute.py` | Applies the compute presets (Computers and Codes) with AiiDA's API; per-user SSH configuration and probe. |
| `client.py` | `TasksClient(base_url, token)`: the HTTP client, mirroring the API method names, returning the same models. |
| `transports/` | `http.py` (FastAPI routes generated from `ops.py`; `openapi_document()` builds the schema with no service), `mcp.py` (agent tools and the `aiida_tasks_guide` prompt; no approver operations), `cli.py` (click; the console script `aiida-tasks` is `aiida_tasks.transports.cli:main`; `openapi --output` writes the schema), `approve_page.html`. |
| `tasks/` | Plugin tasks, each one module: `md_mlip.py` (`md.mlip.v1`), `exafs_ensemble.py` (`exafs.ensemble.v1`), `dft_scf.py` (`dft.scf.v1`), `script_shell.py` (`script.shell.v1`, an operator-registered script over aiida-shell's `ShellJob`). `exafs_series.py` is the `series` view of the EXAFS archive. Registered in `pyproject.toml`. |
| `tasks/workchain.py` | `WorkChainTask`: the shared base for tasks over an AiiDA WorkChain (or a single CalcJob, with `options_paths` path `""`, as `script_shell.py` does). A subclass implements `make_builder` and declares `options_paths`, `pinned` and `headlines`; the base applies scheduler options, checks pins, guards `protocol_builder` against unknown overrides and mutable defaults, and builds the envelope. Also `strict_overrides`, `check_pinned`, `HeadlineSpec`. |
| `tasks/qe_common.py` | Quantum ESPRESSO helpers for aiida-quantumespresso workchains: the SSSP family (`PSEUDO_FAMILY`), `pseudo_inputs` (pseudos and cutoffs), `structure_issues` / `symbol_issues`, `preflight_issues`. |
| `presets/` | `config.example.yaml`, `policy.example.yaml`, `compute.yaml`. |

### Tests

| File | What |
|---|---|
| `tests/conftest.py` | `pytest_plugins = ["aiida.tools.pytest_fixtures"]`. |
| `tests/stubs.py` | Stub tasks implementing the `Task` contract with trivial physics, a fake execution and `build_harness`, for kernel tests (planning, lifecycle, approval). |
| `tests/transport_fakes.py` | Duck-typed in-memory stand-in for `AiidaTasks` that records calls, so transports are tested without a profile. |
| `tests/test_kernel_names.py` | The kernel grep test. |
| `tests/test_ops.py`, `tests/test_mcp.py`, `tests/test_http.py` | Parity of the MCP tool set and HTTP routes with `ops.py`; approver routes absent from MCP. |
| `tests/test_openapi.py` | The committed `docs/openapi.json` matches the app (regenerate with `make openapi`); its enums; the `openapi` command. |
| `tests/test_workchain_task.py` | `WorkChainTask` over a fake two-code WorkChain: options per role and path, `options_path_missing`, `unknown_override`, mutable defaults, pins, headlines. Builds only. |
| `tests/test_conformance.py` | The conformance suite, parametrised over every task `Registry()` loads: declarations (ports exist and their types fit, units, fields, fingerprint), `predict` and `build_inputs` on each of the task's `examples`, `preflight`, and the example config and policy. `CASES` holds the only per-task data (structure, upstream shapes, stored nodes, fixtures). `tests/task_fixtures.py` and `tests/conftest.py` hold the shared database fixtures. |
| `tests/test_task_script_shell.py` | `script.shell.v1`: argument and output validation, builder, a `dry_run` of the job, envelopes. |
| `tests/test_guidance.py`, `tests/test_task_declarations.py` | Next actions per state and pause code, and the prompt; every loaded task's usage and examples (examples validate against `input_model`); usage and examples stay out of the fingerprint. |

### PlanStore (stdlib sqlite3, one file, WAL, single writer)

`PlanStore(path)`; `create(plan: PlanRecord)`, `get(plan_id) -> PlanRecord | None`,
`update(plan_id, **fields)`, `list(states=None, task_id=None, since=None) -> list[PlanRecord]`,
`add_event(plan_id, kind, detail: dict)` (`kind` must be in `models.EVENT_KINDS`), `events(plan_id)`,
`events_after(after=0, limit=None, plan_id=None)` (the cursor read: `{seq, plan_id, kind, at, detail}`
in seq order). Event `seq` is one global autoincrement across plans. `PlanRecord` (dataclass): `plan_id,
state, created, correlation_id, spec (PlanSpec json), resolved (list of ResolvedStep json),
structures (kernel-owned structure nodes and summaries per step), taskset_hash, step_refs
(backend reference per submitted step, an AiiDA process uuid today), approved_at,
approved_flags_overridden, stop_requested, pause_reason, pause_code, superseded_by, supersedes,
observed (the last derived snapshot `{state, steps, delayed, pause_code}`, JSON)`. JSON columns are
(de)serialised inside the store. Plan IDs: `plan_` + 12 hex. Plan writes happen on the worker thread only.
The schema has no migrations: a database from before `observed` and `events.at` must be recreated.

## Conventions the tasks must follow

- `id` and `version` come from the plugin's exported `TASK_ID` where it exists (`aiida_feff.summary.TASK_ID`).
  Plans name `(task_id, version)`; nothing resolves to "latest". A version bump is needed for any physics change.
- The fingerprint (registry) covers the declarations: id, version, input JSON schema, `output_types`,
  `quantities`, code roles, structure and supercell fields, `ref_fields`, `allowlisted_fields`, `targets`,
  `pins`, and the distribution name and version. Approval is refused when it changed.
- `Task.targets`, `code_roles` (role names only) and `optional_code_roles` are declarations. The operator
  maps roles to codes per target. A task never names a code label, queue, partition or computer.
- Scheduler options, `prepend_text` and environment are set only from operator config, through
  `targets.metadata_options`. A task may override `max_wallclock_seconds` and the machine and MPI counts only.
  The only per-job thread input is `omp_threads` (an int), which `metadata_options` turns into an
  `OMP_NUM_THREADS` line appended to the operator's `prepend_text`.
- `Task.preflight(target)` runs on the worker thread with the profile loaded. An error marks the task
  `unavailable` for that target (visible in `search_tasks`); it is not delisted.
- `Task.classify(node)` returns `finished`, `partial` or `failed`. `partial` pauses the plan and can be
  overridden. The kernel reads no exit codes.
- `Task.units` are authoritative. Every headline value is `{"value","unit","cite"}` with
  `cite = "<task_id> pk=<pk>"`.
- Validate AiiDA-side with `process_class.spec().inputs.validate(...)`; this writes nothing.
- Tasks never submit and never store nodes. The builder from `build_inputs` may hold unstored nodes;
  only `execution.py` submits.
- `Prediction.quantities` names must appear in `Task.quantities`; operator limits refer to them by name.
  `Prediction.structure` (`PredictedStructure`) carries `natoms`, `cell` and, for chained structure
  checks, `symbols`.
- Every task reports `calcjobs` (the CalcJobs the step launches) in its prediction and lists it in
  `Task.quantities`. A conformance test will enforce this; the kernel does not special-case it.
- A chained output type matches by class inheritance: a producer port may hold a subclass of the
  expected type. `output_types` and `ref_fields` name AiiDA data classes, found in `aiida.orm` or an
  `aiida.data` entry point. A name that resolves to neither is reported as `unresolved_type`.
- Process extras written at submit: `plan_id`, `step`, `correlation_id`, `task_id`, `task_version`.
- Derived structures are the kernel's job. A task declares a pure, deterministic `derive_structure(atoms, inputs)`
  returning a `Derivation` (atoms, `label`, JSON `parameters`) or None. The default derives the supercell named by
  `supercell_field`. The kernel applies it at propose (to the resolved source) and at advance (to the stored output of
  an earlier step), and `materialise_structure` / `derived_node` store the result with a hand-built `CalcFunctionNode`
  (process label = `label`, input `parameters` as a Dict), because a calcfunction cannot run off the main thread.
  Tasks only see the stored structure in `BuildContext.structure`. To predict a chained derivation before its parent
  exists, override `derive_prediction(predicted, inputs)`; a derivation without it is unknown until advance.
- `Task.ref_fields` names inputs that hold a `StepRef` or `NodeRef` to a non-structure node. `Task.optional_code_roles`
  may stay unmapped on a target; they are then absent from `BuildContext.codes`.
- `Task.usage` (a string) and `Task.examples` (StepSpec-shaped dicts, which may hold StepRefs) are
  documentation for clients: `search_tasks` returns them and the MCP prompt renders them. They are NOT in
  the fingerprint, so editing them needs no version bump. Every loaded task must set a usage, and each
  example must validate against its `input_model` (`tests/test_task_declarations.py`).
- `docs/openapi.json` is a committed snapshot of the HTTP API, checked by `tests/test_openapi.py`. A route or
  model change needs `make openapi`. Clients generate their types from it.
- Views (`task.View`) are read-only: `applies(node)`, `describe(node)` and `render(node, params)`. They
  are registered under `aiida_tasks.views`, and `render` raises `TaskError` (422 or 409) for bad input.
- The daemon env must never import torch, mace or janus calculators. The MD task only builds aiida-mlip inputs.
- Every task must pass `tests/test_conformance.py`, which runs against whatever the `aiida_tasks.tasks` entry
  points load. A task that needs stored nodes or database state for its examples adds one entry to `CASES`.
- Engine-specific knowledge stays in the task's own module. Add a task with one module and one entry point; no
  kernel or transport edits.

## Adding a workchain task

Subclass `tasks.workchain.WorkChainTask` (one module, one entry point; see `dft_scf.py`).

1. Declare the `Task` fields (`id`, `version`, `input_model`, `code_roles`, `output_types`, `units`, ...)
   and implement `process_class`, `validate_inputs`, `predict` (report `calcjobs`) and `make_builder`.
2. `make_builder(inputs, ctx)` returns the unstored builder with no scheduler options. For a plugin with
   `get_builder_from_protocol` call `self.protocol_builder(process_class, ctx, code_args={role: kwarg},
   structure_arg="structure", protocol=..., overrides=..., **kwargs)`. A plugin without one: assemble the
   builder in `make_builder`, and wrap any plugin call that takes overrides in `strict_overrides(self.id)`.
3. `options_paths = {role: (path, ...)}`: dotted builder paths of the namespace that owns a CalcJob's
   `metadata.options` (`"pw"`, `"hubbard.scf.pw"`, `""` for the builder itself). The base writes
   `targets.metadata_options(...)` for the role at `<path>.metadata.options` and raises
   `options_path_missing` when a path does not resolve, so list every CalcJob namespace of the workchain
   by hand: some plugins ignore their own `options=` argument. Per-step values come from
   `scheduler_overrides(inputs, role)` (only `targets.OVERRIDABLE` keys) and `omp_threads(inputs, role)`.
4. `pinned = {"pw.parameters": ("CONTROL.etot_conv_thr", ...)}`: inputs the built builder must set
   (`pinned_input_missing` otherwise). The key names are merged into `pins`, so they are fingerprinted;
   put the protocol and other constants in `pins`.
5. `headlines = {name: "output_port.key.path" | callable(node) -> value | None}`, each name with a unit
   in `units`. Override `envelope_extra(node)` for `Envelope.extra`; `classify`, `flags` and `summarise`
   default to finished-OK or failed.
6. Test with a fake workchain as in `tests/test_workchain_task.py` (builds only, stub codes).

`protocol_builder` raises `unknown_override` when the plugin warns about an unrecognised override key (a
`UserWarning` mentioning "override", which aiida-quantumespresso 5.x emits from
`_validate_override_keys`; the plugin otherwise ignores the key). It copies the dicts and lists it passes,
and the mutable defaults of the arguments you leave out, so a plugin that mutates them cannot leak state
between builds. A plugin `ValueError` propagates for the task to translate (for example
`structure_unsupported`).

A CalcJob works the same way: `script_shell.py` sets `options_paths = {"script": ("",)}` (the builder's own
`metadata.options`) and builds a `ShellJob` builder in `make_builder`. `ShellJob` only takes `Data` nodes with a
`value` or a file, so a structure goes in as an unstored `SinglefileData` (extended XYZ), not a `StructureData`.
The `script` role is whatever executable the operator registered; the registered code is the trust boundary.

## Transport design

One service process holds the AiiDA profile, so plan writes stay serialised on one worker thread.

- `api.py` (`AiidaTasks`) is the facade: `search_tasks, propose_run, get_proposal, approve, check, advance,
  continue_, stop, plan_events, events, list_chains, get_result, get_view, reconcile`. `TaskError` carries
  `.issues` and `.status`.
- Who writes plan state: `check`, `get_proposal`, `plan_events`, `events` and the other reads never write.
  `approve`, `continue`, `stop`, `advance` and the reconciler's pass write, and each ends by observing the
  plan (`Execution.observe`), which records one `state_changed` event per change of derived state.
- `ops.py` is the operation table. `transports/http.py` registers each route from its `Operation`:
  `POST /search_tasks`, `POST /propose_run`, `GET /plans/{id}`, `GET /plans/{id}/proposal`, `POST /plans/{id}/advance`,
  `GET /plans/{id}/events`, `GET /events`, `GET /plans`, `GET /results/{uuid}`, `GET /results/{uuid}/views/{name}`,
  approver-only `POST /plans/{id}/approve|continue|stop`, plus `GET /health`, `GET /approve/{plan_id}` (the
  approval page; no auth to load, the approver token is pasted into it) and `GET /openapi.json`. Bearer auth;
  errors are `ErrorResponse`. The event routes take `after` (default 0) and `limit` (1 to 500, default 100).
- `transports/mcp.py` builds the agent tools from the operations that have an `mcp_name`: search_tasks,
  propose_run, get_proposal, check, plan_events, events, list_chains, get_result, get_view. Never approver
  operations, and never `advance`. `serve` mounts it at `/mcp`
  (streamable HTTP, agent token). `aiida-tasks mcp` runs it over stdio, proxying to the HTTP API with the agent token.
- `transports/mcp.py` also registers the `aiida_tasks_guide` prompt: `guidance.render_guide` over `search_tasks`,
  so the catalogue and the pause guidance come from the service, not from the client.
- `transports/cli.py` (click) calls the service through `TasksClient` for agent and approver commands
  (`search, propose, check, list, result, view, advance, events, approve, continue, stop`; `events --plan ID`
  reads one plan). `serve`, `token`, `init-config`,
  `compute` and `doctor` run in-process. `approve`, `continue` and `stop` read the approver token from config.
- `client.py`: `TasksClient(base_url, token)` mirrors the API method names and returns the same models.
- Parity tests check the MCP tool set and the HTTP routes against `ops.py`.
- The approver token never appears in a tool schema, and approver operations never appear in MCP.

## Rules for implementation subagents

Read `AGENTS.md`, `models.py`, `task.py` and the relevant parts of `docs/handoff.md` first. Do not edit
files owned by other modules. The contracts in `models.py` and `task.py` are fixed: if one must change,
do not change it, describe the needed change in your report. Run at most ONE test container at a time
(exit 137 = OOM: retry once, then report). Write focused pytest tests for your modules, make them pass,
and run ruff on your files. Don't ask the user questions. On a significant problem (a contract cannot be
satisfied, a plugin API differs from the handoff, an arm64 issue) STOP and report it precisely rather than
improvising.
