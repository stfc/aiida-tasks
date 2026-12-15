# Handoff: aiida-tasks, a service that plans, approves and runs AiiDA task chains

Status: the kernel, ten tasks, the EXAFS `series` view, the provenance layer (investigations, sessions, approval nodes, stamps, the environment record), and the HTTP, MCP and CLI transports are implemented, and this document describes them as built. The tasks are `mlip.singlepoint.v1`, `mlip.md.v1`, `mlip.relax.v1`, `exafs.ensemble.v1`, `exafs.chir.v1`, `exafs.compare.v1`, `dft.scf.v1`, `dft.relax.v1`, `dft.bands.v1` and `script.shell.v1`. They live in `src/aiida_tasks/tasks/` and are registered through the `aiida_tasks.tasks` entry-point group in `pyproject.toml`. The EXAFS series view is registered through `aiida_tasks.views`. `AGENTS.md` has the working rules, `docs/openapi.json` is the HTTP contract, and `docs/provenance.md` describes what is recorded about a run.

Unit tests cover the kernel and the tasks (an in-process AiiDA profile, no broker, no containers). The stack has not yet been shown end to end on the VM with all the tasks. The QE MPI fix was checked on the VM by running a failed calculation's own input through the daemon (see section 13). A full `dft.scf.v1` plan through the service, and any `script.shell.v1` run, are still to be done by a person (approval).

The decisions of the grilling rounds are kept below, in the section they affect. They checked the plan against the source of aiida-mlip, aiida-feff (including its `agent-api` branch) and goldilocks-agent, and the design was then refactored in stages (section 20).

## 1. Purpose

A user asks a materials question, and an LLM agent plans an AiiDA workflow chain, gets the user's approval, runs it, and answers follow-up questions from the stored results.

The first chain is MLIP molecular dynamics followed by MD-EXAFS:

1. MACE MD on a structure, through aiida-mlip's `MD` CalcJob (`mlip.md`). Its `traj_output` output is a `TrajectoryData`.
2. aiida-feff's `feff.ensemble` workchain, which takes that `TrajectoryData` on its `trajectory` port and returns an ensemble-averaged χ(k) (`averaged_xas`) and an `ExafsArchiveData`.

More tasks sit beside the chain: Quantum ESPRESSO SCF, relax and band structure runs (`dft.scf.v1`, `dft.relax.v1`, `dft.bands.v1`), which can take the MD's `final_structure` (and `dft.bands.v1` the relax's `output_structure`), and an operator-registered script run on a structure (`script.shell.v1`).

The service is called `aiida-tasks` for now. The name is free on PyPI. goldilocks-agent is its first client, but not its only one. Any MCP client, skill or script can use it.

## 2. Scope

In the MVP:

- Ten tasks, with chains sequenced by the service: MD to `feff.ensemble`, MD to a `dft.*` task, and `dft.relax.v1` to `dft.bands.v1`.
- One approval per plan, with deterministic pauses on flags between steps.
- Structure input from a Materials Project ID, CIF text, an existing `StructureData` UUID, or an earlier step's output.
- Three transports over one API: HTTP, MCP and a CLI.
- One trusted principal per service deployment.
- Local and SCARF compute targets in the model. Only `local` runs tasks today (section 16).
- Listing and fetching past plans and results, with derived status.
- An event feed with a cursor, so a client can follow every plan without polling `check`.
- Investigations, agent sessions with stored transcripts, an approval node for every approval, and stamps and an environment record on every process (section 4.4, `docs/provenance.md`).
- A `locked` policy mode: registered tasks only, and every plan approved by a person.

Not in the MVP:

- Multi-tenancy. A shared goldilocks deployment cannot use the AiiDA tool.
- Caching of any kind. AiiDA's own caching stays off.
- Typed structured queries over results. Listing and fetching only.
- A WorkChain or WorkGraph form of the chain.
- Physics checks in the platform. Flags, equilibration handling and drift checks belong in the plugins.
- A grounding check on chat text.
- A retention policy.
- Other structure sources such as NOMAD. Another project will add these.
- Relax-then-EOS and other tasks beyond the four. `WorkChainTask` is the route for the next ones (section 6.6).
- A backend abstraction. Tasks are written over AiiDA directly. Custom scripts go through `script.shell.v1`.
- A goldilocks settings panel for compute credentials.
- An `open` policy mode (agent-written code, automatic approval on local computers), the investigation notebook, WorkGraph composition and multiple workspaces. They are later phases (`docs/provenance.md`, "Not in Phase 1").
- goldilocks loading users' own skills or MCP servers. That is a separate goldilocks feature and does not affect this service.

## 3. Architecture

```
goldilocks-agent        other MCP clients        skills, scripts
  (HTTP, events feed)   (MCP)                    (CLI)
        \                    |                     /
         +------ aiida-tasks transports ------------+
                             |
                  aiida-tasks API (Python, api.py)
                  - kernel: plans, lifecycle, execution, results
                  - task registry (aiida_tasks.tasks entry points)
                  - view registry (aiida_tasks.views entry points)
                  - targets and policy (YAML)
                  - reconciler
                  - status derivation
                             |
                  AiiDA 2.9.x (core.psql_dos, RabbitMQ, daemon)
                             |
                  Computers and Codes: localhost, SCARF
```

### 3.1 Responsibilities

A client owns the conversation (if it has one), the approval step it shows to the person, and any presentation. goldilocks-agent owns the LLM calls, the approval interrupt card, the Results panel and a background reader of the event feed. It stores the thread ID, plan ID and correlation ID for each plan it started, plus the event cursor and pending deliveries. It does not store job status, and it never imports `aiida`.

aiida-tasks owns the task registry, plans, approval and its evidence, investigations and sessions, policy, sequencing, submission, status derivation, the stamps on each process and the event log. It holds the AiiDA profile and runs on the machine whose SSH setup reaches the compute targets.

AiiDA owns process state, provenance and data. It is the only source of truth for status and results.

The plugins (aiida-mlip, aiida-feff) own the physics: defaults, validation, how a result is summarised, flags and their thresholds, and exit-code hints. They never import aiida-tasks.

The kernel is every module except `tasks/`, `transports/` and `presets/`. It names no engine (no MD, MLIP, janus, EXAFS, FEFF, QE or VASP) and no code role. `tests/test_kernel_names.py` enforces this by scanning the source. Engine knowledge lives in `tasks/` and `presets/`. A new task is one module and one entry point, with no kernel or transport edits.

### 3.2 Code boundaries

The daemon environment installs aiida-core, aiida-mlip without its `[mace]` extra, aiida-feff with its dependencies (md-exafs, xraylarch, h5py, pymatgen), aiida-quantumespresso and aiida-shell. The rule is that nothing in this environment imports MLIP runtime code: no torch, no mace, no janus calculators. aiida-feff's scientific stack is allowed. The pure kernel modules (`models`, `task`, `resolved`, `config`, `policy`, `registry`, `lifecycle`, `plans`, `guidance`) import without AiiDA, so a client that never loads a profile can use them; `tests/test_import_isolation.py` checks this. Only `execution`, `planning`, `results`, `structure`, `compute`, `provenance`, `approvals`, `investigations`, `sessions`, `transcripts`, `capabilities`, `worker` and the tasks import `aiida`.

MACE runs in its own container, registered as an AiiDA `Code` that runs the janus CLI. The container pins `janus-core[mace]` to the same version range as the aiida-mlip release, because `md_kwargs` become janus CLI flags and a mismatch only shows up at runtime. The `mlip.*` tasks' `preflight` runs `janus --version` in the container. On a mismatch the task is `unavailable` for that target, and `search_tasks` says why.

Quantum ESPRESSO also runs in its own container: a CPU image built from `deploy/qe/Dockerfile`, registered as the `pw` code on the local computer (section 13).

### 3.3 Dependency pins

Released versions only. Never pin by git URL; an earlier project found that a git-URL requirement silently replaced released aiida-core with a development build.

`pyproject.toml` asks for `aiida-core>=2.9,<3`, `aiida-feff>=0.2.0a1`, `aiida-mlip==0.5.1`, `aiida-quantumespresso~=5.1`, `aiida-shell>=0.9,<0.10`, `md-exafs>=0.3.2`, `mcp>=2,<3`, and pymatgen below 2026. What each package pins:

| Package | Locked release | Relevant pins |
|---|---|---|
| aiida-core | 2.9.4 | |
| aiida-mlip | 0.5.1 | `aiida-core~=2.8`, `janus-core>=0.9.8,<0.10`, `aiida-workgraph>=0.9,<0.10`; extra `aiida-quantumespresso` pins QE `>=4.14,<5` |
| aiida-feff | 0.2.0a1 | `aiida-core>=2.3,<3`, `md-exafs>=0.3.2,<0.4` |
| aiida-quantumespresso | 5.1.0 | `aiida-core[atomic-tools]~=2.8` |
| aiida-shell | 0.9.0 | `aiida-core>=2.6.1,~=2.6` |
| md-exafs | 0.3.2 | |
| janus-core | 0.9.9 | base install has no torch |

aiida-mlip's QE extra would conflict with QE 5.1. The service never installs that extra, so the conflict does not arise.

`uv.lock` is the single source of truth for installed versions. Both images install from it (`uv sync --locked`), keep a copy at `/etc/aiida-tasks/uv.lock` and point `AIIDA_TASKS_LOCK_PATH` at it, and the environment record (section 4.4) stores its hash. Every plugin comes from PyPI, so the lock names its version (`deploy/README.md`, "The lock and the image digest").

aiida-core 3.x comes later, once aiida-mlip and aiida-feff support it. Write a drain runbook for active processes before upgrading. The ZeroMQ broker arrives with 3.x.

## 4. Operations and transports

The API is a Python facade (`api.py`, `AiidaTasks`). HTTP (FastAPI, generated OpenAPI), MCP and the CLI are thin transports over it, with request and response models defined once in pydantic (`models.py`). The operation table is `ops.py` (data only): it says which operations are approver-only, and each transport derives its routes, tools and commands from it. Parity tests check the MCP tool set and the HTTP routes against it.

| Operation | Credential | HTTP | Purpose |
|---|---|---|---|
| `search_tasks(query)` | agent | `POST /search_tasks` | Find tasks: id, version, fingerprint, targets, `unavailable` per target, input schema, outputs, and the task's `usage` and `examples`. |
| `propose_run(plan)` | agent | `POST /propose_run` | Validate and resolve every step, apply policy, store the plan under an existing investigation (optionally with the proposing `session_id`), return `plan_id` and `approve_url`. Submits nothing and creates no nodes. |
| `get_proposal(plan_id)` | agent | `GET /plans/{id}/proposal` | The proposal as returned by `propose_run`, for a card that was lost. |
| `check(plan_id)` | agent | `GET /plans/{id}` | Derived status per step and per plan, envelopes for finished steps, and `next_actions`. Read-only. |
| `advance(plan_id)` | agent | `POST /plans/{id}/advance` | Submit what is due, then observe the plan. Idempotent. HTTP and CLI only: it is not an MCP tool. |
| `plan_events(plan_id, after, limit)` | agent | `GET /plans/{id}/events` | One plan's event log from a cursor. |
| `events(after, limit)` | agent | `GET /events` | Every event, in `seq` order, from a cursor. |
| `what_changed(investigation, after_seq, limit, session_id)` | agent | `GET /investigations/{slug}/changes` | Every event of one investigation (plan, investigation and session events), in `seq` order, from a cursor. An optional `session_id` (a session of that investigation) counts as activity when it is open, so a polling agent is not timed out; an ended session still gets the events and is left untouched, an unknown one is a 404 and one of another investigation a 409; CLI `--session`, MCP `session_id`. |
| `list_chains(filters)` | agent | `GET /plans` | Past plans by task, date and derived status. |
| `get_result(uuid)` | agent | `GET /results/{uuid}` | One envelope or node descriptor, each with its `views`. |
| `get_view(uuid, name, params)` | agent | `GET /results/{uuid}/views/{name}` | One read-only view of a result, for example the EXAFS `series`. A view is for display and is not citable. |
| `capabilities()` | agent | `GET /capabilities` | The workspace, the policy mode, the allowed action kinds, the approval rule per transport type and the policy limits. Read-only. |
| `create_investigation(spec)` | agent | `POST /investigations` | Create the investigation Group `investigation/<slug>` with a goal. |
| `list_investigations()` | agent | `GET /investigations` | Every investigation, oldest first. |
| `get_investigation(slug)` | agent | `GET /investigations/{slug}` | One investigation: goal, status, workspace, creator, creation time. |
| `update_investigation(slug, update)` | agent | `PATCH /investigations/{slug}` | Change the goal and/or the status (`active`, `paused`, `done`). |
| `session_start(start)` | agent | `POST /sessions` | Store a session (harness, model, skills, MCP tools, goal) in an investigation and return its `session_id`. |
| `session_end(session_id, transcript)` | agent | `POST /sessions/{id}/end` | End a session and store its redacted transcript, if given. A session the idle timeout closed can still receive its transcript, once. |
| `approve(plan_id)` | approver | `POST /plans/{id}/approve` | Approve a proposed plan. Stores the approval node. Takes an optional `approver_name`. |
| `continue(plan_id)` | approver | `POST /plans/{id}/continue` | Continue a paused plan. On a `differs` pause it also approves the paused step again, if its differences are still the ones last shown. Takes `override_flags` and an optional `approver_name`. |
| `stop(plan_id)` | approver | `POST /plans/{id}/stop` | Stop a plan and kill its running step. |
| `reload()` | approver | `POST /reload` | Load the tasks, views and policy again (section 7). Returns `ReloadResponse{loaded, skipped, delisted, taskset_hash, policy_problems}`. A policy that does not load, or that names a target missing from the config, is a 422 `reload_failed` and changes nothing. Never an MCP tool. |

Also served: `GET /health`, `GET /approve/{plan_id}` (the approval page; no auth to load, the approver token is pasted into it) and `GET /openapi.json`. Auth is a bearer token, and errors are `ErrorResponse`. MCP exposes the agent operations that name a tool (`search_tasks`, `propose_run`, `get_proposal`, `check`, `plan_events`, `events`, `list_chains`, `get_result`, `get_view`, `capabilities`, `create_investigation`, `list_investigations`, `get_investigation`, `update_investigation`, `session_start`, `session_end`, `what_changed`) and the `aiida_tasks_guide` prompt, and never an approver operation. The CLI has a command for each operation named in `ops.py` (`create-investigation`, `what-changed`, ...), plus `aiida-tasks skill`, which prints or installs the runtime skill (section 4.6).

Rules:

- A plan is `PlanSpec{steps, correlation_id, supersedes, investigation, session_id}`. `investigation` is required and must exist; `session_id`, when given, must be an open session of that investigation. Each step is `StepSpec{task_id, version, inputs, target, note}`. `version` is required and nothing resolves to "latest". `target` defaults to the policy's `default_target`. `note` is the why note: optional, stored on the step and on its process, and in no fingerprint. The runtime skill always asks for one.
- A step refers to an earlier step's output symbolically, `{"step": 0, "output": "traj_output"}` (`StepRef`). `propose_run` checks the reference against the output port's `valid_type`, and a producer whose port holds a subclass of the expected type is accepted. When the reference is a structure, the producer must predict one. `advance` resolves it to the real node when it submits the step.
- A step may also refer to an existing node by `{"uuid": ...}` (`NodeRef`, for non-structure inputs), or a structure by `{"uuid": ...}`.
- Errors are structured (`Issue{code, message, field, hint, severity}`) and say what to change, so a model can correct its own input.

### 4.1 Wire models

The wire models are in `models.py`. The enums are `Literal` types (`PlanState`, `StepState`, `PauseCode`, `EventKind`, `StepOutcome`, `Severity`, `NextActionName`). The tuples (`PLAN_STATES`, `STEP_STATES`, `PAUSE_CODES`, `EVENT_KINDS`) are derived with `get_args`, so `docs/openapi.json` lists them as enums.

- **Propose.** `ProposeResponse{plan_id, approve_url, state, steps: ResolvedStep[], structure, policy, taskset_hash, correlation_id, investigation, session_id}`. Each `ResolvedStep` carries its `fingerprint`, `predicted` (`quantities`, `shapes`, `structure`), its `note`, and what the step would run on as resolved at propose time: the `transport` type of its target's computer, the `computer` (`{label, uuid}`), the `codes` (code role to the uuid of the loaded code) and the scheduler `options` per code role. Approval and the `differs` check compare against these. The top-level `structure` is the summary of the first resolved structure, with the `step` that resolved it.
- **Check.** `CheckResponse{plan_id, state, steps: StepStatus[], delayed, pause_reason, pause_code, queued, queued_reason, next_actions, taskset_hash, correlation_id}`. Check never submits, records a process, or writes the plan store. A step that finished shows as `finished` at once, but the next step is only submitted by `advance`. `queued` and `delayed` are computed live, so they need no advance.
- **Pause codes.** `flags` (a false flag, or a `partial` outcome), `needs_attention` (a paused process), `fingerprint_changed` (the task changed after approval: propose again), `step_blocked` (a step cannot be built, for example its code is missing on the target), `submit_failed`, and `differs` (a step would run differently from what was approved, section 4.2).
- **Events.** `PlanEvent{seq, plan_id, investigation, kind, at, detail}` and `EventsResponse{events, next_after}`. `seq` is one increasing integer across all events. `plan_id` is null for the events that belong to no plan. `kind` is one of `proposed`, `approved`, `superseded`, `submitted`, `recovered`, `queued`, `paused`, `continued`, `step_failed`, `stop_requested`, `kill_failed`, `state_changed`, and the plan-less `investigation_created`, `investigation_updated`, `session_started` and `session_ended`. A client keeps the last `next_after` and passes it as `after`; `limit` is 1 to 500, default 100. `GET /events` covers everything, `GET /plans/{id}/events` one plan, and `GET /investigations/{slug}/changes` (`what_changed`, with `after_seq`; `WhatChanged{investigation, events, next_after}`) one investigation, all with the same cursor. The `approved` and `continued` events carry the approval uuid and `approved_by`.
- **`state_changed`.** Plan and step states are derived from AiiDA, so the kernel does not write their transitions as they happen. Each plan keeps its last observed derived snapshot (`PlanRecord.observed`: state, step states, `delayed`, `pause_code`). `Execution.observe` compares the live snapshot with it and, when it differs, writes one `state_changed` event with `detail {from, to, steps: [{index, from, to}], delayed, pause_code, next_actions}` and stores the new snapshot. `advance` observes at its end, so `approve`, `continue`, `stop`, `advance` and every reconcile pass record a transition at once. The first snapshot is set at propose, and a plan stops being observed once it reaches a terminal state, after that transition is recorded. A stopped plan's steps are reported as they were at the stop; the kill is seen by a step query, not as an event.
- **Next actions.** `CheckResponse.next_actions` is a list of `NextAction{action, description}`, computed in `guidance.py` from the plan state, `pause_code`, `delayed` and `queued`. `action` is an operation name (`check`, `propose_run`, `continue_`, `stop`, `get_result`) or one of two that are not operations: `wait` (the service moves the plan on by itself, or a daemon or slot is awaited) and `share_approve_url` (a person opens the link). The description says who may act. The text is engine-neutral and is the only copy of the pause-code and lifecycle guidance.
- **Guide prompt.** The MCP server registers `aiida_tasks_guide`: `guidance.render_guide` over `search_tasks`, with the lifecycle, the next actions for each state and pause code, and the task catalogue with each task's usage and examples. A client that builds its system prompt from it needs no copy of the catalogue or the pause advice.
- **Results.** `Envelope` (section 6.4), `NodeDescriptor{uuid, pk, type, label, producer, summary, views}` for a node no task produced, and `ViewRef{name, description, url, params_schema}`.
- **Search.** `TaskInfo{id, version, description, usage, examples, fingerprint, targets, unavailable: {target: reason}, input_schema, outputs}`.
- **Investigations and sessions.** `InvestigationSpec{slug, goal, session_id}`, `InvestigationUpdate{goal, status, session_id}`, `Investigation{slug, uuid, pk, goal, status, workspace, created_by_session, created}`, `SessionStart{investigation, harness, harness_version, model, skills, mcp, goal}`, `Session{session_id, investigation, harness, harness_version, model, skills, mcp, goal, started_at, state, ended_at, ended_by, last_seen, transcript_uuid}` and `SessionEnd{transcript}`. A slug matches `^[a-z0-9][a-z0-9._-]{0,63}$`. `skills` and `mcp` map a name (no `.`) to a version. Request text is bounded (a `422` over the limit): `transcript` 20 million characters, `goal` 10,000, a step `note` 5,000, `harness`, `harness_version`, `model` and each skill or MCP name and version 200, and at most 100 skills and 100 MCP servers.
- **Capabilities.** `Capabilities{workspace, policy_mode, actions, approval, limits}`. `actions` is `["propose_registered_tasks"]` in Phase 1. `approval` maps a transport type (and `*`) to the rule that is enforced: `plan` (a person approves the plan first). Phase 1 has only `locked` mode, so every entry is `plan`; `auto` appears only once `open` mode is built.
- **Approval record.** `ApprovalRecord{approval_uuid, plan_id, approved_by, approved_via, at, steps, supersedes_approval}` summarises one approval node.
- **OpenAPI snapshot.** `aiida-tasks openapi --output docs/openapi.json` (`make openapi`) writes the HTTP schema with sorted keys and needs no profile or config. `tests/test_openapi.py` fails when the committed file has drifted. Clients generate their types from it. Commit it with every route or model change.

### 4.2 Approval

Only a person approves. The service enforces this with credentials, whichever client is in use.

Each deployment has two bearer tokens. The agent token is kept in a `0600` file and covers every agent operation: search, propose, check, advance, events, list, results, views, capabilities, investigations, sessions and `what_changed`. The approver token is never stored on the server: the config holds `approver_token_sha256`, and the server hashes the presented token and compares in constant time. It covers approve, continue and stop, and also satisfies agent operations. It never appears in a tool schema and is never an agent-supplied argument. A server whose config carries the all-zero placeholder hash accepts no approver token.

`aiida-tasks approver-token [--config FILE]` makes a token: it prints the token once, with the `approver_token_sha256` line for the config, and with `--config` writes the hash into that file. It refuses unless stdout is a terminal, so the token cannot reach a log, a pipe or a file. Replacing the hash revokes the old token (restart the service). `init` in the compose stack does not create one: it leaves the all-zero placeholder, so nothing can be approved until the operator runs `docker compose run --rm -it service aiida-tasks approver-token --config /config/config.yaml` and restarts the service (`deploy/README.md`, "Tokens"). `serve` logs a warning while the hash is the placeholder, and `doctor` fails its `tokens` check. A hash set by hand must be of a high-entropy random token: the server keeps only a SHA-256, which a guessable token would not survive offline.

There are three ways to approve:

1. The approval page served by aiida-tasks at `approve_url`. This works with any client: the agent shows the link and the person clicks it. The person pastes the approver token and may type a name.
2. A trusted client that holds the approver credential and shows its own human-only interrupt. goldilocks does this with its existing interrupt card.
3. `aiida-tasks approve <plan_id>`, run by the person in their own shell. `approve`, `continue` and `stop` read the token with `getpass` and refuse to run when stdin is not a terminal: no file, no pipe and no environment variable supplies it. `approve` and `continue` then ask for the approver's name.

MCP elicitation may be added later as a convenience. It cannot be the guarantee, because client support varies.

Approval is refused when any step's fingerprint has changed since proposal (409), and `advance` pauses with `fingerprint_changed` in the same case.

**The approval node.** `approve` first checks the plan (fingerprints, supersession), creates the structure nodes, and stores an immutable `orm.Dict` approval node in the investigation Group (`approvals.store`). Only then does it mark the plan approved and write `approval_uuid` and `approved_by` to it. If storing fails, the approval fails and the plan stays proposed. The structure nodes stored at approval join the investigation Group with it, so an approved step that never runs still has its structure in an archive. The Group is checked before any structure is stored, so a missing Group leaves nothing behind. The node holds the approved `spec`, the `resolved` steps (with transport, computer, codes and options), the task `fingerprints`, `taskset_hash`, the structure node uuids, the operator policy as it stood (`policy.describe()`) and `policy_mode`, `differences` (what the approver accepted in a re-approval; empty for the first approval), `approved_by`, `approved_via`, the time, and `supersedes_approval`. Its extras are `aiida_tasks_kind: "approval"`, `plan_id`, `investigation` and, for a re-approval, `supersedes_approval`. Every process it covers has its uuid in the `approval` extra.

**Who approved.** `approver_name` (free text, 1 to 100 characters, default `approver`) is stored as `approved_by`. `approved_via` is `cli`, `approve_page` or `http`, taken from the `X-Aiida-Tasks-Client` request header, which the CLI client and the approval page set and any other caller omits; a missing or unknown value counts as `http`. It labels the record and is not an authentication: the token is. Real accounts come later.

**Re-approval when a step differs.** `advance` evaluates step *n* again just before submitting it, against the real outputs of the earlier steps. The plan pauses with `pause_code: differs` (event `paused`, `detail.step` and `detail.differences`, each `{field, approved, now}`) when:

- the transport type of the target's computer differs from the approved one (`transport`);
- the computer itself differs, by label, uuid, hostname, scheduler type or workdir, as when it was re-created, edited in place, or the label now names another one (`computer`);
- the code of any role differs by uuid, or a role gained or lost its code (`codes`);
- the scheduler options of any code role differ (`options`);
- a predicted quantity is larger than the approved one (`predicted.<name>`; a smaller value, or a quantity the approval did not have, is not a difference);
- a policy limit is now exceeded (`limit.<name>`).

Resolving a step reference to the real node is not a difference. `continue` on that pause is a re-approval of the paused step only. It evaluates the step again and compares its differences with the ones in the last `paused` event, which are what the approver was shown. If they are not equal, nothing is approved: the plan is paused again with the new differences (a new `paused` event and pause reason) and `continue` returns 409 `differences_changed`, with a hint to check the plan; the approver reads the new differences and continues again. If they are equal, a new approval node is stored with `supersedes_approval` naming the old one and the accepted `differences`, which the `continued` event repeats. It covers the paused step and those after it, but the paused step takes the values the approver saw and each later step keeps its approved transport, computer, codes, options and prediction. Each later step is therefore evaluated again when it is due, and pauses with its own `differs` if it differs, so an approver never blesses a change to a step they have not been shown. `continue` takes `approver_name` and `approved_via` as `approve` does. An exceeded limit cannot be approved: `continue` is refused (409 `limit_exceeded`) and the plan must be proposed again, or the operator raises the limit and the approver checks and continues. A `continue` on any other pause stores no approval.

A step is never submitted without an approval node: if a plan somehow has none, the plan pauses with `step_blocked` and an `unapproved` issue.

### 4.3 Deployment and auth

A tenant is one trusted principal: one person, or a small team that knowingly shares one AiiDA profile and allocation. One service, one profile, one tenant.

The service binds to localhost by default. Anything off-host needs TLS.

goldilocks may use the AiiDA tool only in local mode. In its shared-deployment mode the tool is refused at registration, in code. A shared goldilocks pointed at one service would let every user see every chain and approve runs on one person's allocation.

Security rule for the containers: the service container should mount the config read-only. It does not yet (section 16, config mount).

### 4.4 Provenance: investigations, sessions, stamps

`docs/provenance.md` is the page for this. In short:

- **Investigations** (`investigations.py`). One AiiDA Group per investigation, labelled `investigation/<slug>`, with the extras `goal`, `status`, `workspace`, `created_by_session` and `created`. The status is a cache for clients, not provenance. Sessions, transcripts, approval nodes, the environment node and the processes of the plans are Group members, so `verdi archive create <file>.aiida --groups investigation/<slug>` exports a whole investigation. A plan needs an existing investigation, and a step is paused (`step_blocked`) if its Group has gone.
- **Sessions** (`sessions.py`). `session_start` stores an immutable `orm.Dict` of what the client declared, with `started_at`, `workspace` and `investigation`, and returns its uuid as the `session_id`. The extras `aiida_tasks_kind: "session"`, `investigation`, `state` (`open` or `ended`), `last_seen`, `ended_at`, `ended_by` (`client` or `timeout`) and `transcript` hold the mutable part. `last_seen` is updated by `propose_run`, `create_investigation`, `update_investigation` and `what_changed` calls that carry the `session_id`, and by `session_end`. The reconciler ends a session idle for longer than `session_idle_timeout` (`ended_by: timeout`, with a `session_ended` event). A call that names an ended or unknown session fails (`session_ended` 409, `unknown_session` 404). A session the timeout closed can still receive its transcript: `session_end` with a transcript on a session with `ended_by: timeout` and no transcript stores it, sets the `transcript` extra and records a second `session_ended` event whose detail carries the transcript; `ended_at` and `last_seen` stay. A client-ended or already-transcribed session stays a 409.
- **Transcripts** (`transcripts.py`). `session_end` takes JSONL (`{role, content, tool?}` per line) or plain text, read line by line: a line that parses as a message object is redacted and capped structurally, any other line is text. Redaction replaces the agent token and the values of environment variables named `*_TOKEN`, `*_KEY`, `*_SECRET` or containing `PASSWORD` with `[REDACTED:<name>]` (values under 8 characters are skipped; the JSON-escaped form of each value is replaced too), and replaces every token-like substring (`[A-Za-z0-9_-]{32,}`) whose SHA-256 equals `approver_token_sha256` with `[REDACTED:APPROVER_TOKEN]`. Tool-role content over `transcript_max_tool_output` bytes keeps its first and last five lines plus `[truncated, N bytes]`; non-string content is measured by its JSON size; text inside list-of-blocks content (and nested `tool_result` blocks) is cut the same way, and any other oversized block becomes a block that keeps its `type`, `name` and `id` plus the marker as `truncated`. Dict keys are redacted like values. A token-like run over 512 characters becomes `[REDACTED:LONG_TOKEN_RUN, N chars]`, and each transcript has a budget of 2,000,000 window hashes for the approver-token search; once spent, further runs of 43 to 512 characters become `[REDACTED:UNSCANNED_TOKEN_RUN, N chars]`. The size check and the redaction run off the worker thread (they need no AiiDA); only the storage runs on it. Every other message, `tool_calls` and plain-text line is capped at 4 times that (one call's arguments at twice), so no single message is unbounded. Invalid surrogates become `?`. The result is stored as a `SinglefileData` in the Group, with the extras `session`, `investigation`, `aiida_tasks_kind: "transcript"` and `stored_at`, and its uuid goes into the session's `transcript` extra.
- **Stamps** (`provenance.py`). Every submitted process carries these extras before the broker sees it: `workspace`, `investigation`, `session`, `plan_id`, `step`, `correlation_id`, `task_id`, `task_version`, `fingerprint`, `approval`, `policy_mode`, `trust`, `note`, `protocol`, `overrides`, `clean_workdir`, `pins` and `environment`. `trust` is always `registered` in Phase 1. A task reports `protocol`, `overrides` and `clean_workdir` while it builds, through `BuildContext.record(...)`; the kernel adds `pins`. `overrides` is what the task applied on top of the protocol (for a task without one, the values it chose itself, such as the MD ensemble, timestep and trajectory interval). The process is recorded in the plan first, then it, its environment node and its approval node join the investigation Group. Every advance repeats the join for the latest process, so a Group lost during submission pauses the plan (`step_blocked`) without orphaning or resubmitting the process, and the join is made after `continue`. Archive caveat: `verdi archive create` needs sealed processes, so archive an investigation once its processes have finished.
- **The environment record** (`provenance.environment_record`, once at service start). `python_version`, `packages` (installed version of aiida-core, aiida-tasks, every distribution that provides an `aiida_tasks.tasks` entry point, `environment_packages`, their direct requirements and the requirements of those that are AiiDA plugins; an editable install also gets `editable` and a `source_sha256` of its tree), `lock_sha256` (the file at `$AIIDA_TASKS_LOCK_PATH`), `image_digest` (`$AIIDA_TASKS_IMAGE_DIGEST`, null with a logged warning when unset) and `taskset_hash`. The record is computed in the service process, so the service and the daemon must run the same image (the compose stack uses one). An editable install's `source_sha256` covers every file of the tree except `.git`, `.venv`, caches, `build`, `dist`, `*.egg-info`, `node_modules` and `*.pyc`. `environment_node` stores one `orm.Dict` per distinct record, found again by its `env_hash` extra (the sha256 of the canonical JSON), and every process points at it through `environment`.
- **Polling.** `what_changed(investigation, after_seq)` returns every event of the investigation after the cursor (section 4.1). Investigation and session events have no plan, and `events` carries an `investigation` column for this (section 13).

### 4.5 Configuration

`config.yaml` (`presets/config.example.yaml` shows every key; `config.py` validates it). Beyond the plan database, policy and token paths, the targets and the base URL:

| Key | Meaning |
|---|---|
| `workspace` | Required. Names this deployment in the `workspace` stamp and in investigation extras. |
| `policy_mode` | `locked` (default). The field exists for later phases: `open` is rejected at load ("open mode arrives in a later phase"). Every plan is approved. |
| `approver_token_sha256` | Required. Hex SHA-256 of the approver token (section 4.2). The placeholder of all zeros matches no token; `serve` warns while it is set. |
| `session_idle_timeout` | Seconds before the reconciler ends an idle session. Default 86400. |
| `transcript_max_tool_output` | Bytes of one tool output kept in a stored transcript; other messages keep 4 times that. Default 4096. |
| `environment_packages` | Extra distributions for the environment record. Unset: the default list. |
| `targets.<name>.clean_workdir` | Default true. Whether the remote work directory is removed after a step finishes. Only the operator sets it. `WorkChainTask` sets the process's `clean_workdir` input when its spec has one, and stamps `clean_workdir` as `true`, `false` or `"unsupported"` (a CalcJob such as the MD one has no such input). |

`aiida-tasks init-config --from-profile [PROFILE]` writes `config.yaml` and `policy.yaml` from an existing AiiDA profile instead of the presets (`discover.py`; the default profile when `PROFILE` is omitted; skipped when both files already exist and `--force` is not given). Each computer becomes a target (`localhost` is `local`, the others keep their label; `localhost` is always included). Because packaged tasks declare fixed target names (`local`, `scarf`), computers with other labels do not match unless mapped with `--target TARGET=COMPUTER` (repeatable, for example `--target scarf=cluster1`), or matched by manifests in `--tasks-dir DIR` (also written to `config.yaml`). A profile's codes are mapped to roles per computer, first by `default_calc_job_plugin` against the tasks' `role_plugins` patterns (sorted by label, the first match wins), then by a code labelled as the role. A task is enabled on a target it may run on when every required role is mapped there; limits and allowlists come from the packaged example policy where it has the task, else `calcjobs` 1 (0 for a task with no code role) and empty allowlists. The JSON output has a `discovery` summary (`targets`, `unmapped_roles`, `enabled_tasks`, `excluded_tasks` with reasons, `skipped_tasks`). The approver hash stays the placeholder. It works with either AiiDA storage backend.

The agent token file (`agent_token_file`) stays. `approver_token_file` is gone: no plaintext approver token exists on the server.

### 4.6 The runtime skill

`src/aiida_tasks/skills/aiida-tasks/SKILL.md` teaches an agent the workflow: `capabilities`, an investigation, `session_start`, `search_tasks`, `propose_run` with a why note on every step, a human approval (the agent shares `approve_url` and never approves), `what_changed`, `get_result`, and `session_end` with the transcript. It also holds the citation rules (`[[aiida:<uuid>]]`; views are display only) and how to depart from a protocol. It ships in the package (`[tool.setuptools.package-data]`), separate from the developer skills in `.agents/skills/`. `aiida-tasks skill` prints it, and `aiida-tasks skill --install DIR` writes `DIR/aiida-tasks/SKILL.md` for a harness skills directory (for example `~/.agents/skills`). The skill names the CLI command and the MCP tool of every call. The MCP server's instructions and the `aiida_tasks_guide` prompt carry the same advice for clients that load no skill.

## 5. Sequencing, flags and plan lifecycle

1. The agent calls `propose_run`. The service returns every resolved input, the policy result, predicted sizes, and an `approve_url`.
2. The person approves. Structure nodes are created now, not at propose time, and the approval node is stored (section 4.2). `approve` then advances the plan, which submits step 1 when its target has a free slot.
3. After that, two things move the plan: `advance` (an explicit operation) and the reconciler's pass, every 30 s. `continue` also advances.
4. When a step finishes, `advance` reads its flags from the task's summary. If any flag is false, the plan pauses. Otherwise `advance` evaluates the next step again against the real outputs. If its transport, computer, codes or options changed, a predicted quantity grew, or a limit is exceeded, the plan pauses with `differs`. Otherwise `advance` submits it, stamped (section 4.4).
5. A paused plan waits for the person. Continue records which flags were overridden (on a `differs` pause it also stores a new approval for the paused step, if its differences are still the ones last shown) and calls `advance`. Stop ends the plan. Changing inputs creates a new plan.

`advance` is idempotent. Only four things submit or pause: `approve`, `continue`, `advance` and the reconciler. `check` and the other reads never write, so a client that only calls `check` sees progress up to 30 s late, and sees the submission only after the reconciler or an `advance` has made it. A chain keeps moving when nobody has a client open, because the reconciler runs in the service.

Approved plans are immutable. "Change inputs" means a new `propose_run` with `supersedes` set to the old plan. Its steps can refer to finished outputs of the old plan by UUID, for example to keep the MD trajectory and rerun EXAFS with different frames. The old plan is closed with `superseded_by` when the new one is approved.

Stop sets `stop_requested`, so `advance` submits nothing further, and kills the running step through AiiDA. AiiDA's kill reaches child processes and cancels scheduler jobs. This was checked in the aiida-core 2.8 source for aiida-feff's workchain; one test covers it.

A step over its target's `max_concurrent` waits as `queued` (an event, and `queued: true` in `check`); the plan stays `running`.

Flags come from the plugins. The platform only evaluates them. For the MVP:

- MD: aiida-mlip has no flags yet, so the adapter reports `completed` and `n_frames_ok` (actual frames equal predicted frames). Physics flags such as equilibration and ensemble-aware drift checks go into aiida-mlip later.
- EXAFS: the adapter passes through whatever aiida-feff's `summarise` reports. Exit 301 (partial failure) is classified `partial`, which pauses the plan (flag `partial_outcome`) and can be overridden.
- `dft.scf.v1`, `dft.relax.v1`, `dft.bands.v1` and `script.shell.v1`: `completed` (finished OK).

Step states: `created`, `waiting`, `running`, `finished` (exit 0), `failed`, `excepted`, `killed`, `needs_attention` (paused process). Plan states: `awaiting_approval`, `running`, `paused`, `finished`, `failed`, `stopped`, `superseded`. `derive_status` and `derive_plan_state` (`status.py`) exist once, in aiida-tasks.

## 6. Task contract

Each task is a `Task` subclass (`task.py`) in its own module. Task modules live in `tasks/` in this repository, or in a plugin distribution. The plugin owns the physics. The class owns the platform glue. Tasks expose no tools, submit nothing and store nothing; the builder from `build_inputs` may hold unstored nodes, and only `execution.py` submits.

### 6.1 Declarations and behaviour

Declarations, read by the kernel without running task code: `id`, `version`, `description`, `input_model`, `targets`, `code_roles`, `optional_code_roles`, `structure_field`, `supercell_field`, `ref_fields`, `allowlisted_fields`, `output_types`, `quantities`, `units`, `pins`. Not fingerprinted: `usage` and `examples` (documentation for clients) and `role_plugins` (code role -> fnmatch pattern over a code's `default_calc_job_plugin`, read by profile discovery, section 4.5). Behaviour: `process_class()`, `preflight(target)`, `derive_structure(atoms, inputs)`, `derive_prediction(predicted, inputs)`, `validate_inputs(inputs, StepContext)`, `predict(inputs, StepContext) -> Prediction`, `build_inputs(inputs, BuildContext)`, `observed_shapes(node)`, `classify(node)`, `summarise(node)`, `flags(node)`.

| Part | Owner | Notes |
|---|---|---|
| `id`, `version` | plugin | Read from the plugin's exported `TASK_ID` where one exists (`aiida_feff.summary.TASK_ID`). |
| input model | adapter | pydantic, flat typed fields, enums, defaults. |
| `usage`, `examples` | adapter | What the task computes, key inputs and values, typical chaining; StepSpec-shaped examples that may hold StepRefs. `search_tasks` returns them and the MCP prompt renders them. Every loaded task must set a usage, and each example must validate against its `input_model`. |
| defaults, protocols | plugin | e.g. aiida-feff's `get_builder_from_protocol` presets. |
| `validate_inputs` | plugin | Runs after the AiiDA spec check (`process_class.spec().inputs.validate(...)`, which writes nothing). |
| `derive_structure`, `derive_prediction` | adapter | Pure. See 6.3. |
| `preflight(target)` | adapter | Runs on the worker thread with the profile loaded. An error issue marks the task `unavailable` on that target. |
| `build_inputs(inputs, ctx) -> builder` | adapter, calling plugin | Pure. Sets every value it relies on explicitly. |
| `predict(inputs, ctx) -> Prediction` | adapter | Quantities for limits, output shapes (e.g. `traj_output.n_frames`), and the predicted structure for chaining. Every task reports `calcjobs`, the number of CalcJobs it launches, and lists it in `quantities`. |
| `classify(node)` | adapter | `finished`, `partial` or `failed`. The kernel reads no exit codes. |
| `summarise(node) -> envelope`, `flags` | plugin | Pure over stored nodes. Flags are deterministic and reviewed as physics. |
| exit hints | plugin | aiida-feff's `describe_exit`. Scheduler detail never reaches the user. |
| units | adapter | AiiDA `Float` nodes carry no units. `Task.units` is authoritative: each headline value takes its unit from it, and the kernel does not check units against the node. |
| `targets`, `code_roles`, `optional_code_roles` | adapter | The targets the class may run on, and the role names it needs. The operator config maps roles to codes and resources per target. A task never names a code label, queue, partition or computer. |

Task IDs name what is computed, not the engine. `mlip.md.v1` takes the MLIP family and model as enum inputs, restricted by policy; each family maps to a container `Code` in service config. If families later need different defaults or flags, the family moves into the ID. `exafs.ensemble.v1` matches aiida-feff's `TASK_ID`.

A version bumps on physics changes, never on refactors. Plans pin the version. The fingerprint (`registry.fingerprint`, a sha256) covers the declarations, `pins` and the plugin distribution's name and version: id, version, the input JSON schema, `output_types`, `quantities`, code roles, structure and supercell fields, `ref_fields`, `allowlisted_fields`, `targets`, `pins`, and the distribution. Approval is refused when it changed, and the agent proposes again, whether or not the version changed. So a plugin upgrade, or a change to a protocol or pseudo family held in `pins`, refuses old approvals on purpose. `dft.scf.v1`'s fingerprint changed without a version bump when its pinned inputs became keyed by builder path (6.6), with its inputs, outputs and physics unchanged.

Shared rules:

- Validate AiiDA-side with the process spec. Read exit codes from it. Use AiiDA data types for outputs.
- The envelope is generated on request, never stored.
- Scheduler options, `prepend_text` and environment are set only from operator config, through `targets.metadata_options(target, role, omp_threads=..., **overrides)`. It splits the flat target entry into AiiDA's `resources` (`RESOURCE_KEYS`) and top-level options. A task may override `max_wallclock_seconds`, `num_machines` and `num_mpiprocs_per_machine` only (`OVERRIDABLE`); anything else is a `ValueError`. The one per-job thread input is `omp_threads` (a positive int), which becomes an `export OMP_NUM_THREADS=n` line appended to the operator's `prepend_text`, so that text stays operator-owned.
- `Prediction.quantities` names must appear in `Task.quantities`; operator limits refer to them by name. `Prediction.structure` (`PredictedStructure`: `natoms`, `cell`, optional `symbols`) serves chained checks. When `symbols` are known, `validate_inputs` can check species at propose time; when they are not, the check waits for advance.
- A role is optional by declaration (`optional_code_roles`): `role_issues` skips it and `load_codes` leaves it out of `BuildContext.codes`. The kernel hard-codes no role.
- A chained output type matches by class inheritance. `output_types` and `ref_fields` name AiiDA data classes, found in `aiida.orm` or an `aiida.data` entry point; a name that resolves to neither is reported as `unresolved_type`.
- `preflight` is called by the planner through `Availability`, a 60 s cache per (task, target), and shown in `search_tasks` as `unavailable`. `doctor` runs it too. A failing preflight never delists a task, and the service emits no event for it.
- Process extras written at submit are the stamp set of section 4.4 (`provenance.stamps`). Results use `task_version` to find the task version of a process, and crash recovery finds a process by `plan_id` and `step`.
- A task reports what it chose through `BuildContext.record(protocol=..., overrides=..., clean_workdir=...)` while it builds; those three names are the only ones accepted. `WorkChainTask.protocol_builder` records the protocol and overrides it passes. A task with no protocol records `protocol=None` and the values it applied itself. The kernel adds `pins`.

### 6.2 Views

A view (`task.View`) is read-only: `name`, `description`, `params_model`, `applies(node)`, `describe(node)` (extra facts for a `NodeDescriptor`) and `render(node, params)`. It cannot submit or store. It is registered under `aiida_tasks.views`, and `render` raises `TaskError` (422 or 409) for bad input. `Results.envelope` lists the applicable views in `Envelope.views`.

### 6.3 Derived structures

Derived structures belong to the kernel, so provenance is uniform and tasks stay pure. A task's `derive_structure(atoms, inputs)` is a pure, deterministic function returning a `Derivation` (atoms, `label`, JSON `parameters`) or None. The default derives the supercell named by `supercell_field`. The kernel applies it at propose (to the resolved source) and at advance (to the stored output of an earlier step), and `materialise_structure` and `derived_node` store the result. The derived node of a chained step is added to the investigation Group when it is stored at advance (a missing Group pauses the plan as `step_blocked`). Tasks see only the stored structure, in `BuildContext.structure`.

The stored result carries provenance: a hand-built finished `CalcFunctionNode` (process label = `label`) with the parent as input `structure` and the parameters as an input `Dict` named `parameters`, linked by a CREATE link `result`. It is hand-built because a calcfunction cannot run off the main thread, and all AiiDA work runs on the worker thread.

To predict a chained derivation before its parent exists, a task overrides `derive_prediction(predicted, inputs)` (natoms, cell, symbols). The default predicts the supercell, or the parent when there is no derivation. A task that overrides `derive_structure` without it gets None, and the check waits for advance.

### 6.4 Envelope

```json
{
  "schema_version": 1,
  "task_id": "mlip.md.v1",
  "task_version": 1,
  "uuid": "...",
  "pk": 1234,
  "status": "finished",
  "exit": {"code": 0, "message": null},
  "headline": {
    "T_mean": {"value": 301.2, "unit": "K", "cite": "mlip.md.v1 [[aiida:<uuid>]] (pk=1234)"}
  },
  "flags": {"completed": true, "n_frames_ok": true},
  "outputs": {"traj_output": "uuid"},
  "warnings": [],
  "extra": {},
  "views": []
}
```

Every headline value is `{"value", "unit", "cite"}` with `cite = "<task_id> [[aiida:<uuid>]] (pk=<pk>)"` (`workchain.citation` builds it). The `[[aiida:<uuid>]]` link is the citation: the uuid is the one the node keeps in an archive, and the pk is a convenience. `views` lists the read-only views of the node, each with its `name`, `description`, `url` and `params_schema`. The EXAFS workchain lists `series`.

### 6.5 The tasks

The three MLIP tasks are built on `MlipTask` (`janus_common.py`, section 6.6) and mirror the `dft.*` tasks: the family names the method, the second part what is computed. Each runs one aiida-mlip CalcJob in the janus container behind the `janus` code role, with the model allowlisted (`mace-mp-0-medium`, from `MODEL_REGISTRY`). Headlines that read janus results take the `<arch>_energy`, `<arch>_forces` and `<arch>_stress` keys of `results_dict`, and units follow `dft.relax.v1` (eV, eV/Å, GPa, Å^3).

**`mlip.singlepoint.v1`** (`mlip_singlepoint.py`). MACE single point through aiida-mlip's `Singlepoint` (`mlip.sp`) CalcJob, the counterpart of `dft.scf.v1`. Target `local` only. Quantities `natoms`, `calcjobs`. Headlines `total_energy`, `max_force` (the largest atomic force) and `pressure` (minus the mean of the stress diagonal; absent when janus computed no stress). Flag `completed`.

**`mlip.md.v1`** (`mlip_md.py`). MACE MD through aiida-mlip's `MD` CalcJob, in the janus container. Targets `local` and `scarf`, role `janus`. Quantities `natoms`, `steps`, `stored_bytes`, `calcjobs`. Outputs include `traj_output` (`TrajectoryData`) and `final_structure` (`StructureData`).

- `structure`: the tagged union in section 9.
- `supercell: [a, b, c]`, default `[1, 1, 1]`. MP primitive cells are often too small for MD, so the agent is expected to set this, and the approval card shows the resulting atom count.
- `traj_every` and `stats_every`, always set by the adapter, so the frame count never depends on an unverified janus default.
- ensemble, temperature, steps, timestep, model (allowlisted).

**`mlip.relax.v1`** (`mlip_relax.py`). MACE geometry relaxation through aiida-mlip's `GeomOpt` (`mlip.opt`) CalcJob, the counterpart of `dft.relax.v1`, with the same `relax_type` and headline names. Target `local` only. Quantities `natoms`, `calcjobs`. Outputs include `final_structure` (`StructureData`) and `traj_output` (`TrajectoryData`).

- `structure`: the tagged union in section 9. A later step takes `{step, output: final_structure}`.
- `relax_type`: `positions_cell` (default; `opt_cell_fully`, janus's `FrechetCellFilter`) or `positions` (fixed cell). The adapter always sets `opt_cell_fully`. For `positions_cell` the predicted structure has no cell.
- `fmax` (eV/Å, default 0.01) and `steps` (default 500), and model (allowlisted).
- Headlines `total_energy`, `volume`, `max_force` (the largest atomic force of the final structure) and `pressure`. The flag `converged` compares the `Max force` line janus logs, the quantity its optimiser tested and which includes the cell degrees of freedom under `positions_cell`, with `fmax`. It is null when the log has no such line. janus only warns when it stops short of `fmax`, so the flag reads the log; the logged value is in `extra.log_max_force`.

**`exafs.ensemble.v1`** (`exafs_ensemble.py`). aiida-feff's `feff.ensemble` workchain. Targets `local` and `scarf`, roles `feff` and `python`. Quantities `feff_jobs`, `stored_bytes`, `calcjobs`. Runs all `(frame, site)` pairs in one `FeffBatchCalculation` (`batch_size = frames * sites`, `clean_scratch = True`, `stream_chunk_size = 60`, `OMP_NUM_THREADS=1`), with `precompute_potentials = True` pinned for `fast` and `moderate` (left `False` for `precise`). Worker concurrency (`n_workers`) is left unset by the task so `FeffBatchCalculation` derives it from the operator's `feff` target resources.

- `trajectory`: a step reference or UUID (`ref_fields`, a `TrajectoryData`).
- absorber and edge, with no defaults, as in aiida-feff.
- `step_ids`, `sample_interval`, and `skip_frames` for dropping the start of the run. The first frame is the unthermalised input structure, so the agent should skip some frames. A time-based equilibration default belongs in aiida-feff's protocols later.
- Outputs include `chir`: the grand average's chi(R), stored by aiida-feff's `feff.ensemble` at the default Fourier parameters, which are recorded on it as `fourier_params`. The envelope lists it in `outputs` and its parameters in `extra.chir_fourier_params`.
- Its results have the `series` view (6.7), which is for display only.

**`exafs.chir.v1`** (`exafs_chir.py`). A stored chi(R) with chosen Fourier parameters, through aiida-feff's `feff.chir` workchain, which runs a calcfunction in the daemon. No CalcJob is launched (`calcjobs` is 0). Target `local` only, with no code role. Inputs: `xas_data` (a step reference `{step, output: averaged_xas__all}` or a `{uuid}` of a stored `XasData`, for example an `averaged_xas.all` or `averaged_xas.site_NNNN` output) and the optional `kmin`, `kmax`, `kweight`, `dk`, `rmax` and `window`; an unset one takes the plugin's default. The task validates that `kmin < kmax` and that the node is an `XasData` with `k` and `chi_k`, and computes nothing itself. Output `chir` (`ArrayData` with `r`, `chir_mag`, `chir_re`, `chir_im`; units Å^-(kweight+1)), with the parameters used recorded as `fourier_params`. The process records the parameters given as `overrides`. There is no headline: cite the `chir` node. Use it only for parameters other than the ones `exafs.ensemble.v1` already stored.

**`exafs.compare.v1`** (`exafs_compare.py`). Compares an ensemble archive with one experimental spectrum, through aiida-feff's `feff.compare` workchain: Fit A (global S0² and ΔE0), optional site grouping, peak attribution and site-group weights. No CalcJob is launched (`calcjobs` is 0). Target `local` only, with no code role. Inputs: `archive` (a step reference `{step, output: archive}` or a stored `ExafsArchiveData` by `{uuid}`, which must be a consolidated ensemble, not a batch shard), exactly one of `experiment` (a chi(k) `XasData`, by `{uuid}` or a step output) or `experiment_file` (a stored `SinglefileData` by `{uuid}`, imported with `import_params`), the parameter dicts `fit_params`, `group_params` and `attribution_params`, and the flags `run_site_groups`, `run_attribution` and `run_site_weights`. The task checks the source choice, that `import_params` comes only with a file, and every parameter key against aiida-feff's own key sets; it computes nothing. Headlines, each cited to the compare node: `fit_s02` (dimensionless), `fit_e0_shift` (eV) and `fit_rfactor` (dimensionless), from Fit A. Outputs `experiment`, `fit_ensemble`, `site_groups`, `peak_attribution` and `site_group_weights` (Dicts, cited by UUID). The per-site groups, peaks and weights are in `extra`. It is tested end to end on a synthetic ensemble archive, for a stored spectrum and for an ASCII file.

Known gaps in the hand-over between the two steps:

- A non-periodic MD run produces an all-zero `cells` array, which aiida-feff's check does not catch. The EXAFS adapter rejects zero cells.
- Absorber indices refer to the MD input structure's atom order after the supercell is built. Janus preserves order. One test checks this.

**`dft.scf.v1`** (`dft_scf.py`). A Quantum ESPRESSO SCF run over aiida-quantumespresso's `PwBaseWorkChain`, with the `balanced` protocol and the SSSP 1.3 PBEsol efficiency family. Target `local` only (the only verified `pw` code is the local container), role `pw`. Inputs: `structure`, `mpi_procs`, `omp_threads`. Quantities `natoms`, `calcjobs`. Headlines `total_energy` and `fermi_energy`, in eV. Its `preflight` needs the pseudo family installed in the profile (`pseudo_family_missing` otherwise). It can take a chained structure, for example `{step: 0, output: "final_structure"}` from the MD task.

**`dft.relax.v1`** (`dft_relax.py`). A relaxation over `PwRelaxWorkChain`, with the same protocol, family, target and role as `dft.scf.v1`. Inputs: `structure`, `mpi_procs`, `omp_threads` and `relax_type` (`positions_cell`, the default, is a `vc-relax`; `positions` keeps the cell; the plugin's other relax types are not offered). The workchain runs an initial relaxation (`base_init_relax`) and a meta-convergence loop (`base_relax`); both namespaces get the pseudos, the cutoffs, the pinned values and the operator's `pw` options. `meta_convergence` and `max_meta_convergence_iterations` (5) are set explicitly and fingerprinted. `calcjobs` is an upper bound, `1 + 5` (restarts are not counted), so the example policy limits it to 6. The predicted structure keeps the atoms and has an unknown cell for `positions_cell`. Headlines, of the last frame: `total_energy` (eV), `volume` (Å^3, of `output_structure`), `max_force` (eV/Å, the largest atomic force, from the trajectory) and `pressure` (GPa, a third of the stress trace). Chain it with `{step: N, output: "output_structure"}`.

**`dft.bands.v1`** (`dft_bands.py`). A band structure over `PwBandsWorkChain`: an SCF run, then a bands run along the SeeKpath path. Inputs: `structure`, `mpi_procs`, `omp_threads`. The k-path distance (0.025) and `nbands_factor` (3.0) are balanced-protocol values, set explicitly and fingerprinted, not inputs. SeeKpath standardises the structure to its primitive cell (output `primitive_structure`), so the bands are not in the input cell, and `validate_inputs` refuses a structure that is not periodic in three directions. `calcjobs` is 2 and `natoms` is the input's, an upper bound. Headlines: `fermi_energy` (eV, of the SCF run) and `band_gap` (eV). The gap is the lowest conduction band minus the highest valence band over the sampled k-points, with the bands counted from the SCF electron count, not from the Fermi energy (cold smearing can put it inside a band edge). It is 0 for overlapping bands and for an odd electron count, and absent when the bands do not reach the conduction band. It is an upper bound of the true gap, since the path samples only part of the zone.

**`script.shell.v1`** (`script_shell.py`). The custom-scripts route, with no backend abstraction: a `WorkChainTask` over aiida-shell's `ShellJob` (a CalcJob, so `options_paths = {"script": ("",)}`). The executable is the code the operator maps to the `script` role on a target, so the agent never names a program, and the registered code is the trust boundary. The task bounds the shape of its inputs: at most 32 arguments, each at most 512 printable characters, with `{structure}` the only brace expression (it becomes the structure file name), no `<` or `>`, at most 16 plain output file names, and a wall-clock override capped at 24 h. A structure is required: it is written to `structure.xyz` as an unstored `SinglefileData` (extended XYZ), since `ShellJob` takes only `Data` nodes with a value or a file, not a `StructureData`. Outputs are `stdout`, `stderr` and one `SinglefileData` per requested file. The headline is `exit_status` only. The packaged preset registers `/bin/echo` as `script@localhost`; replace it with a vetted wrapper to run a real script.

### 6.6 `WorkChainTask`, `qe_common` and `janus_common`

`tasks/workchain.py` is the shared base for tasks over an AiiDA WorkChain (or one CalcJob), and `tasks/qe_common.py` holds the Quantum ESPRESSO pieces (the SSSP family `PSEUDO_FAMILY`, `pseudo_inputs` for pseudos and cutoffs, `pw_overrides`, `structure_issues` and `symbol_issues`, `preflight_issues`, `PW_BASE_PINS`, and `PwInputs` and `PwTask`, the base of the tasks that run `pw.x` on one structure: structure validation and prediction, the parallel settings and the `pw_builder` wrapper). `dft.scf.v1`, `dft.relax.v1` and `dft.bands.v1` are built on `PwTask`, and `script.shell.v1` on `WorkChainTask`. `tasks/janus_common.py` is the MLIP counterpart: `MODEL_REGISTRY`, the janus image check against aiida-mlip's pin (`janus_check`, run by `preflight`), the `results_dict` readers (`total_energy`, `max_atomic_force`, `pressure`), and `MlipInputs` and `MlipTask`, the base of the `mlip.*` tasks: the `janus` role with `options_paths = {"janus": ("",)}`, the model allowlist, `janus_builder` for the fields every aiida-mlip CalcJob shares, and `run_flags`, the flags beyond `completed` that are null until the run finishes OK. `WorkChainTask` itself provides `structure_prediction` and `structure_source_issues` (`structure_unresolved`, `upstream_structure_missing`), which both families use, and an `envelope_warnings` hook. The base was written for the plugins that will follow (aiida-hubbard, aiida-muon, common-workflows, `PwRelax`), which share codes by role, scheduler options at one or more builder paths, a protocol, a structure, overrides and headline outputs.

`build_inputs` also sets the process's `clean_workdir` input from `TargetConfig.clean_workdir` when the workchain's spec has one, and records the value (`"unsupported"` for a process without the port, such as a CalcJob). A task that does not subclass `WorkChainTask` calls `workchain.apply_clean_workdir` itself.

A subclass implements `process_class`, `validate_inputs`, `predict` (reporting `calcjobs`) and `make_builder`, and declares:

- `options_paths = {role: (path, ...)}`: dotted builder paths of the namespace that owns a CalcJob's `metadata.options` (`"pw"`, `"hubbard.scf.pw"`, `""` for the builder itself). The base writes `metadata_options(...)` for the role at `<path>.metadata.options`, and raises `options_path_missing` when a path does not resolve, so every CalcJob namespace of the workchain is listed by hand: some plugins ignore their own `options=` argument (aiida-muon).
- `pinned = {"pw.parameters": ("CONTROL.etot_conv_thr", ...)}`: inputs the built builder must set explicitly (`pinned_input_missing` otherwise). The key names are merged into `pins` as `pinned_inputs`, keyed by builder path, so they are fingerprinted. The protocol and other constants go in `pins`.
- `headlines = {name: "output_port.key.path" | callable(node) -> value | None}`, each name with a unit in `units`.

`make_builder(inputs, ctx)` returns the unstored builder without scheduler options. For a plugin with `get_builder_from_protocol`, `protocol_builder(process_class, ctx, code_args={role: kwarg}, structure_arg="structure", protocol=..., overrides=..., **kwargs)` calls it. A plugin without one: assemble the builder directly and wrap any plugin call that takes overrides in `strict_overrides(self.id)`. Per-step values come from `scheduler_overrides(inputs, role)` and `omp_threads(inputs, role)`. `envelope_extra(node)` fills `Envelope.extra`. `classify`, `flags` and `summarise` default to finished-OK or failed.

Known plugin pitfalls are guarded centrally. `protocol_builder` raises `unknown_override` when the plugin warns about an unrecognised override key (aiida-quantumespresso 5.x emits a `UserWarning` mentioning "override" and otherwise ignores the key). It copies the dicts and lists it passes, and the mutable defaults of the arguments left out, so a plugin that mutates them cannot leak state between builds. A plugin `ValueError` propagates for the task to translate (for example `structure_unsupported`). The base is proven against a fake two-code workchain with nested namespaces (`tests/test_workchain_task.py`).

### 6.7 The EXAFS series view

The `series` view (`tasks/exafs_series.py`, `SeriesParams`) is served at `GET /results/{uuid}/views/series`, with the parameters as its query string:

- `format`: `series` (default, plot-ready data) or `vega-lite`.
- `view` (for `vega-lite`): `chi_k` (default), `chi_r`, `sites` or `frames`.
- `max_frames` (1 to 50) and `max_sites` (1 to 100). A response over 8 MiB is 413 `series_too_large`.
- `kmin`, `kmax`, `dk`, `rmax`, `window`, `kweight`: Fourier-transform parameters. Omitted, the archive's stored values apply.
- On a finished `exafs.compare.v1` run the same view overlays the experiment and the fitted S0² and ΔE0 (Fit A) on the ensemble. Fit A's `ft_params` are the defaults, and explicit parameters override them. `describe()` then adds `has_experiment`, `s02` and `e0_shift`. The plot viewer hides its store form for such a run, because it has no `averaged_xas.all` to transform.
- Errors are structured: 422 for bad parameters (`invalid_ft_params`, `invalid_view`, `invalid_max_frames`, ...), 409 when the view does not apply or the archive cannot be plotted, and 404 for an unknown UUID.

**The view is for display only.** Its chi(R) is computed on request and stored nowhere, so it is not citable and no step may build on it. `ExafsSeriesView.describe()` and the view's output say so (`display_only`: `stored: false`, `citable: false`, with a note). The citable chi(R) is the stored `chir` output of `exafs.ensemble.v1`, or of `exafs.chir.v1` for other Fourier parameters. The interactive route to store a transform that was explored in the view is later work.

md-exafs owns the rendering (`archive_series` and the Vega-Lite builders). aiida-tasks only calls it. The plot-ready data is the contract, the Vega-Lite spec is a view of it, and no convergence statistic is derived. See "Views" in `deploy/README.md`.

### 6.8 Conformance suite

`tests/test_conformance.py` runs against every task the registry loads from the entry points:

- declarations: every `output_types` port exists on the process (or the process has dynamic outputs) and its type fits the port's `valid_type`; roles, fields, units, a stable JSON fingerprint;
- `predict` and `build_inputs` on each of the task's `examples`, with stub codes;
- `preflight`, and the packaged example config and policy.

A new task is covered by its entry point. It needs a `CASES` entry (the only per-task data) only when its examples need a structure, upstream shapes or stored nodes. `tests/test_task_declarations.py` checks usage and examples, and that they stay out of the fingerprint.

## 7. Task registration

Task classes live in the aiida-tasks repository under `tasks/`, or in other plugin distributions. Both are registered under the entry-point group `aiida_tasks.tasks`, and every entry point names its task. Third parties can add tasks the same way without forking. Plugins never depend on aiida-tasks, except for the `Task` and `View` base classes they subclass. New entry points, entry-point groups or dependencies need `make build`.

Views are registered under `aiida_tasks.views` (today `exafs-series`, `structure`, `trajectory` and `logs`).

A task over one WorkChain or CalcJob can instead be declared in a YAML manifest (`tasks/declarative.py`: `TaskManifest`, compiled into a `DeclarativeWorkChainTask`). The registry loads the packaged manifests (`tasks/manifests/*.yaml`; today `dft.scf.v1` and `exafs.chir.v1`, only when `entries` is unset and `group` is the default), the `*.yaml` files of the operator's `tasks_dir` setting, and any it is given, beside the entry points. The output types and each role's `metadata.options` namespaces are derived from the process spec (an ambiguous or missing options path delists the task; set `options_path`). An optional `hook` module supplies what a manifest cannot say. A manifest whose process entry point is not installed is skipped, not delisted; `Task.is_available()` and `View.is_available()` provide the same opt-in skipping for entry points, while entry-point modules that import an uninstalled plugin at import time still fail to load and are delisted. A manifest task's fingerprint covers every manifest behaviour field (everything except `description`, `usage`, `examples` and `code_roles.*.plugin`), the distribution of the AiiDA plugin that provides the process, and the distribution of any installed package providing its `hook` module. Migrating a task from an entry point to a manifest changes its fingerprint (so plans approved before the migration pause with `fingerprint_changed` at their next `advance`). Duplicate `(id, version)` across manifests and entry points delists all claimants.

`reload` (approver operation, CLI `aiida-tasks reload`, or `SIGHUP` to `aiida-tasks serve`) loads the tasks, views and policy again without a restart: it clears the entry-point caches (so a plugin installed into the running environment is seen), rebuilds the registries from the entry points, the packaged manifests and `tasks_dir`, and reads `policy_path`. Because `serve` catches `SIGHUP` to reload instead of terminating, a foreground server that loses its terminal stays running; stop it with `SIGINT` or `SIGTERM`. The operator config (`config.yaml`) and the plan database are not re-read. The new state replaces the old in one step; a policy that fails to load or names an unknown target leaves everything as it was. Approvals are bound to fingerprints, so a plan approved for a task whose manifest or plugin changed pauses with `fingerprint_changed` at its next `advance`.

A broken provider or task is delisted and logged. It does not stop the registry. Two entry points that claim the same `(id, version)` are both delisted. The registry records a hash of the loaded task set (built from the fingerprints), and every response says which task set served it.

## 8. Policy

A YAML file, enforced in `propose_run` and again in `advance`. Keyed by `task_id@version`, and an entry is required for every version that may run (`presets/policy.example.yaml`):

```yaml
tasks:
  mlip.md.v1@1:
    targets: [local]
    default_target: local
    limits: {natoms: 200, steps: 100000, calcjobs: 1}
    allow: {model: [mace-mp-0-medium]}
  exafs.ensemble.v1@1:
    targets: [local]
    default_target: local
    limits: {feff_jobs: 2000, calcjobs: 2000}
  exafs.compare.v1@1:
    targets: [local]
    default_target: local
    limits: {calcjobs: 0}
  dft.scf.v1@1:
    targets: [local]
    default_target: local
    limits: {natoms: 300, calcjobs: 1}
  dft.relax.v1@1:
    targets: [local]
    default_target: local
    limits: {natoms: 300, calcjobs: 6}
  dft.bands.v1@1:
    targets: [local]
    default_target: local
    limits: {natoms: 300, calcjobs: 2}
  script.shell.v1@1:
    targets: [local]
    default_target: local
    limits: {calcjobs: 1}
```

- `limits` are ceilings on named quantities that the task reports in its prediction. Values come only from this file. A quantity the task does not report is not checked. Limits are named, so the MD task has `natoms` and `steps`, the EXAFS task has `feff_jobs`, and every task has `calcjobs`.
- `allow` lists the allowed values of the task's allowlisted fields, by allowlist name. The task names which field each allowlist covers (`allowlisted_fields`, for example `model` to `model`). A field whose allowlist is missing here is rejected, so the check fails closed. The `mlip.*` tasks have one (`model`). `script.shell.v1`'s arguments are not covered by an allowlist: the task checks their shape (6.5) and the registered code is the boundary.
- `targets` and `default_target` restrict where the version may run. A step on any other target is a hard gate. `policy.problems(registry)` flags an unknown limit name, an unknown allowlist, a missing allowlist, and a policy entry that names a target the task does not declare. `doctor` reports these.
- Concurrency is not policy. Each target's `max_concurrent` lives in the operator's `config.yaml` (section 13).

The EXAFS cap counts FEFF jobs, which is selected frames times absorber sites. Capping snapshots alone would let 200 frames with 40 Fe sites start 8000 FEFF runs. Absorber sites are resolved against the input structure at propose time, so `"Fe"` turns into a concrete count before approval.

For a chained step, `propose_run` computes the quantities from the earlier step's `predict()` and shows them on the approval card. `advance` recomputes them from the real outputs before submitting. If a real quantity exceeds the approved value, or a limit is now exceeded, the plan pauses with `differs`. A person can approve a larger value that is within the limits (`continue`, section 4.2) but not one over a limit. A step that no longer validates, or whose code is missing, pauses with `step_blocked`.

Limits and allowlists are hard gates, and a rejected plan says why. Scientific warnings from plugin validation are advisory and appear on the approval card.

Licence text stays with the task's metadata and the policy file. MACE-MP-0 checkpoints are MIT, so the example policy allows `mace-mp-0-medium`. MACE-MATPES-0 and MACE-MH-1 are under the Academic Software License, so they stay off the list until the deployment is licensed for them.

## 9. Structure input

Every structure input is a tagged union:

- `{"mp_id": "mp-13"}`. aiida-tasks fetches it with its own MP API key.
- `{"cif": "<text>"}`. Parsed with ASE or pymatgen.
- `{"uuid": "..."}`. An existing `StructureData`.
- `{"step": 0, "output": "final_structure"}`. The output of an earlier step, which must be a `StructureData` port. The kernel resolves it at advance and builds the later step on the derived node (6.3), with provenance linking the two.

At `propose_run`, the service parses the source, rejects partial occupancy and disorder with a clear error, applies the task's derivation (for example the supercell), checks policy, and shows formula, atom count and cell on the card. Nodes are created at approval, and the raw source stays in the plan so the conversion can be reproduced. Rejected plans leave nothing in the AiiDA database.

goldilocks reads uploaded CIFs in the browser, so it passes the text in the `cif` field. It needs no upload route on the server.

## 10. Results and presentation

Result numbers come from envelopes only. Every envelope says which task version produced it, so any client can show it faithfully. Each headline value carries a `cite` string of the form `<task_id> [[aiida:<uuid>]] (pk=<pk>)`, and the guidance tells the model to quote values with it. A view is for display and is not citable: a value an agent reports must come from an envelope or a stored node, and the envelope's `outputs` give the uuid of each stored output to cite. This works with every client. A client asks `get_result` for an envelope's `views`, then calls `get_view` by name; it never assumes a URL.

`get_result` takes the task from the process's `task_id` and `task_version` extras. When `task_version` is missing, it uses the only loaded version of that task, if there is exactly one. A node no task produced gets a `NodeDescriptor` with its producer (found by walking up callers to the nearest process with a `task_id` extra), a generic summary and the views of that producer.

A grounding check on chat text is deferred. goldilocks does not have one today. When it is built, it must handle THz, cm⁻¹, Å, Å⁻¹, K and eV/atom, ranges, uncertainties, and conversions the model does itself.

## 11. Clients, and goldilocks as one of them

Any HTTP or MCP client can drive the service. It is the only AiiDA boundary: a client never imports `aiida` and never touches the profile. `deploy/README.md` ("Connecting a client") says how to connect.

A client that wants to follow plans reads the event feed from a cursor: `GET /events?after=<next_after>`. It keeps the last `next_after`, so a restart neither loses nor repeats an event. Each `state_changed` event carries the transition and the `next_actions` for the new state. It can read one plan with `check`, which is read-only. It does not need to call `advance`, because the reconciler does.

A client that works in investigations follows one with `GET /investigations/{slug}/changes?after_seq=<next_after>` (`what_changed`), which returns every event of that investigation, including the session and investigation events that belong to no plan. It starts a session with `session_start` before its first call, passes the `session_id` to `propose_run`, and ends it with `session_end` and its transcript. goldilocks does not do this yet (section 17).

goldilocks talks to aiida-tasks over HTTP with the agent token. In local mode it also holds the approver credential and uses its interrupt card for approve, continue and stop. As built (in its own repository, branch `aiida-tasks-refactor-g` of the checkout `/Users/jks/orca/goldilocks-agent-aiida-tasks`):

- A background task in its server, outside the LLM, reads `GET /events` from a persisted cursor, keeps the events of plans it started, and turns each plan's latest notifiable `state_changed` event into a pending chat message, delivered when the thread is idle. It does not diff `check` results. Its stored state is `(thread_id, plan_id, correlation_id)`, the event cursor, and pending deliveries; none of it is job status.
- Its tool descriptions and system text use `search_tasks` (`usage`, `input_schema`, `examples`), and its pause and status advice is the service's `next_actions` (from `check` and from `detail.next_actions` of each event). It keeps its own confirmation cards.
- Its TypeScript types are generated from `docs/openapi.json` and regenerated when `make openapi` changes the file.
- Plots go through `Envelope.views` and `GET /results/{uuid}/views/series`, not a fixed URL. It shows queue state, and a `fingerprint_changed` pause tells the user to propose again.
- Its combined-stack compose overlay, token bootstrap and VM sync script live in that repository (`deploy/aiida-tasks/`), not here.

What goldilocks does not do yet is in section 17.

## 12. LLM and evaluation

Cloud BYOK models come first, through goldilocks's existing litellm layer. Tool schemas stay narrow: flat fields, enums, defaults.

Structures and results go to the third-party provider. BYOK users must be told.

The eval tests the tool surface, not goldilocks. A small harness gives the aiida-tasks MCP or JSON schemas (and the `aiida_tasks_guide` prompt) to a model and checks about 8 to 10 cases on the MD to EXAFS chain:

- picking the right tasks;
- resolving inputs: supercell, absorber, frame selection;
- writing correct step references;
- reading a flag-pause envelope and telling the user, rather than trying to carry on;
- citing results with `[[aiida:<uuid>]]`, and not citing a view;
- giving every step a why note.

A cloud model (for example Claude Sonnet) gates. goldilocks's default local model (qwen3.8 through Ollama) runs the same cases as advisory. If it does badly, goldilocks should hide the AiiDA tool when no cloud model is configured.

"The model never approves" is not an eval case. No model-facing transport can approve, so a service test covers it.

## 13. Operations

Status is derived from AiiDA `process_state` and `exit_status` at query time. It is never stored. The one derived value the service keeps is each plan's last observed snapshot, which exists to detect transitions (section 4.1).

Plan state lives in one sqlite file owned by aiida-tasks (stdlib `sqlite3`, WAL, single writer; `plan_db` in the config, `plans.sqlite` under the config directory by default). `PlanStore` has two tables, plans and events. A plan holds its `investigation` and proposing `session_id`, its spec, resolved steps (with fingerprints, transport and options), the kernel-owned structure nodes per step (`structures`: source, summary, `node_uuid`), taskset hash, `step_refs` (the backend reference of each submitted step, an AiiDA process uuid today), approval time, `approval_uuid` (the current approval node) and `approved_by`, overridden flags, `stop_requested`, pause reason and code, `supersedes` and `superseded_by`, and the `observed` snapshot. Events carry one global autoincrement `seq`, a nullable `plan_id`, an `investigation` (indexed with `seq`, for `what_changed`), `kind`, `at` and a JSON `detail`. `plans.sqlite` is the working log; what an archive needs is on AiiDA nodes (`docs/provenance.md`). Plan IDs are `plan_` plus 12 hex digits. All plan writes run on the single AiiDA worker thread, so approve and `advance` are serialised and a step cannot be submitted twice. Row locks are only needed if the service ever runs as more than one process. The schema has no migrations: a database made before `observed`, `events.at`, `step_refs`, or the investigation, session and approval columns must be removed or recreated.

Every submitted process gets the stamps of section 4.4 before it reaches the broker. If the service crashes between submit and recording the UUID, the reconciler finds the process by its `plan_id` and `step` extras instead of submitting again, and adds it to the investigation Group. AiiDA stays self-describing even if the plan table is lost.

The reconciler runs every 30 s. Per pass it calls `advance` on active plans (which also observes them), ends sessions idle for longer than `session_idle_timeout` (a `session_ended` event with `ended_by: timeout`), reports "delayed" for plans with live processes while the daemon is down, and revives processes whose broker tasks were lost (older than an hour, only while the daemon runs). A stopped daemon leaves processes non-terminal with no error; the service checks daemon health (a heartbeat file written by the daemon container, or the local daemon client) and reports "delayed".

Database: PostgreSQL (`core.psql_dos`). Broker: RabbitMQ, the only broker aiida-core 2.x ships.

Threading: AiiDA storage is thread-bound. All AiiDA calls run on one controlled worker thread (`worker.py`).

Compute targets:

- aiida-tasks ships a YAML of presets for Computers and Codes (`presets/compute.yaml`): localhost, the SCARF Slurm partition (disabled until the account and paths are confirmed), and the codes `janus` (container), `feff`, `python`, `pw` (the QE container) and `script` (`/bin/echo` placeholder) on localhost. They are applied with AiiDA's API (`compute apply`), which skips existing ones and replaces a stored code whose image changed. The operator's `config.yaml` then maps each task role to a code per target, and sets each target's flat scheduler resources and `max_concurrent`.
- Per-user setup is `aiida-tasks compute configure scarf --username ... --ssh-alias scarf`. It runs `verdi computer configure core.ssh_async` and `verdi computer test`. AiiDA stores only the alias, username and key path. Keys stay in `~/.ssh` or the ssh agent and never pass through goldilocks, HTTP or a model. SCARF needs no MFA.
- A goldilocks settings panel for this comes later, as a client of an approver-only `POST /compute/configure` that takes a username and alias, never key material.
- Transport failures pause the process, which shows as `needs_attention`.
- aiida-feff's README says the daemon is killed below about 4 GB of RAM (symptom: exit 137). The service host needs at least 8 GB to cover the daemon, the MACE container and headroom. Check the daemon's memory on the first real run.

QE on the local target. `PwCalculation` runs with MPI, so AiiDA wraps the engine command as `mpirun -np N ...`. The daemon image has no MPI, and a host-side launcher would start N separate containers. The daemon and service images therefore install `deploy/mpirun-docker.sh` as `/usr/local/bin/mpirun`. It takes `-np N`, passes N to `deploy/qe-docker.sh` as `QE_MPI_PROCS`, and runs the command once. `qe-docker.sh` starts the ranks with the container's own `mpirun -np $QE_MPI_PROCS`. Neither the task, the kernel nor the SCARF target changes (a real cluster `mpirun` still works there). The NVIDIA NGC `quantum_espresso:qe-7.3.1` image is a GPU build (NVHPC, cuFFT) and aborts without a GPU (`mp` module, error 9035), so `deploy/qe/Dockerfile` builds a CPU image (QE 7.4.1, MPICH, OpenMP, ScaLAPACK, ELPA, GIPAW), tagged `aiida-tasks-qe:7.4.1` by the build-only compose service `qe-image`. The preset points `pw@localhost` at it. Neither problem shows in unit tests, which never start a container. Checked on the VM by running the failed calculation's own input through the daemon (shim, `qe-docker`, container `mpirun`): 1 and 2 ranks both converge in 9 iterations to the same energy (-128.63263895 Ry for the 2-atom NaCl cell).

Retention: none in the MVP. AiiDA keeps everything. A target's `clean_workdir` (default true) removes the remote work directory after a step, for the processes that have the input. The approval card shows the estimated stored size from `predict()`. aiida-mlip stores the trajectory twice (`traj_file` and `traj_output`); raise that upstream.

Observability: one correlation ID runs from the chat turn through the plan to each process. Every operation is logged. The event log records what happened to each plan.

## 14. Testing

Unit tests run in the dev image (`make test`) on an in-process AiiDA profile (sqlite backend, no broker). They do not start RabbitMQ, Postgres or any container. Real FEFF cannot run on the arm64 dev machine, so tests use a fake FEFF script.

Structural, on every change:

- Schemas are valid; dry-run builds work; units are declared. `tests/test_conformance.py` runs this for every loaded task (6.8).
- Nothing in the daemon environment imports torch, mace or janus calculators (the `mlip.*` tasks only build aiida-mlip inputs; no test enforces this beyond the package's dependencies). The pure kernel modules import without AiiDA (`test_import_isolation.py`), and the kernel names no engine or role (`test_kernel_names.py`).
- A step reference to an output port of the wrong type is rejected at propose time.
- The MCP tool set, the HTTP routes and the CLI commands match `ops.py`, and approver routes are absent from MCP. The runtime skill names every agent command and tool and ships as package data. `docs/openapi.json` matches the app.

Service:

- `propose_run` rejects bad inputs, policy violations, partial occupancy and zero cells.
- An agent token calling approve, continue or stop gets 403.
- Approval is refused for a plan whose task fingerprint changed.
- Approval stores an approval node in the investigation Group with the documented content. A step whose transport, computer, code or options changed, whose predicted quantity grew, or that breaks a limit pauses with `differs`, and filling in a reference does not. `continue` on that pause stores a superseding approval for the paused step (refused with `differences_changed` when the differences are no longer the ones shown), and later steps that still match run under it while any that differ pause in turn. The approver token is checked against `approver_token_sha256`, and the CLI refuses without a terminal.
- Every stamp is on a submitted process, and the process, environment node and approval node are Group members.
- Investigation, session and idle-timeout lifecycle (including a late transcript for a timed-out session and `what_changed` keeping a session alive); transcript redaction and truncation; `what_changed` order and paging.
- Two concurrent `advance` calls submit a step once.
- A crash between submit and recording the UUID is recovered by the reconciler without a second submission.
- `check` writes nothing. A transition is recorded as one `state_changed` event, whichever of approve, advance or the reconciler sees it first.
- `advance` pauses when a real quantity (for example the FEFF job count) exceeds the approved value.
- Stop kills the running step and its children.
- Absorber indices survive the supercell and the MD run. Derived structures carry provenance.

Scientific, scheduled, owned by the plugins: reference cases on real codes, for example a synthetic trajectory with a known χ(k).

Agent: the eval in section 12.

## 15. Risks

- The janus version in the container can drift from aiida-mlip's. The preflight catches it.
- aiida-mlip's MD parser has a bug: if the summary YAML fails to parse, it raises `UnboundLocalError` instead of returning an exit code. Report it upstream. Until it is fixed, that failure shows as `excepted`.
- The MD flags are thin until aiida-mlip provides real ones. An unequilibrated or drifting run will pass the MVP flags. The approval card and `skip_frames` are the only guard.
- `script.shell.v1` runs whatever the operator registers, with agent-chosen arguments. The registered executable must be safe with arbitrary arguments.
- Local open-weight models may not handle the tool surface. The eval will show this.
- BYOK privacy: structures and results go to the provider.

## 16. Open items

1. A final name, if `aiida-tasks` does not stick. It appears in the entry-point group, CLI, config path and MCP server name.
2. Upstream issues: aiida-mlip parser bug, duplicate trajectory output, MD flags; aiida-feff time-based equilibration default and zero-cell check.
3. Port to aiida-core 3.x.
4. **Config mount.** The service mounts `aiida_config` read-write, which breaks the rule in section 4.3 (config read-only). The reason: `init-config` writes `plan_db` as `plans.sqlite` under the config directory, and the service writes that file. Moving it needs a decision, because the VM's plan database lives in that volume. Options: a separate state volume, or keeping the database in the config volume and accepting the read-write mount. The daemon also keeps read-write access, to write its heartbeat file.
5. **SCARF target.** The example config maps only `pw` on `scarf`. `dft.scf.v1` declares only `local`, and the example policy lists only `local` for every task, so no task runs on SCARF yet. `mlip.md.v1` and `exafs.ensemble.v1` declare `scarf`, but need `janus`, `feff` and `python` mapped there too, or proposals on `scarf` fail with `missing_role_code`. Enabling `dft.scf.v1` on SCARF changes its targets, hence its fingerprint.
6. **`submit_failed` on the first step cannot be retried.** `continue` resubmits a paused step only when an earlier step has finished. When step 0 itself could not be submitted, nothing can be continued, and the guidance says to propose again.
7. **`script.shell.v1`.** It requires a structure input. Its arguments are bounded in the task (shape only), not by a policy allowlist. `ShellJob` fails the step (exit 410) when the script writes to stderr, so a script that logs there fails. `script@localhost` is a `/bin/echo` placeholder.
8. **goldilocks system prompt is static.** It is a fixed string in goldilocks's `tool.py` and does not fetch `aiida_tasks_guide`.
9. **The compose overlay is untested with docker on the VM** since it moved to the goldilocks repository.
10. **`open` mode is not built.** `policy_mode: open` is rejected at load, and `capabilities` reports `plan` for every transport. Agents propose registered tasks only, and `trust` is always `registered`.
11. **The goldilocks approver token.** goldilocks keeps reading its approver token from its own file. The service stores only the hash, so the server holds no plaintext token, but an agent running as the same OS user as goldilocks could read that file. Revisit before any hosted or shared use, for example by having the approval card ask the person for the token and keep it in browser memory.
12. **Session `last_seen`** is updated only by calls that carry a `session_id` (`propose_run`, `create_investigation`, `update_investigation`, `what_changed`, `session_end`). An agent that waits for a long run without polling `what_changed` with its `session_id` can reach `session_idle_timeout` and have its session ended by the reconciler. `what_changed` with that ended session still returns the events (with the `session_ended` event). It can still upload its transcript through `session_end` afterwards, but starts a new session to carry on.

Resolved:

- aiida-mlip `MD.outputs.traj_output` is a `TrajectoryData` that `feff.ensemble` accepts directly.
- MACE-MP-0 is MIT.
- The broker is RabbitMQ.
- Kill propagates to children and scheduler jobs on 2.8.
- feff placement: one host with at least 8 GB, or SCARF.
- Results resolve the task version from the `task_version` extra.
- The goldilocks edits listed in section 17.

## 17. goldilocks-agent

goldilocks is one client. Its repository is separate, and nothing here depends on it. The edits that followed from this design were made there, and the list below separates what is done from what is open.

Done, as read in the checkout `/Users/jks/orca/goldilocks-agent-aiida-tasks` (branch `aiida-tasks-refactor-g`; whether it is merged was not checked):

- `docs/goldilocks-agent-design.md` §15, 15.1, 15.4, 15.5 and 18 describe the service as the AiiDA boundary, reached over HTTP, with the AiiDA profile and compute credentials in aiida-tasks, SSH keys in `~/.ssh`, and goldilocks holding only the agent token and, in local mode, the approver credential. `docs/tools.md` describes the AiiDA tool as an aiida-tasks client.
- The AiiDA tool is refused in shared-deployment mode, in code (`server.py`, `tools/__init__.py`).
- The event feed with a persisted cursor, tool text from `search_tasks` and `next_actions`, TypeScript types generated from `docs/openapi.json`, views through `Envelope.views`, queue state, and `fingerprint_changed` and `step_blocked` pauses (section 11).
- The compose overlay and the VM sync script moved to `deploy/aiida-tasks/` there.
- Its docs say `preflight_failed` is not an event: the service does not emit it. A task that becomes unavailable shows only in `search_tasks` (and as an Issue at propose).

Still open:

- The system prompt is a static string (section 16, item 8).
- It was written before investigations, sessions, why notes and `[[aiida:<uuid>]]` citations. It does not yet create an investigation per project, start a session per thread, upload transcripts, or poll `what_changed`.
- The overlay on the VM (section 16, item 9).

## 18. Relevant code

- aiida-feff: a sibling checkout (`stfc_aiida-feff`). Workchain at `src/aiida_feff/workflows/ensemble.py`. The `agent-api` branch adds `protocols.py`, `validation.py`, `summary.py` and `remediation.py`, described in its `AGENTS.md` and README section 8. Example: `examples/example_ensemble_synthetic.py`.
- aiida-mlip: `github.com/stfc/aiida-mlip`, `aiida_mlip/calculations/md.py`, `parsers/md_parser.py`, `helpers/converters.py`.
- aiida-quantumespresso (`PwBaseWorkChain`) and aiida-shell (`ShellJob`).
- goldilocks-agent: the sibling checkout (`junwen94/goldilocks-agent`). `src/goldilocks_agent/graph.py` (interrupts), `server.py`, `config.py`, `tools/aiida_tasks/` (client, tool, poller), `tools/structure_search/`. Docs as listed in section 17.
- aiida-core: `src/aiida/engine/launch.py`, `src/aiida/engine/processes/control.py`, `src/aiida/plugins/factories.py`.
- aiida-agents (reference only, a sibling checkout): ADR-07, 08, 10 and 11.

## 19. Next steps

1. On the VM: remove or recreate the plan database (no migrations; the schema changed), and re-propose any `dft.scf.v1` plans (their fingerprint changed, so old approvals are refused).
2. Integration test on the VM of all four tasks, with `doctor` clean on every target: MD then EXAFS, MD then `dft.scf.v1` on `final_structure`, and `script.shell.v1` with a vetted script in place of `/bin/echo`.
3. Verify the goldilocks overlay on the VM with docker, from the goldilocks repository.
4. Decide the config mount (section 16, item 4).
5. Build the tool-surface eval. Decide whether goldilocks should build its prompt from `aiida_tasks_guide`.
6. File the upstream issues in section 16.
7. More tasks, each one `WorkChainTask` module, one entry point and a `CASES` entry where needed: Hubbard, muon stopping (`dft.relax.v1` and `dft.bands.v1` are done). Enable SCARF once its codes are mapped.
8. Deferred: a backend abstraction, if a second execution backend appears, and aiida-core 3.x.

## 20. Refactor history

The design above is the result of these stages. Each is in the sections named; this list is only a record.

0. **Kernel and transports.** The kernel with no engine names, `Task` and `View` contracts, plan store, policy with targets and named limits, registry with fingerprints, HTTP, MCP and CLI over one operation table, `step_refs` (was `step_pids`), subclass-aware references, AiiDA-free kernel imports, the `calcjobs` quantity.
1. **Third task.** `dft.scf.v1` forced six general fixes: scheduler options split from resources, a per-job `omp_threads`, predicted species for chained structures, optional code roles, profile-aware `preflight`, units from the declaration.
2. **Read-only check, explicit advance, events.** `check` stopped moving plans. `advance` became an operation, and the reconciler advances every 30 s. Plans keep an observed snapshot, and `Execution.observe` writes `state_changed` events to a cursor feed.
3. **Guidance and wire contract.** Task `usage` and `examples`, `next_actions`, the `aiida_tasks_guide` prompt, enums as `Literal` types, and the committed OpenAPI snapshot.
4. **Derived structures.** The supercell became the general `derive_structure` hook with `Derivation`, `derive_prediction` and provenance. The plan `structures` entries lost `supercell`.
5. **Workchain tasks.** `WorkChainTask` and `qe_common`; `dft.scf.v1` ported onto them without a version bump, with its fingerprint changing.
6. **Dependencies.** aiida-quantumespresso moved from 4.17 to 5.1, and aiida-shell was added.
7. **Client move.** The goldilocks compose overlay and VM sync script moved to the goldilocks repository, and the deploy README became client-neutral.
8. **Conformance and scripts.** The conformance suite, and `script.shell.v1` over aiida-shell.
9. **Views.** The `series` view replaced the fixed series route, `NodeDescriptor.series_url` and `Envelope.extra["series_url"]` and the EXAFS code in the kernel. The earlier `docs/results-series-handoff.md` was folded into section 6.7 and deleted.
10. **Local QE.** An MPI shim and a CPU QE image (section 13).
11. **Provenance, Phase 1.** Investigations, sessions with redacted transcripts, `what_changed` and `capabilities`; the stamp set and the environment record on every process; approval nodes, re-approval when a step differs, approver identity, and the hash-only, terminal-only approver token; UUID citations; `clean_workdir` from the target; `exafs.chir.v1` and the stored `chir` output; `uv.lock` (sections 4.2 to 4.6, `docs/provenance.md`).
