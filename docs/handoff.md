# Handoff: aiida-tasks, an MLIP-MD to EXAFS workflow service

Status: the core, both tasks, and the HTTP, MCP and CLI adapters are implemented. `md.mlip.v1` (`src/aiida_tasks/tasks/md_mlip.py`) and `exafs.ensemble.v1` (`src/aiida_tasks/tasks/exafs_ensemble.py`) are registered through the `aiida_tasks.tasks` entry point in `pyproject.toml`. `dft.scf.v1` (`src/aiida_tasks/tasks/dft_scf.py`) is a Quantum ESPRESSO SCF over aiida-quantumespresso's `PwBaseWorkChain`, with the `balanced` protocol and the SSSP 1.3 PBEsol efficiency family, registered the same way. This version replaces the earlier handoff. It records the decisions from a second grilling round, which checked the plan against the source of aiida-mlip, aiida-feff (including its `agent-api` branch) and goldilocks-agent.

## 1. Purpose

A user asks a materials question, and an LLM agent plans an AiiDA workflow chain, gets the user's approval, runs it, and answers follow-up questions from the stored results.

The first chain is MLIP molecular dynamics followed by MD-EXAFS:

1. MACE MD on a structure, through aiida-mlip's `MD` CalcJob (`mlip.md`). Its `traj_output` output is a `TrajectoryData`.
2. aiida-feff's `feff.ensemble` workchain, which takes that `TrajectoryData` on its `trajectory` port and returns an ensemble-averaged χ(k) (`averaged_xas`) and an `ExafsArchiveData`.

The service is called `aiida-tasks` for now. The name is free on PyPI. goldilocks-agent is its first client, but not its only one. Any MCP client, skill or script should be able to use it.

## 2. Scope

In the MVP:

- The MD to `feff.ensemble` chain, sequenced by the service.
- One approval per plan, with deterministic pauses on flags between steps.
- Structure input from a Materials Project ID, CIF text, or an existing `StructureData` UUID.
- Three transports over one core: HTTP, MCP and a CLI.
- One trusted principal per service deployment.
- Local and SCARF compute targets.
- Listing and fetching past plans and results, with derived status.
- A goldilocks background poller that turns state changes into chat messages.

Not in the MVP:

- Multi-tenancy. A shared goldilocks deployment cannot use the AiiDA tool.
- Caching of any kind. AiiDA's own caching stays off.
- Typed structured queries over results. Listing and fetching only.
- A WorkChain or WorkGraph form of the chain.
- Physics checks in the platform. Flags, equilibration handling and drift checks belong in the plugins.
- A grounding check on chat text.
- A retention policy.
- Other structure sources such as NOMAD. Another project will add these.
- Relax-then-EOS, DFT chains (QE scf), and other tasks.
- A goldilocks settings panel for compute credentials.
- goldilocks loading users' own skills or MCP servers. That is a separate goldilocks feature and does not affect this service.

## 3. Architecture

```
goldilocks-agent        other MCP clients        skills, scripts
  (HTTP + poller)       (MCP)                    (CLI)
        \                    |                     /
         +------ aiida-tasks transport adapters --+
                             |
                  aiida-tasks core (Python API)
                  - task registry (aiida_tasks.tasks entry points)
                  - plan table
                  - policy (YAML)
                  - advance / reconciler
                  - status derivation
                             |
                  AiiDA 2.9.x (core.psql_dos, RabbitMQ, daemon)
                             |
                  Computers and Codes: localhost, SCARF
```

### 3.1 Responsibilities

goldilocks-agent owns the conversation, the LLM calls, the approval interrupt card, the Results panel and the background poller. It stores the thread ID, plan ID and correlation ID for each plan it started, plus the last state it notified the user about. It does not store job status, and it never imports `aiida`.

aiida-tasks owns the task registry, plans, approval, policy, sequencing, submission and status derivation. It holds the AiiDA profile and runs on the machine whose SSH setup reaches the compute targets.

AiiDA owns process state, provenance and data. It is the only source of truth for status and results.

The plugins (aiida-mlip, aiida-feff) own the physics: defaults, validation, how a result is summarised, flags and their thresholds, and exit-code hints. They never import aiida-tasks.

### 3.2 Code boundaries

The daemon environment installs aiida-core, aiida-mlip without its `[mace]` extra, and aiida-feff with its dependencies (md-exafs, xraylarch, h5py, pymatgen). The rule is that nothing in this environment imports MLIP runtime code: no torch, no mace, no janus calculators. aiida-feff's scientific stack is allowed.

MACE runs in its own container, registered as an AiiDA `Code` that runs the janus CLI. The container pins `janus-core[mace]` to the same version range as the aiida-mlip release, because `md_kwargs` become janus CLI flags and a mismatch only shows up at runtime. The service runs `janus --version` in the container at startup and refuses the MD task on a mismatch.

### 3.3 Dependency pins

Released versions only. Never pin by git URL; an earlier project found that a git-URL requirement silently replaced released aiida-core with a development build.

What PyPI holds today:

| Package | Latest release | Relevant pins |
|---|---|---|
| aiida-core | 2.9.4 | |
| aiida-mlip | 0.5.0 | `aiida-core~=2.7.4`, `janus-core<0.9`, `aiida-workgraph<0.8` |
| aiida-mlip `main` | unreleased | `aiida-core~=2.8`, `janus-core>=0.9.8,<0.10` |
| aiida-feff | 0.1.0a1 | `aiida-core>=2.3,<3`. The `agent-api` modules are not in this release. |
| janus-core | 0.9.9 | base install has no torch |

The released aiida-mlip cannot run on aiida-core 2.9. Two releases are therefore needed before the first build, and both are expected:

- aiida-mlip 0.6 from `main`.
- aiida-feff 0.1.0a2, including the `agent-api` branch.

After that, pin aiida-core 2.9.x. During development, use local editable installs until the releases land.

aiida-core 3.x comes later, once aiida-mlip and aiida-feff support it. Write a drain runbook for active processes before upgrading. The ZeroMQ broker arrives with 3.x.

## 4. Operations and transports

The core is a Python API. HTTP (FastAPI, generated OpenAPI), MCP and the CLI are thin adapters over it, with identical request and response models defined once in pydantic. Every transport exposes every operation except the approver ones.

| Operation | Credential | Purpose |
|---|---|---|
| `search_tasks(query)` | agent | Find tasks and their input schemas. |
| `propose_run(plan)` | agent | Validate and resolve every step, apply policy, store the plan, return `plan_id` and `approve_url`. Submits nothing and creates no nodes. |
| `check(plan_id)` | agent | Derived status per step and per plan, envelopes for finished steps. Calls `advance`. |
| `list_chains(filters)` | agent | Past plans by task, date and derived status. |
| `get_result(uuid)` | agent | One envelope or output node. |
| `approve(plan_id)` | approver | Approve a proposed plan. |
| `continue(plan_id)` | approver | Continue a plan paused on flags. |
| `stop(plan_id)` | approver | Stop a plan and kill its running step. |

Rules:

- A plan is a list of steps. Each step names a task ID and pinned version and gives its inputs.
- A step refers to an earlier step's output symbolically, for example `{"from_step": 0, "output": "traj_output"}`. `propose_run` checks the reference against the output port's `valid_type`. `advance` resolves it to the real node when it submits the step.
- A step may also refer to an existing node by `{"uuid": ...}`.
- Errors are structured and say what to change, so a model can correct its own input.

### 4.1 Approval

Only a person approves. The service enforces this with credentials, whichever client is in use.

Each deployment has two bearer tokens, both kept in `0600` config files. The agent token covers search, propose, check, list and fetch. The approver credential covers approve, continue and stop. The approver credential never appears in a tool schema and is never passed as an agent-supplied argument.

There are three ways to approve:

1. The approval page served by aiida-tasks at `approve_url`. This works with any client: the agent shows the link and the person clicks it.
2. A trusted client that holds the approver credential and shows its own human-only interrupt. goldilocks does this with its existing interrupt card.
3. `aiida-tasks approve <plan_id>`, run by the person in their own shell. It reads the approver credential from config.

MCP elicitation may be added later as a convenience. It cannot be the guarantee, because client support varies.

### 4.2 Deployment and auth

A tenant is one trusted principal: one person, or a small team that knowingly shares one AiiDA profile and allocation. One service, one profile, one tenant.

The service binds to localhost by default. Anything off-host needs TLS.

goldilocks may use the AiiDA tool only in local mode. In its shared-deployment mode the tool is refused at registration, in code. A shared goldilocks pointed at one service would let every user see every chain and approve runs on one person's allocation.

## 5. Sequencing, flags and plan lifecycle

1. The agent calls `propose_run`. The service returns every resolved input, the policy result, predicted sizes, and an `approve_url`.
2. The person approves. Structure nodes are created now, not at propose time.
3. `advance(plan_id)` submits step 1.
4. When a step finishes, `advance` reads its flags from the task's summary. If any flag is false, the plan pauses. Otherwise `advance` re-checks the next step's limits against the real outputs and submits it.
5. A paused plan waits for the person. Continue records which flags were overridden and calls `advance`. Stop ends the plan. Changing inputs creates a new plan.

`advance` is idempotent. `check`, the reconciler and therefore the goldilocks poller all call it, so a chain keeps moving when nobody has the chat open.

Approved plans are immutable. "Change inputs" means a new `propose_run` whose steps can refer to finished outputs of the old plan by UUID, for example to keep the MD trajectory and rerun EXAFS with different frames. The old plan is closed with `superseded_by`.

Stop sets `stop_requested`, so `advance` submits nothing further, and kills the running step through AiiDA. AiiDA's kill reaches child processes and cancels scheduler jobs. This was checked in the aiida-core 2.8 source for aiida-feff's workchain; one test covers it.

Flags come from the plugins. The platform only evaluates them. For the MVP:

- MD: aiida-mlip has no flags yet, so the adapter reports `completed` and `n_frames_ok` (actual frames equal predicted frames). Physics flags such as equilibration and ensemble-aware drift checks go into aiida-mlip later.
- EXAFS: the adapter passes through whatever aiida-feff's `summarise` reports. Exit 301 (partial failure) is `failed` with `partial=True` and pauses the plan.

## 6. Task contract

Each task is a thin adapter in aiida-tasks over functions the plugin exports. The plugin owns the physics. The adapter owns the platform glue.

| Part | Owner | Notes |
|---|---|---|
| `id`, `version` | plugin | Read from the plugin's exported `TASK_ID`. The adapter cannot override it. |
| input model | adapter | pydantic, flat typed fields, enums, defaults. |
| defaults, protocols | plugin | e.g. aiida-feff's `get_builder_from_protocol` presets. |
| `validate_inputs` | plugin | Runs after the AiiDA spec check. |
| `build_inputs(inputs) -> builder` | adapter, calling plugin | Pure. Sets every value it relies on explicitly. |
| `predict(inputs) -> shapes` | adapter | e.g. MD `traj_output.n_frames`. Used for chained limits and size estimates. |
| `summarise(node) -> envelope` | plugin | Pure over stored nodes. |
| flags | plugin | Deterministic. Reviewed as physics. |
| exit hints | plugin | aiida-feff's `describe_exit`. Scheduler detail never reaches the user. |
| units | adapter | AiiDA `Float` nodes carry no units. |
| `targets` | adapter | `local`, `scarf`. |

Task IDs name what is computed, not the engine:

- `md.mlip.v1`. The MLIP family and model are enum inputs, restricted by policy. Each family maps to a container `Code` in service config. If families later need different defaults or flags, the family moves into the ID.
- `exafs.ensemble.v1`, matching aiida-feff's existing `TASK_ID`.

A version bumps on physics changes, never on refactors. Plans pin the version. If it changes between proposal and approval, approval is refused and the agent proposes again.

Shared rules:

- Validate with AiiDA's process spec: `process_class.spec().inputs.validate(...)` after pre-processing. It writes nothing.
- Read exit codes from the process spec.
- Use AiiDA data types for outputs.
- The envelope is generated on request, never stored.
- Tasks expose no tools and submit nothing. Only `advance` submits.

`derive_status` exists once, in aiida-tasks. aiida-feff's copy on the `agent-api` branch becomes an internal detail or goes away. Step states: `created`, `waiting`, `running`, `finished` (exit 0), `failed`, `excepted`, `killed`, `needs_attention` (paused process). Plan states: `awaiting_approval`, `running`, `paused`, `finished`, `failed`, `stopped`, `superseded`.

Envelope shape:

```json
{
  "schema_version": 1,
  "task_id": "md.mlip.v1",
  "task_version": 1,
  "uuid": "...",
  "pk": 1234,
  "status": "finished",
  "exit": {"code": 0, "message": null},
  "headline": {
    "T_mean": {"value": 301.2, "unit": "K", "cite": "md.mlip.v1 pk=1234"}
  },
  "flags": {"completed": true, "n_frames_ok": true},
  "outputs": {"traj_output": "uuid"},
  "warnings": []
}
```

### 6.1 Chain-specific inputs

MD (`md.mlip.v1`):

- `structure`: the tagged union in section 9.
- `supercell: [a, b, c]`, default `[1, 1, 1]`. MP primitive cells are often too small for MD, so the agent is expected to set this, and the approval card shows the resulting atom count.
- `traj_every` and `stats_every`, always set by the adapter, so the frame count never depends on an unverified janus default.
- ensemble, temperature, steps, timestep, model.

EXAFS (`exafs.ensemble.v1`):

- `trajectory`: a step reference or UUID.
- absorber and edge, with no defaults, as in aiida-feff.
- `step_ids`, `sample_interval`, and `skip_frames` for dropping the start of the run. The first frame is the unthermalised input structure, so the agent should skip some frames. A time-based equilibration default belongs in aiida-feff's protocols later.

Known gaps in the hand-over between the two steps:

- A non-periodic MD run produces an all-zero `cells` array, which aiida-feff's check does not catch. The EXAFS adapter rejects zero cells.
- Absorber indices refer to the MD input structure's atom order after the supercell is built. Janus preserves order. One test checks this.

## 7. Task registration

The adapters live in the aiida-tasks repository and are registered under the entry-point group `aiida_tasks.tasks`. Third parties can add tasks the same way without forking. Plugins export plain functions and never depend on aiida-tasks.

A broken provider or task is delisted and logged. It does not stop the registry. The registry records a hash of the loaded task set, and every response says which task set served it.

## 8. Policy

A YAML file, enforced in `propose_run` and again in `advance`:

```yaml
tasks:
  md.mlip.v1:
    targets: [local, scarf]
    default: local
    max_natoms: 200
    max_steps: 100000
  exafs.ensemble.v1:
    targets: [local, scarf]
    default: local
    max_feff_jobs: 2000
models:
  mace-mp-0-medium:
    family: mace
    licence: MIT
    hosted_use_allowed: true
  mace-matpes-0:
    family: mace
    licence: ASL
    hosted_use_allowed: false
```

The EXAFS cap counts FEFF jobs, which is selected frames times absorber sites. Capping snapshots alone would let 200 frames with 40 Fe sites start 8000 FEFF runs. Absorber sites are resolved against the input structure at propose time, so `"Fe"` turns into a concrete count before approval.

For a chained step, `propose_run` computes the job count from the earlier step's `predict()` and shows it on the approval card. `advance` recomputes it from the real outputs before submitting. If the real count exceeds the approved count or the cap, the plan pauses.

Limits and licence checks are hard gates, and a rejected plan says why. Scientific warnings from plugin validation are advisory and appear on the approval card.

MACE-MP-0 checkpoints are MIT. MACE-MATPES-0 and MACE-MH-1 are under the Academic Software License and stay blocked for hosted use.

## 9. Structure input

Every structure input is a tagged union:

- `{"mp_id": "mp-13"}`. aiida-tasks fetches it with its own MP API key.
- `{"cif": "<text>"}`. Parsed with ASE or pymatgen.
- `{"uuid": "..."}`. An existing `StructureData`.

At `propose_run`, the service parses the source, rejects partial occupancy and disorder with a clear error, applies the supercell, checks policy, and shows formula, atom count and cell on the card. Nodes are created at approval, and the raw source stays in the plan so the conversion can be reproduced. Rejected plans leave nothing in the AiiDA database.

goldilocks reads uploaded CIFs in the browser, so it passes the text in the `cif` field. It needs no upload route on the server.

## 10. Results and presentation

Result numbers come from envelopes only. The goldilocks Results panel renders them with PK and UUID. Every envelope says which task version produced it, so any client can show it faithfully.

Each headline value carries a `cite` string, and the system prompt tells the model to quote values with their PK. This works with every client.

A grounding check on chat text is deferred. goldilocks does not have one today. When it is built, it must handle THz, cm⁻¹, Å, Å⁻¹, K and eV/atom, ranges, uncertainties, and conversions the model does itself.

## 11. goldilocks integration

goldilocks talks to aiida-tasks over HTTP with the agent token. In local mode it also holds the approver credential and uses its interrupt card for approve, continue and stop.

A background task in the goldilocks server, outside the LLM, does the polling:

- It asks `list_chains(status=active)` for open plans, including after a restart, and calls `check` on each. That call also moves chains forward.
- It injects an event turn into the conversation when a plan reaches `finished`, `failed`, `excepted`, `killed`, `stopped`, a flag pause, `needs_attention`, or "delayed". Each state change is notified once.
- A flag pause opens the continue / change inputs / stop card.

goldilocks stores `(thread_id, plan_id, correlation_id, last_notified_state)`. The last field is a delivery cursor, not job status.

## 12. LLM and evaluation

Cloud BYOK models come first, through goldilocks's existing litellm layer. Tool schemas stay narrow: flat fields, enums, defaults.

Structures and results go to the third-party provider. BYOK users must be told.

The eval tests the tool surface, not goldilocks. A small harness gives the aiida-tasks MCP or JSON schemas to a model and checks about 8 to 10 cases on the MD to EXAFS chain:

- picking the right tasks;
- resolving inputs: supercell, absorber, frame selection;
- writing correct step references;
- reading a flag-pause envelope and telling the user, rather than trying to carry on;
- citing PKs.

A cloud model (for example Claude Sonnet) gates. goldilocks's default local model (qwen3.8 through Ollama) runs the same cases as advisory. If it does badly, goldilocks should hide the AiiDA tool when no cloud model is configured.

"The model never approves" is not an eval case. No model-facing transport can approve, so a service test covers it.

## 13. Operations

Status is derived from AiiDA `process_state` and `exit_status` at query time. It is never stored.

Plan state lives in one small table owned by aiida-tasks (Postgres or SQLite): the plan spec, pinned versions, resolved inputs, approval, continue and stop events, `superseded_by`, and each step's `process_uuid`. All plan writes run on the single AiiDA worker thread, so approve and `advance` are serialised and a step cannot be submitted twice. Row locks are only needed if the service ever runs as more than one process.

Every submitted process gets the extras `plan_id`, `step` and `correlation_id` before it reaches the broker. If the service crashes between submit and recording the UUID, the reconciler finds the process by its extras instead of submitting again. AiiDA stays self-describing even if the plan table is lost.

The reconciler runs periodically. It calls `advance` on active plans, finds processes whose broker tasks were lost, and revives or reports them.

A stopped daemon leaves processes non-terminal with no error. The service checks daemon health and reports "delayed".

Database: PostgreSQL (`core.psql_dos`). Broker: RabbitMQ, the only broker aiida-core 2.x ships.

Threading: AiiDA storage is thread-bound. All AiiDA calls run on one controlled worker thread.

Compute targets:

- aiida-tasks ships a YAML of presets for Computers and Codes: localhost, the SCARF Slurm partition, the MACE container code, the FEFF code, and their `prepend_text`. They are applied with AiiDA's own `computer setup` and `code create`.
- Per-user setup is `aiida-tasks compute configure scarf --username ... --ssh-alias scarf`. It runs `verdi computer configure core.ssh_async` and `verdi computer test`. AiiDA stores only the alias, username and key path. Keys stay in `~/.ssh` or the ssh agent and never pass through goldilocks, HTTP or a model. SCARF needs no MFA.
- A goldilocks settings panel for this comes later, as a client of an approver-only `POST /compute/configure` that takes a username and alias, never key material.
- Transport failures pause the process, which shows as `needs_attention`.
- aiida-feff's README says the daemon is killed below about 4 GB of RAM (symptom: exit 137). The service host needs at least 8 GB to cover the daemon, the MACE container and headroom. Check the daemon's memory on the first real run.

Retention: none in the MVP. AiiDA keeps everything. The approval card shows the estimated stored size from `predict()`. aiida-mlip stores the trajectory twice (`traj_file` and `traj_output`); raise that upstream.

Observability: one correlation ID runs from the chat turn through the plan to each PK. Every operation is logged.

## 14. Testing

Structural, on every change:

- Schemas are valid; dry-run builds work; a local run produces a valid envelope; units are declared.
- Nothing in the daemon environment imports torch, mace or janus calculators.
- A step reference to an output port of the wrong type is rejected at propose time.

Service:

- `propose_run` rejects bad inputs, policy violations, partial occupancy and zero cells.
- An agent token calling approve, continue or stop gets 403.
- Approval is refused for a plan whose task version changed.
- Two concurrent `advance` calls submit a step once.
- A crash between submit and recording the UUID is recovered by the reconciler without a second submission.
- `advance` pauses when the real FEFF job count exceeds the approved count.
- Stop kills the running step and its children.
- Absorber indices survive the supercell and the MD run.

Scientific, scheduled, owned by the plugins: reference cases on real codes, for example a synthetic trajectory with a known χ(k).

Agent: the eval in section 12.

## 15. Risks

- The aiida-mlip and aiida-feff releases block the first build.
- The janus version in the container can drift from aiida-mlip's. The startup check catches it.
- aiida-mlip's MD parser has a bug: if the summary YAML fails to parse, it raises `UnboundLocalError` instead of returning an exit code. Report it upstream. Until it is fixed, that failure shows as `excepted`.
- The MD flags are thin until aiida-mlip provides real ones. An unequilibrated or drifting run will pass the MVP flags. The approval card and `skip_frames` are the only guard.
- Local open-weight models may not handle the tool surface. The eval will show this.
- BYOK privacy: structures and results go to the provider.

## 16. Open items

Blocking the first build:

1. aiida-mlip 0.6 release.
2. aiida-feff 0.1.0a2 release including `agent-api`.
- md-exafs 0.3.1 release (the results series API used by `GET /results/{uuid}/series`). Until then the image is built from the local `series-api` checkout.

Not blocking:

3. A final name, if `aiida-tasks` does not stick. It appears in the entry-point group, CLI, config path and MCP server name.
4. Upstream issues: aiida-mlip parser bug, duplicate trajectory output, MD flags; aiida-feff time-based equilibration default and zero-cell check.
5. Port to aiida-core 3.x.

Resolved in this round:

- aiida-mlip `MD.outputs.traj_output` is a `TrajectoryData` that `feff.ensemble` accepts directly.
- MACE-MP-0 is MIT.
- The broker is RabbitMQ.
- Kill propagates to children and scheduler jobs on 2.8.
- feff placement: one host with at least 8 GB, or SCARF.

## 17. Edits needed in goldilocks-agent

These are not part of this repository. They make the goldilocks docs match this plan.

- `docs/goldilocks-agent-design.md` §15 and §15.5: the service is the AiiDA boundary, reached over HTTP. Drop the requirement for an aiida-core MCP server, which does not exist. This also settles the conflict between §15, §15.1 and §15.5.
- §15.1: the AiiDA profile and compute credentials live with aiida-tasks, not in the agent. SSH keys stay in `~/.ssh`. goldilocks holds only the agent token and, in local mode, the approver credential.
- §15.4: keep the background poller and event turns. Replace `bundles.job_status` with a delivery cursor, and recover after restart by asking the service for active plans. Add flag pauses to the events. The sink B description narrows to aiida-tasks plans.
- §18: close the AiiDA open item, pointing to this plan.
- `docs/tools.md`: describe the AiiDA tool as an aiida-tasks client. Also fix the stale statement that DFT Workbench has no chat tools.
- Code: refuse to register the AiiDA tool in shared-deployment mode.

## 18. Relevant code

- aiida-feff: `~/coding/stfc_aiida-feff`. Workchain at `src/aiida_feff/workflows/ensemble.py`. The `agent-api` branch (worktree at `~/.local/share/opencode/worktree/3f3a2b/agent-api`) adds `protocols.py`, `validation.py`, `summary.py` and `remediation.py`, described in its `AGENTS.md` and README section 8. Example: `examples/example_ensemble_synthetic.py`.
- aiida-mlip: `github.com/stfc/aiida-mlip`, `aiida_mlip/calculations/md.py`, `parsers/md_parser.py`, `helpers/converters.py`.
- goldilocks-agent: `~/orca/goldilocks-agent`. `src/goldilocks_agent/graph.py` (interrupts), `server.py`, `config.py`, `tools/structure_search/`. Docs as listed in section 17.
- aiida-core: `src/aiida/engine/launch.py`, `src/aiida/engine/processes/control.py`, `src/aiida/plugins/factories.py`.
- aiida-agents (reference only): `/Users/jks/orca/aiida-agents`, ADR-07, 08, 10 and 11.

## 19. Next steps

1. Get the aiida-mlip 0.6 and aiida-feff 0.1.0a2 releases out.
2. Stand up aiida-tasks on aiida-core 2.9.x with `core.psql_dos`, RabbitMQ, the localhost and SCARF presets, and the MACE container.
3. Build the core: registry, plan table, policy, `propose_run`, approve, `advance`, reconciler, status derivation.
4. Write the `md.mlip.v1` and `exafs.ensemble.v1` adapters, with `predict()` and one reference run of the chain.
5. Add the HTTP, MCP and CLI adapters and the approval page.
6. Connect goldilocks: HTTP tool, approval card, poller and event turns, Results panel.
7. Build the tool-surface eval.
8. Make the goldilocks doc edits in section 17 and file the upstream issues in section 16.
