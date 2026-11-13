# Handoff: aiida-tasks, an MLIP-MD to EXAFS workflow service

Status: the kernel, the four tasks, the `series` view, and the HTTP, MCP and CLI transports are implemented, after the refactor described in "Refactor outcome" at the end of this document. That section is the current contract. Where the sections above still describe the earlier design, the outcome section wins. The tasks are `md.mlip.v1` (`src/aiida_tasks/tasks/md_mlip.py`), `exafs.ensemble.v1` (`src/aiida_tasks/tasks/exafs_ensemble.py`) and `dft.scf.v1` (`src/aiida_tasks/tasks/dft_scf.py`, a Quantum ESPRESSO SCF over aiida-quantumespresso's `PwBaseWorkChain`, with the `balanced` protocol and the SSSP 1.3 PBEsol efficiency family). They are registered through the `aiida_tasks.tasks` entry-point group in `pyproject.toml`. The EXAFS series view is registered through `aiida_tasks.views`. The decisions from the second grilling round are still recorded here. That round checked the plan against the source of aiida-mlip, aiida-feff (including its `agent-api` branch) and goldilocks-agent.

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
- Three transports over one API: HTTP, MCP and a CLI.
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

goldilocks-agent owns the conversation, the LLM calls, the approval interrupt card, the Results panel and the background poller. It stores the thread ID, plan ID and correlation ID for each plan it started, plus the last state it notified the user about. It does not store job status, and it never imports `aiida`.

aiida-tasks owns the task registry, plans, approval, policy, sequencing, submission and status derivation. It holds the AiiDA profile and runs on the machine whose SSH setup reaches the compute targets.

AiiDA owns process state, provenance and data. It is the only source of truth for status and results.

The plugins (aiida-mlip, aiida-feff) own the physics: defaults, validation, how a result is summarised, flags and their thresholds, and exit-code hints. They never import aiida-tasks.

### 3.2 Code boundaries

The daemon environment installs aiida-core, aiida-mlip without its `[mace]` extra, and aiida-feff with its dependencies (md-exafs, xraylarch, h5py, pymatgen). The rule is that nothing in this environment imports MLIP runtime code: no torch, no mace, no janus calculators. aiida-feff's scientific stack is allowed.

MACE runs in its own container, registered as an AiiDA `Code` that runs the janus CLI. The container pins `janus-core[mace]` to the same version range as the aiida-mlip release, because `md_kwargs` become janus CLI flags and a mismatch only shows up at runtime. The MD task's `preflight` runs `janus --version` in the container. On a mismatch the task is `unavailable` for that target, and `search_tasks` says why.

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

The API is a Python facade (`api.py`). HTTP (FastAPI, generated OpenAPI), MCP and the CLI are thin transports over it, with identical request and response models defined once in pydantic. Every transport exposes every operation except the approver ones. The operation table is `ops.py`.

| Operation | Credential | Purpose |
|---|---|---|
| `search_tasks(query)` | agent | Find tasks: id, version, fingerprint, targets, input schema, outputs, and `unavailable` per target. |
| `propose_run(plan)` | agent | Validate and resolve every step, apply policy, store the plan, return `plan_id` and `approve_url`. Submits nothing and creates no nodes. |
| `check(plan_id)` | agent | Derived status per step and per plan, envelopes for finished steps. Calls `advance`. |
| `get_proposal(plan_id)` | agent | The proposal as returned by `propose_run`, for a card that was lost. |
| `list_chains(filters)` | agent | Past plans by task, date and derived status. |
| `get_result(uuid)` | agent | One envelope or node descriptor, each with its `views`. |
| `get_view(uuid, name, params)` | agent | One read-only view of a result, for example the EXAFS `series`. |
| `approve(plan_id)` | approver | Approve a proposed plan. |
| `continue(plan_id)` | approver | Continue a plan paused on flags. |
| `stop(plan_id)` | approver | Stop a plan and kill its running step. |

Rules:

- A plan is a list of steps. Each step names a task ID and its version, which is required, and gives its inputs. An optional `target` names the compute target; the policy default applies otherwise.
- A step refers to an earlier step's output symbolically, `{"step": 0, "output": "traj_output"}`. `propose_run` checks the reference against the output port's `valid_type`, and it checks that the producer predicts a structure when the reference is a structure. `advance` resolves it to the real node when it submits the step.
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
- EXAFS: the adapter passes through whatever aiida-feff's `summarise` reports. Exit 301 (partial failure) is classified `partial`, which pauses the plan and can be overridden.

`check` reports the pause as `pause_code`. The codes are `flags` (a false flag, or a `partial` outcome), `needs_attention` (a paused process), `fingerprint_changed` (the task changed after approval: propose again), `step_blocked` (a step cannot be built, for example its code is missing on the target) and `submit_failed`.

## 6. Task contract

Each task is a `Task` subclass (`task.py`) in its own module. Task modules live in `tasks/` in this repository, or in a plugin distribution. The plugin owns the physics. The class owns the platform glue. The contract as built is in "Refactor outcome" below.

| Part | Owner | Notes |
|---|---|---|
| `id`, `version` | plugin | Read from the plugin's exported `TASK_ID`. The class cannot override it. |
| input model | adapter | pydantic, flat typed fields, enums, defaults. |
| defaults, protocols | plugin | e.g. aiida-feff's `get_builder_from_protocol` presets. |
| `validate_inputs` | plugin | Runs after the AiiDA spec check. |
| `build_inputs(inputs, ctx) -> builder` | adapter, calling plugin | Pure. Sets every value it relies on explicitly. |
| `predict(inputs, ctx) -> Prediction` | adapter | Quantities for limits (e.g. MD `natoms`, `steps`), output shapes (e.g. `traj_output.n_frames`), and the predicted structure for chaining. |
| `summarise(node) -> envelope` | plugin | Pure over stored nodes. |
| flags | plugin | Deterministic. Reviewed as physics. |
| exit hints | plugin | aiida-feff's `describe_exit`. Scheduler detail never reaches the user. |
| units | adapter | AiiDA `Float` nodes carry no units. Declared in `Task.units`, which is authoritative. |
| `targets` | adapter | The targets the class may run on. The operator config maps its roles to codes and resources per target. |

Task IDs name what is computed, not the engine:

- `md.mlip.v1`. The MLIP family and model are enum inputs, restricted by policy. Each family maps to a container `Code` in service config. If families later need different defaults or flags, the family moves into the ID.
- `exafs.ensemble.v1`, matching aiida-feff's existing `TASK_ID`.

A version bumps on physics changes, never on refactors. Plans pin the version. Approval is refused when any step's fingerprint has changed since proposal, and the agent proposes again. The fingerprint also covers the declarations and the plugin distribution version, so a plugin upgrade refuses the old approvals on purpose.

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
  "warnings": [],
  "extra": {},
  "views": []
}
```

`views` lists the read-only views of the node, each with its `name`, `description`, `url` and `params_schema`. The EXAFS workchain lists `series`.

### 6.1 Chain-specific inputs

MD (`md.mlip.v1`):

- `structure`: the tagged union in section 9.
- `supercell: [a, b, c]`, default `[1, 1, 1]`. MP primitive cells are often too small for MD, so the agent is expected to set this, and the approval card shows the resulting atom count.
- `traj_every` and `stats_every`, always set by the adapter, so the frame count never depends on an unverified janus default.
- ensemble, temperature, steps, timestep, model.

EXAFS (`exafs.ensemble.v1`):

- `trajectory`: a step reference or UUID.
- Its results have the `series` view (`GET /results/{uuid}/views/series`), the plot-ready chi(k) and chi(R) data from md-exafs (see "Views" in `deploy/README.md`).
- absorber and edge, with no defaults, as in aiida-feff.
- `step_ids`, `sample_interval`, and `skip_frames` for dropping the start of the run. The first frame is the unthermalised input structure, so the agent should skip some frames. A time-based equilibration default belongs in aiida-feff's protocols later.

Known gaps in the hand-over between the two steps:

- A non-periodic MD run produces an all-zero `cells` array, which aiida-feff's check does not catch. The EXAFS adapter rejects zero cells.
- Absorber indices refer to the MD input structure's atom order after the supercell is built. Janus preserves order. One test checks this.

## 7. Task registration

Task classes live in the aiida-tasks repository under `tasks/`, or in other plugin distributions. Both are registered under the entry-point group `aiida_tasks.tasks`, and every entry point names its version. Third parties can add tasks the same way without forking. Plugins never depend on aiida-tasks, except for the `Task` and `View` base classes they subclass.

Views are registered under `aiida_tasks.views`. A view is read-only: it renders a stored node for a result route.

A broken provider or task is delisted and logged. It does not stop the registry. Two entry points that claim the same `(id, version)` are both delisted. The registry records a hash of the loaded task set (built from the fingerprints), and every response says which task set served it.

## 8. Policy

A YAML file, enforced in `propose_run` and again in `advance`. Keyed by `task_id@version`, and an entry is required for every version that may run:

```yaml
tasks:
  md.mlip.v1@1:
    targets: [local, scarf]
    default_target: local
    limits: {natoms: 200, steps: 100000}
    allow: {model: [mace-mp-0-medium]}
  exafs.ensemble.v1@1:
    targets: [local, scarf]
    default_target: local
    limits: {feff_jobs: 2000}
  dft.scf.v1@1:
    targets: [local]
    default_target: local
    limits: {natoms: 300}
```

- `limits` are ceilings on named quantities that the task reports in its prediction. Values come only from this file. A quantity the task does not report is not checked. Limits are named, so the MD task has `natoms` and `steps`, and the EXAFS task has `feff_jobs`.
- `allow` lists the allowed values of the task's allowlisted fields, by allowlist name. The task names which field each allowlist covers (`allowlisted_fields`, for example `model` to `model`). A field whose allowlist is missing here is rejected, so the check fails closed.
- `targets` and `default_target` restrict where the version may run. A step on any other target is a hard gate, and `policy.problems` flags a policy entry that names a target the task does not declare.
- Concurrency is not policy. Each target's `max_concurrent` lives in the operator's `config.yaml` (see section 7).
- The removed fields are `hosted`, `models:`, `hosted_use_allowed`, the `concurrency` section, and `max_natoms`, `max_steps` and `max_feff_jobs`.

The EXAFS cap counts FEFF jobs, which is selected frames times absorber sites. Capping snapshots alone would let 200 frames with 40 Fe sites start 8000 FEFF runs. Absorber sites are resolved against the input structure at propose time, so `"Fe"` turns into a concrete count before approval.

For a chained step, `propose_run` computes the job count from the earlier step's `predict()` and shows it on the approval card. `advance` recomputes it from the real outputs before submitting. If the real count exceeds the approved count or the cap, the plan pauses.

Limits and allowlists are hard gates, and a rejected plan says why. Scientific warnings from plugin validation are advisory and appear on the approval card.

Licence text stays with the task's metadata and the policy file. MACE-MP-0 checkpoints are MIT, so the example policy allows `mace-mp-0-medium`. MACE-MATPES-0 and MACE-MH-1 are under the Academic Software License, so they stay off the list until the deployment is licensed for them.

## 9. Structure input

Every structure input is a tagged union:

- `{"mp_id": "mp-13"}`. aiida-tasks fetches it with its own MP API key.
- `{"cif": "<text>"}`. Parsed with ASE or pymatgen.
- `{"uuid": "..."}`. An existing `StructureData`.
- `{"step": 0, "output": "structure"}`. The output of an earlier step, which must be a `StructureData` port. The kernel resolves it at advance and builds the later step on the derived node, with provenance linking the two (see "Refactor outcome").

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

Every submitted process gets the extras `plan_id`, `step`, `correlation_id`, `task_id` and `task_version` before it reaches the broker. If the service crashes between submit and recording the UUID, the reconciler finds the process by its extras instead of submitting again. AiiDA stays self-describing even if the plan table is lost.

The reconciler runs periodically. It calls `advance` on active plans, finds processes whose broker tasks were lost, and revives or reports them.

A stopped daemon leaves processes non-terminal with no error. The service checks daemon health and reports "delayed".

Database: PostgreSQL (`core.psql_dos`). Broker: RabbitMQ, the only broker aiida-core 2.x ships.

Threading: AiiDA storage is thread-bound. All AiiDA calls run on one controlled worker thread.

Compute targets:

- aiida-tasks ships a YAML of presets for Computers and Codes: localhost, the SCARF Slurm partition, the MACE container code, the FEFF code, the QE code, and their `prepend_text`. They are applied with AiiDA's API (`compute apply`). The operator's `config.yaml` then maps each task role to a code per target, and sets each target's scheduler resources.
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
- md-exafs 0.3.1 release (`archive_series`, used by the `series` view at `GET /results/{uuid}/views/series`). Until then the image is built from the local `series-api` checkout.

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

- aiida-feff: a sibling checkout (`stfc_aiida-feff`). Workchain at `src/aiida_feff/workflows/ensemble.py`. The `agent-api` branch adds `protocols.py`, `validation.py`, `summary.py` and `remediation.py`, described in its `AGENTS.md` and README section 8. Example: `examples/example_ensemble_synthetic.py`.
- aiida-mlip: `github.com/stfc/aiida-mlip`, `aiida_mlip/calculations/md.py`, `parsers/md_parser.py`, `helpers/converters.py`.
- goldilocks-agent: the sibling checkout (`junwen94/goldilocks-agent`). `src/goldilocks_agent/graph.py` (interrupts), `server.py`, `config.py`, `tools/structure_search/`. Docs as listed in section 17.
- aiida-core: `src/aiida/engine/launch.py`, `src/aiida/engine/processes/control.py`, `src/aiida/plugins/factories.py`.
- aiida-agents (reference only, a sibling checkout): ADR-07, 08, 10 and 11.

## 19. Next steps

Items 1 to 5 of the original plan are done in code (the stack has not run on a real VM yet). The current list:

1. Get the aiida-mlip 0.6 and aiida-feff 0.1.0a2 releases out.
2. First real runs on the VM: a finished MD, EXAFS and `dft.scf.v1` chain, with `doctor` clean on every target.
3. Adapt goldilocks to the contract changes listed in "Refactor outcome" below.
4. Decide the read-only config mount for the service (see "Refactor outcome", open items).
5. Build the tool-surface eval.
6. Make the goldilocks doc edits in section 17 and file the upstream issues in section 16.

## Refactor outcome

The refactor moved the design of sections 3 to 9 into code. This section is the current contract. It names what changed, what the third task (`dft.scf.v1`) forced, and what is still open.

### Contract as built

- **Operations** (`ops.py`). Agent: `search_tasks`, `propose_run`, `get_proposal`, `check`, `advance`, `plan_events`, `events`, `list_chains`, `get_result`, `get_view`. Approver: `approve`, `continue`, `stop`. MCP exposes the agent operations that name an MCP tool (`advance` is HTTP and CLI only), and never an approver one. A parity test checks this against `ops.py`. Routes: `POST /plans/{id}/advance`, `GET /plans/{id}/events`, `GET /events`.
- **Plan.** `PlanSpec{steps, correlation_id, supersedes}`. Each `StepSpec{task_id, version, inputs, target}` requires `version`, and `target` defaults to the policy's `default_target`.
- **Structure input.** `{mp_id}`, `{cif}`, `{uuid}`, or `{step, output}` (`StepRef`), a reference to an earlier step's `StructureData` port.
- **Propose.** `ProposeResponse{plan_id, approve_url, state, steps: ResolvedStep[], structure, policy, taskset_hash, correlation_id}`. Each `ResolvedStep` carries its `fingerprint` and `predicted` (`quantities`, `shapes`, `structure`). `structure` at the top level is the summary of the first resolved structure, with the `step` that resolved it.
- **Check.** `CheckResponse{plan_id, state, steps: StepStatus[], delayed, pause_reason, pause_code, queued, queued_reason, next_actions, taskset_hash, correlation_id}`. Check is read-only: it never submits, records a process, or writes the plan store. A step that finished shows as `finished` at once, but the next step is only submitted by `advance`. `queued` and `delayed` are computed live, so they need no advance.
- **Who moves a plan.** Only four things submit or pause: `approve` (which advances), `continue`, `advance`, and the reconciler's pass every 30 s. Each of them ends by observing the plan (see Events).
- **Events.** `PlanEvent{seq, plan_id, kind, at, detail}` and `EventsResponse{events, next_after}`. `seq` is one increasing integer across all plans, and `kind` is one of `EVENT_KINDS` in `models.py`: `proposed`, `approved`, `superseded`, `submitted`, `recovered`, `queued`, `paused`, `continued`, `step_failed`, `stop_requested`, `kill_failed` and `state_changed`. A client keeps the last `next_after` and passes it as `after`; `limit` is 1 to 500, default 100. `GET /events` covers every plan, `GET /plans/{id}/events` one plan, and both use the same cursor.
- **`state_changed`.** Plan and step states are derived from AiiDA, so their transitions are not written by the kernel as they happen. Each plan keeps its last observed derived snapshot (`PlanRecord.observed`: state, step states, `delayed`, `pause_code`). `Execution.observe` compares the live snapshot with it and, when it differs, writes one `state_changed` event with `detail {from, to, steps: [{index, from, to}], delayed, pause_code, next_actions}` and stores the new snapshot. `next_actions` is the same list `check` reports for the new state (see Guidance below). `advance` observes at its end, so `approve`, `continue`, `stop`, `advance` and every reconcile pass record a transition at once. A plan stops being observed when it reaches a terminal state, after that transition is recorded. A stopped plan's steps are reported as they were at the stop; the kill is seen only by a step query, not as an event.
- **Results.** `Envelope` (task id and `task_version`, status, exit, headline, flags, outputs, warnings, extra, `views`). A node that no task produced gets a `NodeDescriptor` (uuid, pk, type, label, producer, summary, views). A view is listed as `ViewRef{name, description, url, params_schema}`.
- **Search.** `TaskInfo{id, version, description, usage, examples, fingerprint, targets, unavailable: {target: reason}, input_schema, outputs}`. `usage` and `examples` are the task's own documentation (see Task contract). They are not in the fingerprint.
- **Pause codes** (`check`): `flags`, `needs_attention`, `fingerprint_changed`, `step_blocked`, `submit_failed`.
- **Next actions.** `CheckResponse.next_actions` is a list of `NextAction{action, description}`, computed in `guidance.py` from the plan state, `pause_code`, `delayed` and `queued`. `action` is an operation name (`check`, `propose_run`, `continue_`, `stop`, `get_result`) or one of two that are not operations: `wait` (the service moves the plan on by itself, or a daemon or slot is awaited) and `share_approve_url` (a person opens the link). The description says who may act. The text is engine-neutral and is the only copy of the pause-code and lifecycle guidance.
- **Guidance and the MCP prompt.** The MCP server registers the `aiida_tasks_guide` prompt. It is `guidance.render_guide` over `search_tasks`: the lifecycle, the next actions for each state and pause code, and the task catalogue with each task's usage and examples. A client that builds its system prompt from it no longer needs a copy of the catalogue or the pause advice.
- **Enums.** Plan and step states, pause codes, event kinds, step outcomes, issue severity and next-action names are `Literal` types in `models.py`. The tuples are derived with `get_args`. `docs/openapi.json` lists them as enums.
- **OpenAPI snapshot.** `aiida-tasks openapi --output docs/openapi.json` (`make openapi`) writes the HTTP API's schema with sorted keys, indent 2, and needs no profile or config. `tests/test_openapi.py` fails when the committed file has drifted, and says how to regenerate it.
- **Task contract** (`task.py`). Declarations: `id`, `version`, `description`, `input_model`, `targets`, `code_roles`, `optional_code_roles`, `structure_field`, `supercell_field`, `ref_fields`, `allowlisted_fields`, `output_types`, `quantities`, `units`, `pins`. Documentation, read by clients and not fingerprinted: `usage` (what the task computes, key inputs and values, typical chaining) and `examples` (StepSpec-shaped dicts, which may hold StepRefs). Behaviour: `process_class()`, `preflight(target)`, `derive_structure(atoms, inputs)`, `derive_prediction(predicted, inputs)`, `validate_inputs(inputs, StepContext)`, `predict(inputs, StepContext) -> Prediction`, `build_inputs(inputs, BuildContext)`, `classify(node) -> finished | partial | failed`, `summarise(node)`, `flags(node)`. Only `execution.py` submits.
- **View contract.** `name`, `description`, `params_model`, `applies(node)`, `describe(node)` (extra facts for a `NodeDescriptor`), `render(node, params)`. A view is read-only.
- **Registry.** Tasks by `(id, version)` in `aiida_tasks.tasks`, views by name in `aiida_tasks.views`. A version is never resolved to "latest". Duplicate keys delist every claimant. The fingerprint is a sha256 over the declarations and the plugin distribution's name and version (`fingerprint` in `registry.py`). `taskset_hash` is built from the fingerprints.
- **Config.** `targets` (computer, codes by role, flat scheduler resources with a per-role entry, `max_concurrent`). `policy` keyed `task_id@version` with `targets`, `default_target`, `limits` and `allow`. See `deploy/README.md`.
- **Process extras** written at submit: `plan_id`, `step`, `correlation_id`, `task_id` and `task_version`. The version was added so that results can resolve the task version of a process.
- **Approval** is refused when any step's fingerprint changed since proposal. `advance` pauses with `fingerprint_changed` in the same case.
- **Plan database.** The plan store gained the `observed` column and renamed the event time column to `at`. There is no migration (the database is a prototype): a plan database made before this change must be removed or recreated. The derivation change (see "Derived structures" below) also changed the `structures` entries: they no longer carry `supercell`, and their `summary` names the `derivation`.

### What the third task forced, and how each was resolved

`dft.scf.v1` (Quantum ESPRESSO SCF) was the stage E test. Six things in the kernel had to change. Each change is in the contract, not a special case for one task.

1. **Scheduler options were mixed with resources.** A flat target entry holds `num_machines` and `queue_name` side by side, and AiiDA wants them under different keys. Resolution: `targets.metadata_options(target, role, omp_threads=..., **overrides)` splits the entry into `resources` (`RESOURCE_KEYS`) and top-level options. Task overrides are whitelisted to `OVERRIDABLE` (`max_wallclock_seconds`, `num_machines`, `num_mpiprocs_per_machine`). Anything else is a `ValueError`.
2. **A per-job thread count.** A QE run needs `OMP_NUM_THREADS` per job, but `prepend_text` is operator-owned. Resolution: `omp_threads` (a positive int) is the only per-job input that reaches `prepend_text`. It is appended as an `export OMP_NUM_THREADS=n` line after the operator's text, so the operator's text stays operator-owned.
3. **A chained structure needs species.** A later step's pseudopotential check needs the chemical symbols of an output that has not run yet. Resolution: `PredictedStructure.symbols` (optional). When they are known, `validate_inputs` checks them at propose time. When they are not, the check waits for advance.
4. **Some code roles are optional.** The old kernel hard-coded `python` as the one optional role, which made the kernel name a role. A role is now optional by declaration, so any task can mark one. `dft.scf.v1` declares none. Resolution: `Task.optional_code_roles`. `role_issues` skips them, and `load_codes` leaves them out of `BuildContext.codes`.
5. **Preflight needs the profile.** The SSSP family check reads the database, and the janus check runs a container. Both run on the worker thread, with the profile loaded. Resolution: `Task.preflight(target)` is called by the planner, cached for 60 s, and shown in `search_tasks` as `unavailable`. `doctor` runs it too. It replaces the janus gate in `service.py`, and a failing preflight never delists a task.
6. **Units come from the declaration.** The QE energies are in eV, and AiiDA floats carry no units. Resolution: `Task.units` is authoritative. Each task's `summarise` takes every headline unit from it, and the kernel does not check units against the node.

Two more kernel changes came from the same stage and are part of the contract:

- **Derived structures belong to the kernel** (decision D1, generalised). A task's `derive_structure(atoms, inputs)` is a pure function returning a `Derivation` (atoms, `label`, JSON `parameters`) or None. The default is the supercell named by `supercell_field`. The kernel applies it at propose and at advance, and `materialise_structure` / `derived_node` store the result with a hand-built `CalcFunctionNode` (process label = `label`, parameters as an input Dict), because a calcfunction cannot run off the main thread. `derive_prediction(predicted, inputs)` predicts a chained derivation's natoms, cell and symbols before its parent runs; when a task does not override it, the prediction is unknown until advance. Tasks see the stored structure in `BuildContext.structure`.
- **Fingerprints cover the declarations and `pins`.** `dft.scf.v1`'s pseudo family and protocol are pins, so a change to them invalidates existing approvals without a version bump.

### Workchain tasks: `WorkChainTask` and `qe_common`

`tasks/workchain.py` is the shared base for tasks over an AiiDA WorkChain, and `tasks/qe_common.py` holds the Quantum ESPRESSO pieces (pseudo family, cutoffs, symbol and structure checks, preflight). `dft.scf.v1` is ported onto them with no version bump. Its input model, envelope output and pinned keys are unchanged. Its fingerprint changed, because `pins["pinned_inputs"]` is now keyed by builder path (`{"pw.parameters": ["CONTROL.etot_conv_thr", ...]}`) instead of by namelist, so earlier approvals are refused.

The base was written for the plugins that will follow (aiida-hubbard, aiida-muon, common-workflows, `PwRelax`), which share codes by role, scheduler options at one or more builder paths, a protocol, a structure, overrides and headline outputs. Their known pitfalls are guarded centrally: scheduler options go to every path in `options_paths` and a path the builder lacks is an `options_path_missing` error (aiida-muon silently ignores its `options=` argument); an unknown override key, which plugins only warn about, is an `unknown_override` error; mutable defaults and passed containers are copied before the plugin sees them. See "Adding a workchain task" in `AGENTS.md`. The base is proven against a fake two-code workchain with nested namespaces (`tests/test_workchain_task.py`).

### QE on the local target: MPI and the image

The first real `dft.scf.v1` runs on the VM failed with exit 305, then 402 on the workchain. Two things were wrong, and neither is visible to the unit tests, which never start a container.

1. **MPI at the wrong layer.** `PwCalculation` runs with MPI, so AiiDA wraps the engine command as `mpirun -np N ...`. The daemon image has no MPI, and a host-side launcher would start N separate containers. Resolution: the daemon and service images install `deploy/mpirun-docker.sh` as `/usr/local/bin/mpirun`. It takes `-np N`, passes N to `deploy/qe-docker.sh` as `QE_MPI_PROCS`, and runs the command once. `qe-docker.sh` starts the ranks with the container's own `mpirun -np $QE_MPI_PROCS`. The task, the kernel and the SCARF target are unchanged (a real cluster `mpirun` still works there).
2. **A GPU image.** The NVIDIA NGC `quantum_espresso:qe-7.3.1` that `pw@localhost` used is a GPU build (NVHPC, cuFFT). Its entrypoint refuses to start without a GPU, and `pw.x` aborts without one (`mp` module, error 9035). Resolution: `deploy/qe/Dockerfile` builds a CPU image (QE 7.4.1, MPICH, OpenMP, ScaLAPACK, ELPA, GIPAW), tagged `aiida-tasks-qe:7.4.1` by the build-only compose service `qe-image`. The preset points `pw@localhost` at it. `compute apply` supersedes the stored code when the image changes.

Checked on the VM by running the failed calculation's own input through the daemon (shim, `qe-docker`, container `mpirun`): 1 and 2 ranks both converge in 9 iterations to the same energy (-128.63263895 Ry for the 2-atom NaCl cell). A full `dft.scf.v1` plan through the service is still to be run by a person (approval).

### Conformance suite and custom scripts

`tests/test_conformance.py` runs against every task the registry loads from the entry points: declarations (every `output_types` port exists on the process or the process has dynamic outputs, and its type fits the port's `valid_type`; roles, fields, units, a stable JSON fingerprint), `predict` and `build_inputs` on each of the task's `examples` with stub codes, `preflight`, and the packaged example config and policy. A new task is covered by its entry point. It needs a `CASES` entry only when its examples need a structure, upstream shapes or stored nodes.

`script.shell.v1` (`tasks/script_shell.py`) is the custom-scripts route, with no backend abstraction: a `WorkChainTask` over aiida-shell's `ShellJob` (a CalcJob, so `options_paths = {"script": ("",)}`). The executable is the code the operator maps to the `script` role on a target, so the agent never names a program, and the registered code is the trust boundary. The task bounds the shape of its inputs: at most 32 arguments, each at most 512 printable characters, with `{structure}` the only brace expression (it becomes the structure file name), no `<` or `>`, at most 16 plain output file names, and a wall-clock override capped at 24 h. The structure is written to `structure.xyz` as an unstored `SinglefileData`, since `ShellJob` does not take a `StructureData`. Outputs are `stdout`, `stderr` and one `SinglefileData` per requested file. The headline is `exit_status` only. The packaged preset registers `/bin/echo` as `script@localhost`; replace it with a vetted wrapper to run a real script.

### Views and the EXAFS series

The `series` view (`tasks/exafs_series.py`, `SeriesParams`) replaces `GET /results/{uuid}/series`, the `NodeDescriptor.series_url` field, `Envelope.extra["series_url"]` and the EXAFS code in `core.py`. It is served at `GET /results/{uuid}/views/series`, with the parameters as its query string:

- `format`: `series` (default, plot-ready data) or `vega-lite`.
- `view` (for `vega-lite`): `chi_k` (default), `chi_r`, `sites` or `frames`.
- `max_frames` (1 to 50) and `max_sites` (1 to 100). A response over 8 MiB is 413 `series_too_large`.
- `kmin`, `kmax`, `dk`, `rmax`, `window`, `kweight`: Fourier-transform parameters. Omitted, the archive's stored values apply.
- Errors are structured: 422 for bad parameters (`invalid_ft_params`, `invalid_view`, `invalid_max_frames`, ...), 409 when the view does not apply or the archive cannot be plotted, and 404 for an unknown UUID.

md-exafs owns the rendering (`archive_series`, and the Vega-Lite builders). aiida-tasks only calls it. The design in the earlier `docs/results-series-handoff.md` is folded into this section, and that file is deleted: the plot-ready data is the contract, the Vega-Lite spec is a view of it, and no convergence statistic is derived.

### Open items

1. **Config mount.** The service mounts `aiida_config` read-write, which contradicts the first security rule in section 9 (the service container mounts config read-only). The reason: `init-config` writes `plan_db` as `plans.sqlite` under the config directory, and the service writes that file. Moving it needs a decision, because the VM's existing plan database lives in that volume. Options: a separate state volume with a copy of the existing database, or keeping the database in the config volume and accepting the read-write mount. The daemon also keeps read-write access, to write its heartbeat file.
2. **Results and the version extra.** `results.py` still reads the `version` extra, and processes now write `task_version`. Until it is changed, results of processes fall back to the single loaded version of the task.
3. **SCARF target.** The example config maps only `pw` on `scarf`. `md.mlip.v1` and `exafs.ensemble.v1` list `scarf` in the example policy, but they need `janus`, `feff` and `python` there too, or proposals on `scarf` fail with `missing_role_code`.

### Changes for goldilocks

These follow from the contract. Goldilocks adapts later (refactor stage G).

- The series route is gone. Ask `GET /results/{uuid}` for `views`, then call `GET /results/{uuid}/views/{name}`. Do not assume a URL. The EXAFS series view is named `series`.
- Structure inputs for a later step use `{"step": n, "output": "structure"}`. The old `from_step` key is gone.
- Every step needs `version`.
- The approval card shows the target and the structure size from the `ResolvedStep.predicted` of each step and from the top-level `structure`.
- The poller surfaces `pause_code: fingerprint_changed` and tells the user to propose again. It also shows `step_blocked` pauses.
- Poll `GET /events` (or the `events` tool) with the last `next_after` instead of diffing `check` every 15 s. A `state_changed` event carries the transition. `check` no longer moves a plan, so a poller that only calls `check` sees the reconciler's progress (up to 30 s late), not the submission.
- `search_tasks` returns `unavailable` per target. Show it. There is no `preflight_failed` event: a task that becomes unavailable is visible only in `search_tasks`.
- The `propose_run` tool description and the system prompt should describe `{step, output}` for structures, and the `dft.scf.v1` input (`structure`, `mpi_procs`, `omp_threads`).
- Build the system prompt and the tool descriptions from the service, not from copies in goldilocks. Either fetch the `aiida_tasks_guide` MCP prompt, or take each task's `usage` and `examples` from `search_tasks` and the lifecycle text from the prompt. The task catalogue, chain recipes (for example "trajectory {step, output: traj_output}") and pause advice in `tool.py` and `SYSTEM_PROMPT` then go away.
- Use `next_actions` for the pause and status advice. Replace the `_GUIDANCE` table in `poller.py` and the pause text in the tool descriptions with the `next_actions` of `check` and of each `state_changed` event (`detail.next_actions`). Keep the confirmation cards, which are goldilocks's own.
- Generate the TypeScript types for the wire models from `docs/openapi.json` (the enums are there), and regenerate them when `make openapi` changes the file.
