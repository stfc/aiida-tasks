# aiida-tasks (prototype)

Plan, approve and run AiiDA task chains for LLM agents. Tasks so far: MACE single point, relaxation and MD
(`mlip.singlepoint.v1`, `mlip.relax.v1`, `mlip.md.v1`), MD-EXAFS (`exafs.ensemble.v1`, with `exafs.chir.v1` for a stored chi(R) at other Fourier parameters, and `exafs.compare.v1` to fit an ensemble archive to an experimental spectrum)
and Quantum ESPRESSO SCF, relax and band structure runs (`dft.scf.v1`, `dft.relax.v1`, `dft.bands.v1`), and operator-registered scripts
(`script.shell.v1`). Design and the current contract:
`docs/handoff.md`. What is recorded about a run: `docs/provenance.md`. Contributor rules: `AGENTS.md`.
Deployment, tokens, targets and policy: `deploy/README.md`.

## Quick start

To run it locally (Linux with Docker, or macOS with Podman), follow **`docs/quickstart.md`**: about 15 minutes
from checkout to a finished, archived MD → EXAFS run. In short:

```bash
cp deploy/.env.example deploy/.env      # passwords, work folder
. deploy/quickstart.env.sh              # defines dc (Docker or Podman); re-source after building
dc build && dc --profile build build janus-image   # Podman: make runtime-image janus-image
dc up -d
dc run --rm -it service aiida-tasks approver-token --config /config/config.yaml && dc restart service
dc exec service aiida-tasks create-investigation cu-demo
dc exec service aiida-tasks session-start cu-demo --harness manual
dc exec service aiida-tasks propose /tmp/plan.json --investigation cu-demo --session <id>   # examples/cu-md-exafs.json
dc exec service aiida-tasks approve <plan_id>      # you, the human, with the approver token
dc exec service aiida-tasks check <plan_id>
```

## Commands

The `aiida-tasks` console script (`aiida_tasks.transports.cli:main`):

| Command | Who | What |
|---|---|---|
| `serve` | operator | HTTP API, approval page, `/mcp` and the reconciler (`--host`, `--port`, TLS flags). |
| `capabilities` | agent | Workspace, policy mode, allowed actions, approval rule per transport type, limits. |
| `create-investigation SLUG [--goal]`, `list-investigations`, `get-investigation SLUG`, `update-investigation SLUG [--goal] [--status]` | agent | Investigations: the named record that groups sessions, plans and results. |
| `session-start INVESTIGATION --harness H [--model] [--skill NAME=VERSION] [--mcp NAME=VERSION]`, `session-end SESSION_ID [--transcript FILE]` | agent | Start a session (prints its `session_id`) and end it, storing a redacted transcript. |
| `search [QUERY]`, `propose FILE [--investigation] [--session]`, `check PLAN_ID`, `list [--active]`, `result UUID`, `view UUID NAME` | agent | Through the HTTP API with the agent token. |
| `events [--plan ID] [--after SEQ]`, `what-changed INVESTIGATION [--after SEQ]` | agent | The event log from a cursor: everything, one plan, or one investigation. |
| `approve PLAN_ID`, `continue PLAN_ID [--override FLAG]`, `stop PLAN_ID` | approver | Through the HTTP API. Prompt for the approver token with `getpass` and refuse to run without a terminal. `approve` and `continue` also ask for the approver's name. |
| `skill [--install DIR]` | agent client | Prints the runtime skill for agents (`src/aiida_tasks/skills/aiida-tasks/SKILL.md`), or writes `DIR/aiida-tasks/SKILL.md`. |
| `mcp` | agent client | The agent tools over stdio, proxying to the HTTP API. |
| `token generate` | operator | Creates the agent token file (0600) if missing. |
| `approver-token [--config FILE]` | operator | Makes an approver token, prints it once with its `approver_token_sha256` line, and with `--config` writes the hash into that file. The server stores only the hash. Refuses unless stdout is a terminal. A hash set by hand must be of a high-entropy token. |
| `init-config [--dir DIR]` | operator | Writes `config.yaml` and `policy.yaml` from the presets, creates a missing agent token. |
| `compute apply`, `compute configure scarf` | operator | Applies the compute presets; sets up SSH access to SCARF. |
| `doctor` | operator | Checks config, tokens, tasks, policy, profile, daemon, broker, target codes and each task on each target. |

The config is read from `--config`, then `$AIIDA_TASKS_CONFIG`, then `~/.config/aiida-tasks/config.yaml`.
`src/aiida_tasks/presets/config.example.yaml` and `policy.example.yaml` show every key. In brief:

- `workspace` (required) names the deployment in provenance stamps. `policy_mode` is `locked`, the only
  mode built (`open` is rejected at load); every plan is approved. `approver_token_sha256` (required) is the SHA-256
  of the approver token; the placeholder of all zeros matches nothing, and a hash set by hand must be of a
  high-entropy token. `session_idle_timeout` (seconds, default 86400) ends idle agent sessions, `transcript_max_tool_output`
  (bytes, default 4096) cuts long tool output in stored transcripts, and `environment_packages` adds
  distributions to the environment record.
- `targets`: one entry per compute place, with its `computer`, a `codes` map from role name to AiiDA code
  label, flat scheduler `resources` (`default` or per role), `max_concurrent` and `clean_workdir` (default
  true: remove the remote work directory after a step).
- `policy_path`: `tasks` keyed `task_id@version`, each with `targets`, `default_target`, `limits` on named
  quantities and `allow` lists for allowlisted fields. A task version with no entry cannot run.

## Provenance

Work is organised as workspace (the AiiDA profile) > investigation (a Group `investigation/<slug>`) > session
(a stored record of one agent run) > plan > processes. Every process carries the stamps `workspace`,
`investigation`, `session`, `plan_id`, `step`, `correlation_id`, `task_id`, `task_version`, `fingerprint`,
`approval`, `policy_mode`, `trust`, `note`, `protocol`, `overrides`, `clean_workdir`, `pins` and `environment`.
An approval stores an immutable node (spec, resolved steps with computer and code identity, policy, approver
name and route). A step that would run differently from what was approved (another transport, computer, code or
scheduler options, a larger predicted size, a limit now exceeded) pauses with `differs` until the person
continues, which stores a new approval for that step only: later steps keep their approved values and pause in
turn if they differ, and a `continue` whose differences changed since they were shown is refused.
The environment record (installed versions, lock hash, image digest, task set) is stored once per distinct
environment. `verdi archive create <file>.aiida --groups investigation/<slug>` exports the whole record, once the processes have
finished (it needs sealed processes). Results are cited
as `[[aiida:<uuid>]]`; views are for display and not citable. See `docs/provenance.md`.

Agents get the workflow from the runtime skill: `aiida-tasks skill --install ~/.agents/skills`.

## Status

Built and unit-tested (in containers, in-process SQLite AiiDA profile, stub and fake FEFF): kernel (task and
view registries, targets, policy, planning, lifecycle, execution, results, the API facade, reconciler), the tasks,
the `series` view, investigations, sessions, approval nodes, stamps and the environment record, HTTP with the
approval page, MCP, CLI, compute presets and the compose stack.

**Run end to end locally:** the compose stack (real PostgreSQL, RabbitMQ and daemon) on Podman/arm64, with a
containerised janus/MACE MD step and a real FEFF EXAFS step (under qemu emulation), approval, stamps, a redacted
transcript and an archive imported into a fresh profile (the `docs/quickstart.md` demo).

**Not yet run:** a Quantum ESPRESSO run through the service (`pw.x` has run by hand in the CPU image on the VM, with 1 and 2 MPI ranks, but no `dft.*` plan has finished yet, and `dft.relax.v1` and `dft.bands.v1` have only been built against the plugin's spec); real `kill_processes` and `revive_processes`.

## Dependencies

Released versions only. `uv.lock` is the single source of installed versions, and both images install from it,
with every plugin from PyPI. Nothing is installed on the host; everything runs in containers.

## Tests

```bash
make viewers && make build && make test
```

The single-file plot and structure viewer bundles (`src/aiida_tasks/transports/{plot_viewer,structure_viewer}.html`) are built from `viewers/` and gitignored: Docker image builds (`deploy/Dockerfile`, `deploy/Dockerfile.service`) compile them automatically in a Node build stage, and `make viewers` (or `make test` on a fresh checkout) builds them locally via a throwaway Node container for bind-mounted dev runs.
