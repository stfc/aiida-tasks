# aiida-tasks (prototype)

Plan, approve and run AiiDA task chains for LLM agents. Tasks so far: MACE single point, relaxation, MD and
phonons (`mlip.singlepoint.v1`, `mlip.relax.v1`, `mlip.md.v1`, `mlip.phonon.v1`), MD-EXAFS (`exafs.ensemble.v1`)
and Quantum ESPRESSO SCF, relax and band structure runs (`dft.scf.v1`, `dft.relax.v1`, `dft.bands.v1`), and operator-registered scripts
(`script.shell.v1`). Design and the current contract:
`docs/handoff.md`. Contributor rules: `AGENTS.md`.
VM bring-up, targets and policy: `deploy/README.md`.

## Commands

The `aiida-tasks` console script (`aiida_tasks.transports.cli:main`):

| Command | Who | What |
|---|---|---|
| `serve` | operator | HTTP API, approval page, `/mcp` and the reconciler (`--host`, `--port`, TLS flags). |
| `search [QUERY]`, `propose FILE`, `check PLAN_ID`, `list [--active]`, `result UUID`, `view UUID NAME` | agent | Through the HTTP API with the agent token. |
| `approve PLAN_ID`, `continue PLAN_ID [--override FLAG]`, `stop PLAN_ID` | approver | Through the HTTP API. Prompt for the approver token and refuse to run without a terminal. |
| `mcp` | agent client | The agent tools over stdio, proxying to the HTTP API. |
| `token generate` | operator | Creates the agent token file (0600) if missing. |
| `approver-token [--config FILE]` | operator | Makes an approver token, prints it once with its `approver_token_sha256` line, and with `--config` writes the hash into that file. The server stores only the hash. |
| `init-config [--dir DIR]` | operator | Writes `config.yaml` and `policy.yaml` from the presets, creates a missing agent token. |
| `compute apply`, `compute configure scarf` | operator | Applies the compute presets; sets up SSH access to SCARF. |
| `doctor` | operator | Checks config, tokens, tasks, policy, profile, daemon, broker, target codes and each task on each target. |

The config is read from `--config`, then `$AIIDA_TASKS_CONFIG`, then `~/.config/aiida-tasks/config.yaml`.
`src/aiida_tasks/presets/config.example.yaml` and `policy.example.yaml` show every key. In brief:

- `targets`: one entry per compute place, with its `computer`, a `codes` map from role name to AiiDA code
  label, flat scheduler `resources` (`default` or per role) and `max_concurrent`.
- `policy_path`: `tasks` keyed `task_id@version`, each with `targets`, `default_target`, `limits` on named
  quantities and `allow` lists for allowlisted fields. A task version with no entry cannot run.

## Status

Built and unit-tested (in containers, in-process SQLite AiiDA profile, stub and fake FEFF): kernel (task and
view registries, targets, policy, planning, lifecycle, execution, results, the API facade, reconciler), the three
tasks, the `series` view, HTTP with the approval page, MCP, CLI, compute presets and the compose stack.

**Not yet run anywhere:** the compose stack against a real RabbitMQ, Postgres and daemon; a real containerised
janus/MACE run; a real FEFF run (the FEFF binary shipped with xraylarch is x86_64 only, so an amd64 VM is
needed); a Quantum ESPRESSO run through the service (`pw.x` has run by hand in the CPU image on the VM, with 1 and 2 MPI ranks, but no `dft.*` plan has finished yet, and `dft.relax.v1` and `dft.bands.v1` have only been built against the plugin's spec); real `kill_processes` and `revive_processes`.

## Dependencies

Released versions only, eventually. Until aiida-mlip 0.6 and aiida-feff 0.1.0a2 are released, the images are
built from local checkouts of aiida-mlip `main` and aiida-feff `agent-api` (`make build`, `deploy/README.md`).
Nothing is installed on the host; everything runs in containers.

## Tests

```bash
make build && make test
```
