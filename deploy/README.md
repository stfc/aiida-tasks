# Deploying the aiida-tasks prototype on one VM

Everything runs in containers: PostgreSQL, RabbitMQ, the AiiDA daemon, the aiida-tasks service and
(for the MD task) a janus/MACE image started by the daemon. The only host requirement is Docker.

## Prerequisites

- Ubuntu 22.04 or 24.04, **amd64** (x86_64). The FEFF binary from xraylarch is x86_64-only, so an arm64 VM
  cannot run the EXAFS task.
- Docker Engine with the compose plugin, v2.17 or newer (`docker compose version`). Podman with podman-compose
  should parse the same file, but it is not the tested path.
- At least 8 GB RAM and 20 GB free disk. The AiiDA daemon needs about 4 GB during an ensemble run. Below
  that the kernel kills it, and the only symptom is exit 137.
- Checkouts next to this repo (paths are set in `deploy/.env`):
  - `aiida-feff` with the `agent-api` modules (`FEFF_SRC`, default `../../stfc_aiida-feff`);
  - `aiida-mlip` main, 0.6 once released (`MLIP_SRC`, default `../../aiida-mlip`);
  - `md-exafs` 0.3.1 or later, which provides `archive_series` for the `exafs-series` view. It is installed after
    aiida-feff so it replaces the released md-exafs. `MDEXAFS_SRC` is a local checkout path, or a git URL pinned to
    a commit (`https://github.com/stfc/alc-dls-exafs.git#<sha>`). The VM setup uses the pinned GitHub commit, so
    md-exafs is not synced there.

  All are copied into the runtime image. Nothing is installed on the host.

## One-time host setup

```bash
cp deploy/.env.example deploy/.env          # then edit it, see below
getent group docker | cut -d: -f3           # prints the docker group ID, to put in DOCKER_GID

sudo install -d -o 1000 -g 1000 /var/lib/aiida-tasks/work   # the work folder, same path inside and outside
```

In `deploy/.env`, set `POSTGRES_PASSWORD`, `RABBITMQ_PASSWORD` and `DOCKER_GID` (the number printed above).
`DOCKER_GID` defaults to 999, which is only right by chance. If it is wrong, the daemon cannot use the Docker socket.

## Run

```bash
docker compose -f deploy/docker-compose.yml up -d
```

This builds the runtime image (several minutes the first time), starts PostgreSQL and RabbitMQ, then runs
the one-shot `init` job. `init` creates the AiiDA profile, the aiida-tasks config and tokens, and the compute
presets. Then it starts the daemon and the service. Re-running `up -d` is safe.

Check the state:

```bash
docker compose -f deploy/docker-compose.yml ps
docker compose -f deploy/docker-compose.yml logs init
curl -fsS http://127.0.0.1:8765/health
```

The MD task also needs the janus image. Build it once (it is not started by `up`):

```bash
docker compose -f deploy/docker-compose.yml --profile build build janus-image
```

The DFT task (`dft.scf.v1`) needs the QE image, built from `deploy/qe/Dockerfile` (QE 7.4.1, MPICH, OpenMP,
ScaLAPACK, ELPA, GIPAW; CPU only). It is also built on demand and not started by `up`. The first build compiles
QE and takes a while:

```bash
docker compose -f deploy/docker-compose.yml --profile build build qe-image
```

The daemon starts it through `deploy/qe-docker.sh`, and the MPI ranks run inside it (see `deploy/mpirun-docker.sh`).
The NVIDIA NGC QE image is a GPU build and does not run on a CPU host. The EXAFS task needs neither image.

## Tokens

Two bearer tokens live in the `aiida_config` volume, mode 0600:

| File | Who holds it | Covers |
|---|---|---|
| `/config/agent.token` | the agent or MCP client | search, propose, check, list, results, views |
| `/config/approver.token` | the person at the VM only | approve, continue, stop |

Read them only when you need them:

```bash
docker compose -f deploy/docker-compose.yml exec service cat /config/agent.token
docker compose -f deploy/docker-compose.yml exec service cat /config/approver.token
```

Never put the approver token in an agent's config, a chat, or a tool argument.

## Targets and policy

The operator owns two files in the `aiida_config` volume: `config.yaml` (targets, paths, token files) and
`policy.yaml` (what each task version may do). `entrypoint-init.sh` writes them from the presets in
`src/aiida_tasks/presets/` the first time, and never overwrites them. Edit them in the volume, then restart
`service` and `daemon`. `doctor` checks both against the loaded tasks.

A target is a compute place. Each entry names its computer, its code for every role a task declares, and its
scheduler options. A role entry replaces `default` for that role:

```yaml
targets:
  scarf:
    computer: scarf
    codes: {pw: pw@scarf}
    resources:
      default: {num_machines: 1, num_mpiprocs_per_machine: 32, queue_name: short}
      pw: {num_machines: 2, num_mpiprocs_per_machine: 32}
    max_concurrent: 4        # active steps on this target across all plans; null for no limit
```

Resource keys are flat, and the service splits them into AiiDA's shape. Only the operator sets queues, partitions,
`prepend_text` and environment. A task can override `max_wallclock_seconds` and the machine and MPI counts only.

Policy is keyed `task_id@version`. A task version with no entry cannot be proposed, and a new version inherits
nothing:

```yaml
tasks:
  md.mlip.v1@1:
    targets: [local]
    default_target: local
    limits: {natoms: 200, steps: 100000}
    allow: {model: [mace-mp-0-medium]}
```

`limits` name quantities that the task reports, and `allow` lists values for the task's allowlisted fields. An
allowlist missing from the entry fails closed.

## Connect a client

**HTTP** (goldilocks in local mode, scripts): base URL `http://127.0.0.1:8765`, header
`Authorization: Bearer <agent token>`. The OpenAPI schema is at `/openapi.json`.

**MCP over HTTP**: `http://127.0.0.1:8765/mcp` (streamable HTTP), agent token.

**MCP over stdio** (for an MCP client on the VM that cannot reach the port):

```json
{
  "mcpServers": {
    "aiida-tasks": {
      "command": "docker",
      "args": ["compose", "-f", "/abs/path/aiida-tasks/deploy/docker-compose.yml",
               "exec", "-T", "service", "aiida-tasks", "mcp"]
    }
  }
}
```

`-T` is required: stdio cannot run with a TTY.

## Approve a plan

`propose_run` returns an `approve_url`. The approver opens it in a browser and pastes the approver token.
If the browser is on another machine, tunnel the port first:

```bash
ssh -L 8765:127.0.0.1:8765 user@vm            # then open http://127.0.0.1:8765/approve/<plan_id>
```

Or approve in a shell on the VM:

```bash
docker compose -f deploy/docker-compose.yml exec service aiida-tasks approve <plan_id>
```

Continue a paused plan or stop one the same way (`continue`, `stop`).

## Compute slots and the MD core budget

- `targets.<name>.max_concurrent` in `config.yaml` caps the active steps on that target across all plans (2 for
  `local` in the example). A step over the cap waits as `queued` (`check` returns `queued: true` and
  `queued_reason`); the plan stays `running`. `stop` works while queued.
- `JANUS_CPUS` in `deploy/.env` (default 8) caps the cores of each MD job (`--cpus`, and `OMP_NUM_THREADS` and
  `MKL_NUM_THREADS`, unless `JANUS_THREADS` is set). It is read when the daemon starts, so after changing it,
  recreate the daemon once no MD job is running: `docker compose $P up -d --no-deps daemon`.

## Smoke test

1. `curl -fsS http://127.0.0.1:8765/health` returns OK.
2. `docker compose -f deploy/docker-compose.yml exec service aiida-tasks doctor --pretty` reports the config, tokens,
   tasks, policy, profile, daemon, broker, every target code, and each task on each target it may run on. Exit 1
   when any check fails.
3. `docker compose -f deploy/docker-compose.yml exec service verdi status` shows PostgreSQL and RabbitMQ.
4. Search for tasks with the agent token:
   `curl -fsS -H "Authorization: Bearer $AGENT" -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8765/search_tasks`
   (`AGENT=$(docker compose -f deploy/docker-compose.yml exec -T service cat /config/agent.token)`).
5. Propose a small EXAFS run, approve it, then `check` until it finishes. Use `/openapi.json` for the
   PlanSpec shape.

## Views (plots of results)

A finished `exafs.ensemble.v1` step lists its views in `views` of `GET /results/{uuid}` (agent or approver
token). The `series` view is the one served now:

```bash
curl -fsS -H "Authorization: Bearer $AGENT" \
  "http://127.0.0.1:8765/results/<uuid>/views/series?format=vega-lite&view=chi_k"
```

- The uuid can be the workchain's or its `archive` output's. `format=series` (default) returns the plot-ready
  data; `format=vega-lite` with `view=chi_k|chi_r|sites|frames` returns one Vega-Lite spec (chi_k by default).
- `max_frames` (1 to 50) and `max_sites` (1 to 100) cap the per-frame and per-site spectra. A response over 8 MiB
  is 413 `series_too_large`; request a smaller breakdown.
- Fourier-transform parameters: `kmin`, `kmax`, `dk`, `rmax`, `window` and `kweight`. Supply any subset; omit them
  to use the archive's stored values.
- Bad parameters are 422 with one issue per field (`invalid_ft_params`, `invalid_view`, `invalid_max_frames`, ...).
  A view that does not apply to the node is 409.
- `aiida-tasks view <uuid> series --param view=chi_k` does the same from the CLI.

## Operations

- Logs: `docker compose -f deploy/docker-compose.yml logs -f daemon service`.
- Stop, keep data: `docker compose -f deploy/docker-compose.yml down`.
- Wipe everything, including the profile and data: `docker compose -f deploy/docker-compose.yml down -v`
  (and delete the work folder if you want a clean start).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `POSTGRES_PASSWORD must be set` | `deploy/.env` is missing or incomplete. |
| Build fails with "build context ... not found" | `FEFF_SRC`, `MLIP_SRC` or `MDEXAFS_SRC` in `deploy/.env` does not point at a checkout or a reachable git URL. |
| `init` exits non-zero | `docker compose ... logs init`. |
| `permission denied ... docker.sock` in the daemon or service | Set `DOCKER_GID` to the host's docker group (`getent group docker`), then `up -d` again. |
| Daemon exits with code 137 | Out of memory. Check `free -h` and `docker stats`; the host needs at least 8 GB free. Restart policy brings it back. |
| `md.mlip.v1` is `unavailable` in `search_tasks` with a janus message | The janus image is not built (`--profile build build janus-image`), or its janus-core is outside aiida-mlip's range. `doctor` shows the same reason. |
| A `dft.scf.v1` step fails at once with exit 305 (402 on the workchain) and `mpirun: command not found` in the calculation's `_scheduler-stderr.txt` | The daemon image has no MPI. It installs `deploy/mpirun-docker.sh` as `/usr/local/bin/mpirun`, which hands the rank count to `qe-docker`, and the ranks start inside the QE container. An image built before that change lacks it: rebuild (`docker compose $P build`) and `up -d`. Read it with `docker compose $P exec service verdi -p aiida-tasks calcjob outputcat <pk> _scheduler-stderr.txt`. |
| A `dft.scf.v1` step fails with exit 305 and `Failed to verify GPU driver` (or `error in Message Passing (mp) module`, code 9035) | The code uses a GPU build of QE (the NVIDIA NGC image). Use the CPU image built from `deploy/qe/Dockerfile` (`aiida-tasks-qe:7.4.1`): build it (`--profile build build qe-image`), then re-run `init` so `compute apply` points `pw@localhost` at it (`docker compose $P up -d`). |
| `dft.scf.v1` is `unavailable` with `pseudo_family_missing` | The SSSP family is not in the profile (`init` could not download it, or the profile is older than this step): `docker compose $P exec service aiida-pseudo install sssp -v 1.3 -x PBEsol -p efficiency`, or `docker compose $P run --rm init`. `search_tasks` and `doctor` pick it up within a minute (preflight is cached for 60 s). |
| Propose fails with `missing_role_code` | The target has no code for a role the task needs. Add it under `targets.<name>.codes` in `config.yaml`, then `doctor`. |
| Approve refused, or `paused` with `fingerprint_changed` | A task's code or declarations changed (a service or plugin upgrade) after the proposal. Propose the plan again. |
| MD or EXAFS step cannot write its folder | The work folder is not writable by the aiida uid (`AIIDA_UID`:`AIIDA_GID`, default 1000:1000): `sudo chown -R $AIIDA_UID:$AIIDA_GID "$AIIDA_WORK_DIR"`, or set `AIIDA_UID`/`AIIDA_GID` to the owner and rebuild. |
| `goldilocks-init` says a token is missing | The aiida-tasks `init` did not finish: `docker compose $P logs init`. |
| `GOLDILOCKS_SRC ... must be set` | Add the goldilocks-agent checkout path to `deploy/.env`. |
| RabbitMQ "delivery acknowledgement timed out" | `consumer_timeout` not applied. Check that `deploy/rabbitmq.conf` is mounted and restart `rabbitmq`. |

## Full prototype on a shared VM (aiida-tasks + goldilocks UI)

For a VM that also runs unrelated containers. Everything is project-scoped (`-p goldilocks_aiida`): no
`container_name`, no `external` networks or volumes. Only two loopback ports are published: `8765` (API) and
`8080` (goldilocks UI). PostgreSQL and RabbitMQ publish nothing.

1. **Sync** from the laptop (copies four trees to `$SYNC_REMOTE_ROOT` on the VM, never touches
   anything else there, and never deletes the VM's `deploy/.env` or the work folder). The script has no
   personal defaults: set the variables first (`<vm>` is your ssh host alias for the VM):
   ```bash
   export SYNC_VM=<vm> SYNC_REMOTE_ROOT=/home/ubuntu/coding/goldilocks_aiida
   export AIIDA_FEFF_SRC=<path to aiida-feff> AIIDA_MLIP_SRC=<path to aiida-mlip> GOLDILOCKS_SRC=<path to goldilocks-agent>
   scripts/sync-to-vm.sh --dry-run   # first, to see the changes
   scripts/sync-to-vm.sh
   ```
2. **Env**, on the VM, once. Check the ids first (`id -u`, `id -g`, `getent group docker | cut -d: -f3`):
   ```bash
   cd /home/ubuntu/coding/goldilocks_aiida/aiida-tasks
   cp deploy/.env.vm.example deploy/.env      # set POSTGRES_PASSWORD and RABBITMQ_PASSWORD
   ```
   `GOLDILOCKS_SRC` is set there too. It must point at the goldilocks-agent checkout, which needs internet
   access at build time (it fetches the pinned goldilocks-core commit).
3. **Build** (from `aiida-tasks/`). `P` is the same project, files and env file for every command:
   ```bash
   P="-p goldilocks_aiida -f deploy/docker-compose.yml -f deploy/docker-compose.goldilocks.yml --env-file deploy/.env"
   docker compose $P build
   docker compose $P --profile build build janus-image   # MD task
   docker compose $P --profile build build qe-image      # DFT task (QE 7.4.1, CPU); slow the first time
   ```
   Before the first build, check that nothing else on the VM already uses the image tags
   `aiida-tasks-runtime`, `aiida-tasks-janus`, `aiida-tasks-qe` or `goldilocks-aiida-prototype`: `docker image ls | grep -E 'aiida|goldilocks'`.
   If `AIIDA_UID` or `AIIDA_GID` change, rebuild: they are build arguments.
4. **Up**:
   ```bash
   docker compose $P up -d
   docker compose $P ps
   curl -fsS http://127.0.0.1:8765/health
   ```
   `init` creates the profile and the tokens. `goldilocks-init` then copies the tokens into goldilocks' own
   volume (mode 0600, owned by the goldilocks user) and adds the `[aiida_tasks]` section to its `config.toml`.
   Re-running `up -d` is safe. `init` also installs the SSSP 1.3 PBEsol efficiency pseudopotential family that
   `dft.scf.v1` pins (`aiida-pseudo install sssp -v 1.3 -x PBEsol -p efficiency`, downloaded from the Materials
   Cloud Archive, so `init` needs internet). It skips the install when the family exists. A failed download is
   only a warning in the `init` log: the stack still starts and `dft.scf.v1` stays `unavailable` until you
   install the family by hand (see Troubleshooting). Check it with `docker compose $P exec service aiida-pseudo list`.
5. **Open the UI** from the laptop through an SSH tunnel, then browse to <http://127.0.0.1:8080>:
   ```bash
   ssh -L 8080:127.0.0.1:8080 <vm>
   ```
6. **LLM key**: in the goldilocks settings panel, enter the key for the provider you want (Anthropic, Google or
   OpenAI) and choose its model. The key is saved in `config.toml` in the `goldilocks_home` volume, mode 0600.
   It is never written to a file in the repo or to `.env`. Ollama is not part of this stack.

   **OpenAI-compatible endpoint (e.g. OpenCode Go)**: set these in `deploy/.env`, then `up -d` again
   (only `goldilocks` is recreated by this):
   ```bash
   GOLDILOCKS_AGENT_MODEL=hosted_vllm/glm-5.3
   VLLM_API_BASE=https://opencode.ai/zen/go/v1          # older docs; newer: https://opencode.ai/inference/go/openai/v1
   ```
   Then, in the UI settings, paste the endpoint key into the **OpenAI** field and press Save. The key goes through
   the UI only; `HOSTED_VLLM_API_KEY` stays unset, so the key is never written to `.env`.
   - The override wins over the model selector, so every chat goes to the endpoint whatever model is picked.
     Unset `GOLDILOCKS_AGENT_MODEL` and `VLLM_API_BASE` to go back to the UI's own choice.
   - The base URL is uncertain: OpenCode Go's docs have used two. Check which one answers with
     `curl -sS <VLLM_API_BASE>/models` (a 401 means the URL is right and the key is missing).
   - Tool-calling quality with these open models is unproven here. Check tool use before relying on it.
   - Privacy: prompts and any data in the chat, including dataset content, leave the VM for that provider's servers.
7. **Demo prompt** (suggested; this exact wording is not in the repo):
   > Which AiiDA tasks are available? Propose a small exafs.ensemble.v1 run on Cu (mp-30) with few steps, then
   > give me the approval link and wait for my go-ahead.

   The Cu input needs `MP_API_KEY` in `deploy/.env`. To approve, open `approve_url` through
   `ssh -L 8765:127.0.0.1:8765 <vm>` and paste the approver token, which is printed by
   `docker compose $P exec service cat /config/approver.token`. Approval is a person's decision, not the agent's.
8. **Tear down only this project**:
   ```bash
   docker compose $P down        # keeps the data volumes
   docker compose $P down -v     # also removes this project's volumes (profile, results, goldilocks data)
   ```
   Never `docker system prune` on this VM: it removes the other projects' containers, images and networks.

## Not included on purpose

- SCARF or any HPC computer configuration. Only localhost presets are applied; SCARF is set up per user with
  `aiida-tasks compute configure`.
- TLS. The service binds to 127.0.0.1 only. Put TLS termination (reverse proxy) in front before exposing it.
- A local LLM (Ollama). goldilocks is optional: it is added only by `deploy/docker-compose.goldilocks.yml`.
- Automatic janus image build on `up` (kept behind a profile so the common path stays fast).
- Backups, retention of AiiDA data, and any multi-tenant setup. One VM is one tenant.
- aiida-core 3.x and the ZeroMQ broker.
