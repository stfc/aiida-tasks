# Deploying the aiida-tasks prototype on one VM

Everything runs in containers: PostgreSQL, RabbitMQ, the AiiDA daemon, the aiida-tasks service and
(for the MD task) a janus/MACE image started by the daemon. The only host requirement is Docker.

To try it on your own machine (Linux/Docker or macOS/Podman) with a worked demo run, start with
`docs/quickstart.md`. This page is the reference for a VM deployment.

## Prerequisites

- Ubuntu 22.04 or 24.04, **amd64** (x86_64). The FEFF binary from xraylarch is x86_64-only, so an arm64 VM
  cannot run the EXAFS task.
- Docker Engine with the compose plugin, v2.17 or newer (`docker compose version`). Podman with podman-compose
  should parse the same file, but it is not the tested path.
- At least 8 GB RAM and 20 GB free disk. The AiiDA daemon needs about 4 GB during an ensemble run. Below
  that the kernel kills it, and the only symptom is exit 137.
- Checkouts next to this repo (paths are set in `deploy/.env`):
  - `aiida-feff` on the `provenance-chir` branch, with the `agent-api` modules (`FEFF_SRC`, default `../../stfc_aiida-feff`);
  - `aiida-mlip` 0.5.0 with aiida-core `>=2.8,<3` (`MLIP_SRC`, default `../../aiida-mlip`);
  - `md-exafs` 0.3.1 or later, which provides `archive_series` for the `exafs-series` view (`MDEXAFS_SRC`,
    default `../../md-exafs`).

  All are copied into the runtime image. Nothing is installed on the host.

  **These checkouts are interim.** `pyproject.toml` has `[tool.uv.sources]` path entries for the three
  plugins, at the fixed paths `/opt/aiida-feff`, `/opt/aiida-mlip` and `/opt/md-exafs`, where both
  Dockerfiles copy them (`--build-context feff`, `mlip`, `mdexafs`). They stay until aiida-mlip 0.6 is released
  and aiida-feff and md-exafs are released or pushed. Then each becomes a version in `dependencies` or a
  `git = "...", rev = "..."` source, `uv.lock` is regenerated, and the build contexts go away.

## The lock and the image digest

`uv.lock` is the single source for the installed environment. Both Dockerfiles run `uv sync --locked` into
the system Python, so the build fails if `pyproject.toml` or a plugin checkout no longer matches the lock.
The service image installs non-editable (`--no-editable`) and the dev image installs editable. Each image
keeps its copy of the lock at `/etc/aiida-tasks/uv.lock` and sets `AIIDA_TASKS_LOCK_PATH` to it.

Regenerate the lock in a container, with the three checkouts mounted at the `/opt` paths and the repo at `/app`:

```bash
podman run --rm -v $PWD:/app \
  -v <aiida-feff checkout>:/opt/aiida-feff:ro -v <aiida-mlip checkout>:/opt/aiida-mlip:ro \
  -v <md-exafs checkout>:/opt/md-exafs:ro -w /app python:3.12-slim \
  sh -c "pip install -q uv && uv lock"
```

The service and daemon record the image they run in under `AIIDA_TASKS_IMAGE_DIGEST`, which compose passes through
from the environment (empty by default; the environment record then stores no digest). Resolve it after building
and before `up`:

```bash
docker compose -f deploy/docker-compose.yml build
export AIIDA_TASKS_IMAGE_DIGEST=$(docker image inspect --format '{{.Id}}' aiida-tasks-runtime:latest)
# podman: podman image inspect --format '{{.Digest}}' aiida-tasks-runtime:latest   (or {{.Id}} when .Digest is empty)
docker compose -f deploy/docker-compose.yml up -d
```

`.Id` is the image's content hash. `.Digest` is the registry manifest digest, so it is empty for an image that
was never pushed or pulled (Docker); use whichever is set.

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
presets. Then it starts the daemon and the service. Re-running `up -d` is safe. Nothing can be approved until you
create the approver token (see Tokens).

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

The DFT tasks (`dft.scf.v1`, `dft.relax.v1`, `dft.bands.v1`) need the QE image, built from `deploy/qe/Dockerfile` (QE 7.4.1, MPICH, OpenMP,
ScaLAPACK, ELPA, GIPAW; CPU only). It is also built on demand and not started by `up`. The first build compiles
QE and takes a while:

```bash
docker compose -f deploy/docker-compose.yml --profile build build qe-image
```

The daemon starts it through `deploy/qe-docker.sh`, and the MPI ranks run inside it (see `deploy/mpirun-docker.sh`).
The NVIDIA NGC QE image is a GPU build and does not run on a CPU host. The EXAFS task needs neither image.

## Tokens

There are two bearer tokens:

| Token | Stored as | Who holds it | Covers |
|---|---|---|---|
| agent | `/config/agent.token` in the `aiida_config` volume, mode 0600 | the agent or MCP client | search, propose, check, list, results, views |
| approver | only its SHA-256, as `approver_token_sha256` in `config.yaml` | the person at the VM only | approve, continue, stop |

Read the agent token only when you need it:

```bash
docker compose -f deploy/docker-compose.yml exec service cat /config/agent.token
```

No approver token file exists, and `init` creates no approver token: an init log is readable by anyone who can read
container logs, and the token authorises approvals. After the first `init` the config holds the all-zero
placeholder hash, which no token matches, so nothing can be approved yet (`serve` logs a warning while it is the
placeholder, and `doctor` fails the `tokens` check). Create the credential yourself, in a terminal:

```bash
docker compose -f deploy/docker-compose.yml run --rm -it service aiida-tasks approver-token --config /config/config.yaml
docker compose -f deploy/docker-compose.yml restart service
```

The command prints the token once and writes only its hash into `config.yaml`. Copy the token somewhere only you
can read; it is not shown again. It refuses to run unless stdout is a terminal (`-it` gives it one), so the token
cannot be piped or redirected to a file. Running it again replaces the hash and revokes the old token. Without
`--config` it only prints the token and the `approver_token_sha256` line.

`-it` allocates a terminal, and a container with a terminal logs its output. With `--rm` the container is removed
when the command exits, and the default `json-file` log driver deletes its log with it. A log driver that ships
output elsewhere (syslog, journald, fluentd, gelf and similar) may keep TTY output, so run the command on a host
whose container logs are not shipped, or check the driver first.

An operator who ran an earlier `init` that printed a token must treat that token as exposed: rotate it with
`approver-token --config` as above, which replaces the hash and revokes the old one.

If you set `approver_token_sha256` by hand instead, the hash must be of a high-entropy random token, such as the
output of `python -c "import secrets; print(secrets.token_urlsafe(32))"`. The server keeps only a SHA-256, so a
hash of a guessable string can be reversed offline.

Never put the approver token in an agent's config, a chat, or a tool argument. `approve`, `continue` and `stop`
prompt for it and refuse to run without a terminal.

## Targets and policy

The operator owns two files in the `aiida_config` volume: `config.yaml` (targets, paths, token settings) and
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
  mlip.md.v1@1:
    targets: [local]
    default_target: local
    limits: {natoms: 200, steps: 100000}
    allow: {model: [mace-mp-0-medium]}
```

`limits` name quantities that the task reports, and `allow` lists values for the task's allowlisted fields. An
allowlist missing from the entry fails closed.

## Connecting a client

Any HTTP or MCP client can drive the service. It is the only AiiDA boundary: a client never imports `aiida` and
never touches the profile.

- **Base URL**: `http://127.0.0.1:8765` (`AIIDA_TASKS_PORT`). The port is loopback only; put TLS in front before
  exposing it.
- **Agent token** (`/config/agent.token`): send it as `Authorization: Bearer <agent token>`. It covers every agent
  operation: search, propose, check, plan and event reads, results and views. Approve, continue and stop are not
  reachable with it.
- **HTTP**: the routes are in `docs/openapi.json` (also served at `/openapi.json`). That file is the contract. Generate
  client types from it, and run `make openapi` after any route or model change.
- **MCP over HTTP**: `http://127.0.0.1:8765/mcp` (streamable HTTP), agent token. The `aiida_tasks_guide` prompt
  carries the task catalogue and the lifecycle advice.
- **MCP over stdio** (for an MCP client on the VM that cannot reach the port). `aiida-tasks mcp` proxies to the HTTP
  API with the agent token:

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
- **Approver token** (hash in `config.yaml`; the token is held by the person): only for a trusted, human-facing client that shows its own approval
  step, and for the CLI and the approval page. It also satisfies agent operations, so any client holding it can do
  everything. Never put it in an agent's config, a tool argument or a model's context.
- **Approval**: `propose_run` returns `approve_url`. A person opens it and enters the approver token (see below).
  Agents propose and check; they do not approve.
- **Events**: `GET /events?after=<seq>&limit=<1-500, default 100>` returns `{events, next_after}` across all plans,
  in seq order. Poll with `after=<next_after>` to pick up state changes. `GET /plans/{id}/events` is one plan's feed.
  A `state_changed` event carries `detail.next_actions`, the same advice `check` returns.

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

Continue a paused plan or stop one the same way (`continue`, `stop`). `continue` on a `differs` pause approves
the paused step as it now stands; if what differs changed since you looked, it is refused with
`differences_changed`, and you run `check` and continue again. Later steps that differ pause in their turn.

## Archive an investigation

```bash
docker compose -f deploy/docker-compose.yml exec service verdi -p aiida-tasks archive create /tmp/<slug>.aiida --groups investigation/<slug>
docker compose -f deploy/docker-compose.yml cp service:/tmp/<slug>.aiida .
```

`verdi archive create` needs sealed processes, so run it once the investigation's processes have finished. A step
still running is not sealed, and the export refuses.

## Compute slots and the MD core budget

- `targets.<name>.max_concurrent` in `config.yaml` caps the active steps on that target across all plans (2 for
  `local` in the example). A step over the cap waits as `queued` (`check` returns `queued: true` and
  `queued_reason`); the plan stays `running`. `stop` works while queued.
- `JANUS_CPUS` in `deploy/.env` (default 8) caps the cores of each MD job (`--cpus`, and `OMP_NUM_THREADS` and
  `MKL_NUM_THREADS`, unless `JANUS_THREADS` is set). It is read when the daemon starts, so after changing it,
  recreate the daemon once no MD job is running: `docker compose $P up -d --no-deps daemon`.

## Smoke test

1. `curl -fsS http://127.0.0.1:8765/health` returns OK.
2. `docker compose -f deploy/docker-compose.yml exec service aiida-tasks --pretty doctor` reports the config, tokens,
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
| `mlip.md.v1` is `unavailable` in `search_tasks` with a janus message | The janus image is not built (`--profile build build janus-image`), or its janus-core is outside aiida-mlip's range. `doctor` shows the same reason. |
| A `dft.scf.v1` step fails at once with exit 305 (402 on the workchain) and `mpirun: command not found` in the calculation's `_scheduler-stderr.txt` | The daemon image has no MPI. It installs `deploy/mpirun-docker.sh` as `/usr/local/bin/mpirun`, which hands the rank count to `qe-docker`, and the ranks start inside the QE container. An image built before that change lacks it: rebuild (`docker compose $P build`) and `up -d`. Read it with `docker compose $P exec service verdi -p aiida-tasks calcjob outputcat <pk> _scheduler-stderr.txt`. |
| A `dft.scf.v1` step fails with exit 305 and `Failed to verify GPU driver` (or `error in Message Passing (mp) module`, code 9035) | The code uses a GPU build of QE (the NVIDIA NGC image). Use the CPU image built from `deploy/qe/Dockerfile` (`aiida-tasks-qe:7.4.1`): build it (`--profile build build qe-image`), then re-run `init` so `compute apply` points `pw@localhost` at it (`docker compose $P up -d`). |
| `dft.scf.v1` is `unavailable` with `pseudo_family_missing` | The SSSP family is not in the profile (`init` could not download it, or the profile is older than this step): `docker compose $P exec service aiida-pseudo install sssp -v 1.3 -x PBEsol -p efficiency`, or `docker compose $P run --rm init`. `search_tasks` and `doctor` pick it up within a minute (preflight is cached for 60 s). |
| Propose fails with `missing_role_code` | The target has no code for a role the task needs. Add it under `targets.<name>.codes` in `config.yaml`, then `doctor`. |
| Approve refused, or `paused` with `fingerprint_changed` | A task's code or declarations changed (a service or plugin upgrade) after the proposal. Propose the plan again. |
| MD or EXAFS step cannot write its folder | The work folder is not writable by the aiida uid (`AIIDA_UID`:`AIIDA_GID`, default 1000:1000): `sudo chown -R $AIIDA_UID:$AIIDA_GID "$AIIDA_WORK_DIR"`, or set `AIIDA_UID`/`AIIDA_GID` to the owner and rebuild. |
| RabbitMQ "delivery acknowledgement timed out" | `consumer_timeout` not applied. Check that `deploy/rabbitmq.conf` is mounted and restart `rabbitmq`. |
| EXAFS step fails with exit 310 and an empty `log.dat` on an arm64 host | The bundled FEFF binary is x86_64-only. Under qemu-user (binfmt) the arm64 image lacks the x86_64 loader. Extract an amd64 glibc sysroot (e.g. `/lib64` and `/lib/x86_64-linux-gnu` from an amd64 `python:3.12-slim`) into a folder the daemon can read and set `QEMU_LD_PREFIX` to it on the daemon (a local compose override). Slow, for testing only. |
| Local Podman (Mac): `permission denied` on the socket even with `DOCKER_GID` set | The Podman VM enforces SELinux. Add `security_opt: ["label=disable"]` to daemon and service in a local override file; with rootless Podman `DOCKER_GID=0` reaches the socket. Compose cannot use `additional_contexts` without buildx: build the runtime image with `podman build --build-context feff=… --build-context mlip=… --build-context mdexafs=… -f deploy/Dockerfile.service`. |

## Not included on purpose

- SCARF or any HPC computer configuration. Only localhost presets are applied; SCARF is set up per user with
  `aiida-tasks compute configure`.
- TLS. The service binds to 127.0.0.1 only. Put TLS termination (reverse proxy) in front before exposing it.
- A local LLM (Ollama), and client UIs. Clients live in their own repos (see "Connecting a client").
- Automatic janus image build on `up` (kept behind a profile so the common path stays fast).
- Backups, retention of AiiDA data, and any multi-tenant setup. One VM is one tenant.
- aiida-core 3.x and the ZeroMQ broker.
