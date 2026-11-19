# Quick start: run aiida-tasks locally

This takes you from a fresh checkout to a finished, archived MD → EXAFS run on your own machine, driven from
the command line. It uses the compose stack in `deploy/` (PostgreSQL, RabbitMQ, the AiiDA daemon and the
aiida-tasks service, all in containers). Nothing is installed on the host.

Two routes are described: **Linux amd64 with Docker** (the simple one) and **macOS with Podman** (arm64, works,
with three local workarounds). Plan on about 15 minutes, mostly image builds. The demo run itself takes about
1 minute of MD and a few minutes of EXAFS (longer on a Mac, where FEFF runs under emulation).

For a production-like VM setup, tokens, targets and policy, see `deploy/README.md`. For what is recorded, see
`docs/provenance.md`.

## 1. What you need

- Docker Engine with compose v2.17+ (Linux), or Podman 5+ with a running machine and `docker-compose` (macOS:
  `podman machine init --cpus 4 --memory 8192 && podman machine start`).
- At least 8 GB RAM for the containers and 20 GB disk.
- macOS: the local base image must be arm64, or builds run under emulation and crash. Check with
  `podman image inspect --format '{{.Architecture}}' docker.io/library/python:3.12-slim` (if it says `amd64`, run
  `podman pull --platform linux/arm64 docker.io/library/python:3.12-slim`).
- Three plugin checkouts, until they are released (see `deploy/README.md`, "Prerequisites"):

  | Plugin | Checkout | Branch |
  |---|---|---|
  | aiida-feff | `stfc/aiida-feff` | `provenance-chir` |
  | aiida-mlip | `stfc/aiida-mlip` | 0.5.0 with aiida-core `>=2.8,<3` |
  | md-exafs | the md-exafs repo | 0.3.1 or later |

## 2. Configure

From the repo root:

```bash
cp deploy/.env.example deploy/.env
mkdir -p "$HOME/aiida-tasks-work"
```

Edit `deploy/.env`:

- `POSTGRES_PASSWORD` and `RABBITMQ_PASSWORD`: any random strings.
- `FEFF_SRC`, `MLIP_SRC`, `MDEXAFS_SRC`: absolute paths to the three checkouts.
- `AIIDA_WORK_DIR`: the folder you just made, as an absolute path (e.g. `/home/you/aiida-tasks-work`). It must
  be the same path on the host and in the containers, because MD runs in a sibling container that mounts it.
- `JANUS_CPUS`: cores per MD job, at most what your machine (or Podman VM) has, e.g. `2`.
- Linux: `DOCKER_GID` from `getent group docker | cut -d: -f3`, and `AIIDA_UID`/`AIIDA_GID` from `id -u`/`id -g`
  so the containers can write the work folder.
- macOS/Podman: `DOCKER_GID=0`, leave `AIIDA_UID`/`AIIDA_GID` at 1000 (Podman maps the ids), and make the work
  folder writable: `chmod 777 "$HOME/aiida-tasks-work"`.

The stack's compose project is `aiida_tasks_prototype` and its port is 8765. To run a second stack beside it, set
`COMPOSE_PROJECT_NAME` and `AIIDA_TASKS_PORT` (and `AIIDA_TASKS_BASE_URL`) to other values.

Then load the shell setup. It defines `dc`, the compose command used on the rest of this page, picks Docker or
Podman, and exports the variables the stack needs. **Source it again in every new terminal, and after building
the images** (it reads the image digest):

```bash
. deploy/quickstart.env.sh
```

## 3. Build the images

```bash
# Linux, Docker
dc build
dc --profile build build janus-image

# macOS, Podman (compose cannot use the plugin build contexts without buildx, so build with podman)
make runtime-image janus-image \
  FEFF_CTX=/path/to/aiida-feff MLIP_CTX=/path/to/aiida-mlip MDEXAFS_CTX=/path/to/md-exafs

. deploy/quickstart.env.sh       # both: picks up the new image digest
```

The digest is recorded in every run's environment record. The janus image (MACE, CPU torch) is needed by the MD
task only; the QE image for the `dft.*` tasks is optional and slow to build (`deploy/README.md`).

**macOS only: FEFF under emulation.** The FEFF binary bundled with xraylarch is x86_64. The Podman VM runs it
through qemu, which needs an amd64 C library. Copy one into the work folder once and point the daemon at it:

```bash
podman pull --platform linux/amd64 docker.io/library/debian:bookworm-slim
podman tag docker.io/library/debian:bookworm-slim x86-sysroot && podman rmi docker.io/library/debian:bookworm-slim
cid=$(podman create x86-sysroot) && mkdir -p "$HOME/aiida-tasks-work/x86sysroot/lib"
podman cp "$cid:/lib64" "$HOME/aiida-tasks-work/x86sysroot/lib64"
podman cp "$cid:/lib/x86_64-linux-gnu" "$HOME/aiida-tasks-work/x86sysroot/lib/x86_64-linux-gnu"
podman rm "$cid"
ln -sf ../lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 "$HOME/aiida-tasks-work/x86sysroot/lib64/ld-linux-x86-64.so.2"
. deploy/quickstart.env.sh       # now also sets QEMU_LD_PREFIX to the sysroot
```

Use your `AIIDA_WORK_DIR` in place of `$HOME/aiida-tasks-work`; the setup script looks for `x86sysroot` there.
(The tag step keeps the amd64 image from replacing your local arm64 `debian:bookworm-slim`. The `ln` makes the
loader link relative: `podman cp` keeps it absolute, and qemu then cannot resolve it inside the sysroot.)

## 4. Start the stack

```bash
dc up -d --no-build          # Linux may drop --no-build; init runs once, then daemon and service start
dc ps
curl -fsS http://127.0.0.1:8765/health
```

The first start runs `init`: it creates the AiiDA profile, `config.yaml`, `policy.yaml`, the agent token and the
localhost computer and codes, and installs the SSSP pseudopotentials. Check it with `dc logs init`.

Create the approver credential. This is the only secret you type; agents never see it:

```bash
dc run --rm -it service aiida-tasks approver-token --config /config/config.yaml
dc restart service
```

It needs a real terminal (`-it`), refuses otherwise, and prints the token once: copy it somewhere only you can
read. (The init log suggests the same command in its Linux form; with Podman use `dc` as above.) Then check
everything:

```bash
dc exec service aiida-tasks --pretty doctor
```

Every check for the `local` target should be OK. The `scarf` target fails until you configure an HPC computer,
which is expected, so `doctor` exits 1. Every CLI call also prints a few warnings that RabbitMQ 3.13 is not a
supported version; they are harmless here.

## 5. Run the demo

The commands below use the CLI inside the service container with the agent token, as an agent would. Each
prints JSON; add `--pretty` after `aiida-tasks` for indented output.

```bash
dc exec service aiida-tasks capabilities                  # policy_mode: locked; every plan needs approval
dc exec service aiida-tasks create-investigation cu-demo --goal "Try aiida-tasks: MD then EXAFS of fcc Cu"
dc exec service aiida-tasks session-start cu-demo --harness manual --model none
```

Note the `session_id` that `session-start` prints, then propose the example plan
(`examples/cu-md-exafs.json`: 40 steps of MACE MD on a 32-atom Cu cell, then EXAFS on two frames; each step has
a why note):

```bash
SESSION=<session_id>
dc exec -T service sh -c 'cat > /tmp/plan.json' < examples/cu-md-exafs.json
dc exec service aiida-tasks propose /tmp/plan.json --investigation cu-demo --session "$SESSION"
```

The response has a `plan_id` and an `approve_url`. Approve it as the human, either in a browser
(`http://127.0.0.1:8765/approve/<plan_id>`: paste the approver token and your name), or in a terminal:

```bash
dc exec service aiida-tasks approve <plan_id>       # prompts for the approver token and your name
```

Approval stores an approval node and submits step 0. Follow progress:

```bash
dc exec service aiida-tasks what-changed cu-demo    # every event of the investigation, in order
dc exec service aiida-tasks check <plan_id>          # plan state, and each finished step's result
```

When the plan is `finished`, `check` lists both steps with their `process_uuid` and headline values, each cited
as `<task> [[aiida:<uuid>]] (pk=<pk>)`. Look at a result and the stamps on its process:

```bash
dc exec service aiida-tasks result <process_uuid>
dc exec service verdi -p aiida-tasks node extras <process_uuid>
dc exec service verdi -p aiida-tasks group show investigation/cu-demo
```

The EXAFS result includes a stored `chir` output (chi(R) at the default Fourier parameters), which you can cite.
The `series` view (`aiida-tasks view <uuid> series`) is for plotting only.

End the session, optionally storing a transcript (JSONL, one `{"role", "content"}` object per line; secrets and
long tool output are redacted before storage):

```bash
printf '%s\n' '{"role":"user","content":"Run MD then EXAFS on Cu"}' > /tmp/transcript.jsonl
dc exec -T service sh -c 'cat > /tmp/transcript.jsonl' < /tmp/transcript.jsonl
dc exec service aiida-tasks session-end "$SESSION" --transcript /tmp/transcript.jsonl
```

Export the whole investigation (processes, approvals, session, transcript, environment record) as an AiiDA
archive:

```bash
dc exec service verdi -p aiida-tasks archive create /tmp/cu-demo.aiida --groups investigation/cu-demo
dc cp service:/tmp/cu-demo.aiida ~/cu-demo.aiida
```

Open it anywhere with `verdi archive import` into another profile, or inspect it with `verdi archive info`.

## 6. Connect an agent

- Give the agent the workflow: `dc exec service aiida-tasks skill > SKILL.md`, or install it into a skills
  folder with `aiida-tasks skill --install DIR`.
- MCP over HTTP: `http://127.0.0.1:8765/mcp` with `Authorization: Bearer <agent token>`
  (`dc exec service cat /config/agent.token`). MCP over stdio: see `deploy/README.md`, "Connecting a client".
- The agent proposes; you approve through the browser link or the CLI. Never give the agent the approver token.

## 7. Stop or reset

```bash
dc down          # stop, keep the profile and results
dc down -v       # also delete the profile, database and config (then empty the work folder)
```

## When something goes wrong

- `dc logs -f daemon service` shows what the service and daemon are doing.
- A step that pauses: `check` gives `pause_reason` and the next actions. A `differs` pause means the step would
  now run differently from what you approved; `continue` approves the new values.
- `mlip.md.v1` reported `unavailable`: the janus image is missing.
- A step failed (`check` shows the plan `failed`): fix the cause, then propose the plan again. The failed plan and
  its processes stay in the investigation as a record.
- EXAFS fails with exit 310 and an empty `log.dat` on a Mac: `QEMU_LD_PREFIX` was not set when the daemon
  started. Make the sysroot (section 3), source `deploy/quickstart.env.sh` and run
  `dc up -d --no-build --force-recreate daemon`. If `stderr.txt` in the job folder says
  `qemu-x86_64-static: Could not open '/lib64/ld-linux-x86-64.so.2'`, the variable is set but the sysroot's
  `lib64/ld-linux-x86-64.so.2` link is dangling: run the `ln -sf` line from section 3.
- A Mac build dies with `qemu: uncaught target signal 11` while installing packages: the local
  `python:3.12-slim` is an amd64 image. Run `podman pull --platform linux/arm64 docker.io/library/python:3.12-slim`
  and build again.
- More symptoms and fixes: `deploy/README.md`, "Troubleshooting".
