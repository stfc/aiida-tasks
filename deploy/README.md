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
  - `aiida-mlip` main, 0.6 once released (`MLIP_SRC`, default `../../aiida-mlip`).

  Both are copied into the runtime image. Nothing is installed on the host.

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

The EXAFS task does not need it.

## Tokens

Two bearer tokens live in the `aiida_config` volume, mode 0600:

| File | Who holds it | Covers |
|---|---|---|
| `/config/agent.token` | the agent or MCP client | search, propose, check, list, results |
| `/config/approver.token` | the person at the VM only | approve, continue, stop |

Read them only when you need them:

```bash
docker compose -f deploy/docker-compose.yml exec service cat /config/agent.token
docker compose -f deploy/docker-compose.yml exec service cat /config/approver.token
```

Never put the approver token in an agent's config, a chat, or a tool argument.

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

## Smoke test

1. `curl -fsS http://127.0.0.1:8765/health` returns OK.
2. `docker compose -f deploy/docker-compose.yml exec service aiida-tasks doctor` reports the profile, broker,
   daemon and codes.
3. `docker compose -f deploy/docker-compose.yml exec service verdi status` shows PostgreSQL and RabbitMQ.
4. Search for tasks with the agent token:
   `curl -fsS -H "Authorization: Bearer $AGENT" -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8765/search_tasks`
   (`AGENT=$(docker compose -f deploy/docker-compose.yml exec -T service cat /config/agent.token)`).
5. Propose a small EXAFS run, approve it, then `check` until it finishes. Use `/openapi.json` for the
   PlanSpec shape.

## Operations

- Logs: `docker compose -f deploy/docker-compose.yml logs -f daemon service`.
- Stop, keep data: `docker compose -f deploy/docker-compose.yml down`.
- Wipe everything, including the profile and data: `docker compose -f deploy/docker-compose.yml down -v`
  (and delete the work folder if you want a clean start).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `POSTGRES_PASSWORD must be set` | `deploy/.env` is missing or incomplete. |
| Build fails with "build context ... not found" | `FEFF_SRC` or `MLIP_SRC` in `deploy/.env` does not point at a checkout. |
| `init` exits non-zero | `docker compose ... logs init`. |
| `permission denied ... docker.sock` in the daemon or service | Set `DOCKER_GID` to the host's docker group (`getent group docker`), then `up -d` again. |
| Daemon exits with code 137 | Out of memory. Check `free -h` and `docker stats`; the host needs at least 8 GB free. Restart policy brings it back. |
| MD step fails with "image not found" | The janus image is not built: `--profile build build janus-image`. |
| MD or EXAFS step cannot write its folder | The work folder is not writable by uid 1000: `sudo chown -R 1000:1000 /var/lib/aiida-tasks/work`. |
| RabbitMQ "delivery acknowledgement timed out" | `consumer_timeout` not applied. Check that `deploy/rabbitmq.conf` is mounted and restart `rabbitmq`. |

## Not included on purpose

- SCARF or any HPC computer configuration. Only localhost presets are applied; SCARF is set up per user with
  `aiida-tasks compute configure`.
- TLS. The service binds to 127.0.0.1 only. Put TLS termination (reverse proxy) in front before exposing it.
- A local LLM, goldilocks itself, and its settings panel.
- Automatic janus image build on `up` (kept behind a profile so the common path stays fast).
- Backups, retention of AiiDA data, and any multi-tenant setup. One VM is one tenant.
- aiida-core 3.x and the ZeroMQ broker.
