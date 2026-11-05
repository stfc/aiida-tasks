# aiida-tasks (prototype)

Plan, approve and run AiiDA task chains for LLM agents. First chain: MACE MD (`md.mlip.v1`) then
MD-EXAFS (`exafs.ensemble.v1`). Design: `docs/handoff.md`. Contributor rules: `AGENTS.md`.
VM bring-up: `deploy/README.md`.

## Status

Built and unit-tested (in containers, in-process SQLite AiiDA profile, stub/fake FEFF):
core (registry, plan store, policy, propose/approve/advance/continue/stop, reconciler),
both task adapters, HTTP + approval page, MCP, CLI, compute presets, compose stack.

**Not yet run anywhere:** the compose stack against a real RabbitMQ/Postgres/daemon, a real
containerised janus/MACE run, a real FEFF run (the FEFF binary shipped with xraylarch is x86_64
only, so an amd64 VM is needed), real `kill_processes`/`revive_processes`.

## Dependencies

Released versions only, eventually. Until aiida-mlip 0.6 and aiida-feff 0.1.0a2 are released, the
images are built from local checkouts of aiida-mlip `main` and aiida-feff `agent-api`
(`make build`, `deploy/README.md`). Nothing is installed on the host; everything runs in containers.

## Tests

```bash
make build && make test
```
