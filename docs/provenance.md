# Provenance model

What aiida-tasks records about a run, where it keeps it, and what is left for later. This is Phase 1 as built:
the `locked` mode, with registered tasks only. The design background is the decision record
`agentic-provenance-decision-record.md` (D1-D15, amended by A1-A13); where the two differ, this page describes
the code. `handoff.md` describes the service itself.

The aim: a result can be traced to the person who approved it, the agent session that proposed it, the
reason it was run, the inputs and protocol it used, and the software it ran on. All of that is in AiiDA, so
`verdi archive create` carries it.

## Entity hierarchy

```
workspace       the AiiDA profile (config: workspace)
 └ investigation   an AiiDA Group `investigation/<slug>`: goal, status
    └ session        a stored Dict: harness, model, skills, MCP tools, goal; mutable state in extras
       └ plan          the approval unit (plans.sqlite)
          └ process      a stamped AiiDA process, one per step
```

- A **workspace** is one deployment's profile. A self-hosted service has one. Investigations separate the work
  inside it.
- An **investigation** is the unit a person or another agent can pick up. Every plan belongs to one, and the
  service refuses a plan with none. Its `status` (`active`, `paused`, `done`) is a cache for readers. Nothing
  the service does depends on it, and it is not provenance. What happened is in the events, the sessions, the
  approvals and the stamped processes.
- A **session** is one agent run. The service creates the id (`session_start`, the node uuid), and the client
  passes it on its calls. A session ends with `session_end`, or by the reconciler after `session_idle_timeout`
  seconds without a call that carried its id (`propose_run`, `create_investigation`, `update_investigation`).
  An ended session is not reused.
- A **plan** is what a person approves. Approving it approves every step as shown, with a new approval when a
  step differs (below).
- `correlation_id` traces one request chain. It is not a session id.

## What is stored where

| What | Where | Mutable |
|---|---|---|
| Process (step), its inputs and outputs | AiiDA nodes | no |
| Stamps of a process | extras on the process node | set at submit |
| Approval evidence | `orm.Dict` node, in the investigation Group | no |
| Environment record | `orm.Dict` node (one per distinct environment), in the Group | no |
| Session start facts | `orm.Dict` node, in the Group | no |
| Session state (`state`, `last_seen`, `ended_at`, `ended_by`, `transcript`) | extras on the session node | yes |
| Transcript | `SinglefileData` node (`transcript.jsonl` or `.txt`), in the Group | no |
| Investigation goal, status, workspace, creator | extras on the Group | yes (goal, status) |
| Plans, resolved steps, structure node uuids, pause state | `plans.sqlite` | yes |
| Event log (`seq`, plan and investigation events) | `plans.sqlite` | append-only |

The rule: what a reader of an archive needs lives on AiiDA nodes and Groups. `plans.sqlite` is the service's
working log. It is not part of an archive, and a lost one leaves every process self-describing through its
stamps. Links between these records are uuids in extras and Dict fields, not provenance links, because plugin
WorkChains reject inputs they do not declare.

Extras that mark the kind of a node: `aiida_tasks_kind` is `approval`, `session` or `transcript`. Approval,
session and transcript nodes also carry an `investigation` extra, and transcripts a `session` extra.

## The stamp set

Every submitted process gets these extras before the broker sees it (`provenance.stamps`):

| Key | Value |
|---|---|
| `workspace` | `Settings.workspace` |
| `investigation` | the slug |
| `session` | the session id that proposed the plan, or null |
| `plan_id`, `step` | the plan and the step index. Crash recovery finds a process by these two. |
| `correlation_id` | the plan's correlation id |
| `task_id`, `task_version`, `fingerprint` | the task, its version and its fingerprint at submit |
| `approval` | uuid of the approval node that covers this step |
| `policy_mode` | `locked` or `open` |
| `trust` | `registered` (the only value in Phase 1) |
| `note` | the step's why note, or null |
| `protocol` | the protocol name the task built from, null when it has none |
| `overrides` | what the task applied on top of the protocol, as plain JSON (AiiDA nodes as `{"uuid"}`). A task without a protocol records the values it chose itself, for example the MD ensemble, timestep and trajectory interval. |
| `clean_workdir` | `true` or `false` as set from the target config, `"unsupported"` when the process has no such input, null when not recorded |
| `pins` | the task's declared pins (for example the SSSP family and the QE pinned inputs) |
| `environment` | uuid of the environment node |

The process, its environment node and its approval node are added to the investigation Group at submit.

A why note is optional in the plan and sits outside the task fingerprint. The runtime skill always asks for
one. Defaults a task holds as pins or applies itself are released physics (plugin code plus the pinned
defaults of the task definition). They are recorded on the node, never silent, and any number an agent quotes
must come from a stored node.

## Approval evidence

Approval is by a person, through a route an agent cannot reach: the approval page (`/approve/<plan_id>`) or
`aiida-tasks approve`, which reads the approver token with `getpass` and refuses without a terminal. The server
keeps only `approver_token_sha256`, so no plaintext approver token exists on it. Details are in `handoff.md`
section 4.2.

Each approval stores an immutable `orm.Dict` and adds it to the Group, before the plan is marked approved. It
holds `plan_id`, `investigation`, `correlation_id`, `session_id`, `workspace`, the approved `spec`, the
`steps` it covers, the `resolved` steps (with target, transport type and scheduler options per role, and the
predicted quantities), the task `fingerprints`, `taskset_hash`, the `structure_nodes` created at approval, the
`policy` as it stood and `policy_mode`, `approved_by`, `approved_via` and `at`. Its extras are
`aiida_tasks_kind: "approval"`, `plan_id` and `investigation`.

- `approved_by` is the free-text name the approver gave, `approver` by default. Accounts come later.
- `approved_via` is `cli`, `approve_page` or `http`. A client states it in the `X-Aiida-Tasks-Client` header. It
  is a label for the record, not an authentication.
- **Re-approval.** Before a step is submitted, the service evaluates it again against the real upstream
  outputs. It pauses with `pause_code: differs` when the target's transport type or the scheduler options
  differ from the approved ones, when a predicted quantity is larger than the approved one, or when a policy
  limit is now exceeded. Filling in a step reference does not count as a difference. A smaller prediction does
  not either. `continue` on that pause stores a **new approval node** for the remaining steps, with a
  `supersedes_approval` extra naming the previous one, and later processes carry the new uuid in `approval`. A
  limit that is exceeded cannot be approved: the plan must be proposed again.

## Environment record

`provenance.environment_record` is computed once at service start and holds `python_version`; `packages`
(version for each distribution: aiida-core, aiida-tasks, every distribution providing an `aiida_tasks.tasks`
entry point, `Settings.environment_packages`, their direct requirements, and the requirements of those that
are AiiDA plugins; an editable install adds `editable: true` and a `source_sha256` of its source tree);
`lock_sha256` (the file named by `AIIDA_TASKS_LOCK_PATH`); `image_digest` (`AIIDA_TASKS_IMAGE_DIGEST`); and
`taskset_hash`. A missing lock or digest is null, and a missing digest logs a warning.

It is stored as one `orm.Dict` per distinct record (an `env_hash` extra is the sha256 of its canonical JSON)
and reused by every process. `uv.lock` is the single source of truth for versions: the images install from it
with `uv sync --locked`. For now three plugins (aiida-feff, aiida-mlip, md-exafs) are interim path sources in
`pyproject.toml`, so the lock names no version or revision for them. The environment record's `source_sha256`
covers their editable source. This goes away when they are released or pinned by revision.

## Sessions and transcripts

`session_start` stores the facts the client declares (harness and version, model, skills and MCP tools with
versions, goal), plus `started_at`, `workspace` and `investigation`. Skill and MCP names contain no `.`
(AiiDA does not allow it in a key).

`session_end` takes an optional transcript: JSONL with one `{role, content, tool?}` per line, or plain text. It
is redacted, stored as a `SinglefileData` in the Group, and its uuid goes in the session's `transcript` extra.
Redaction, version 1:

- Tool-role content over `transcript_max_tool_output` bytes (default 4096) keeps its first and last five
  lines, is cut to about that size, and gains `[truncated, N bytes]` with N the original size.
- Known secret values are replaced with `[REDACTED:<name>]`: the agent token, and the value of every
  environment variable whose name ends in `_TOKEN`, `_KEY` or `_SECRET` or contains `PASSWORD`. Values shorter
  than 8 characters are never replaced.
- Plain text only gets the secret replacement.

This is not a secret scanner. A secret the service does not know passes through. A scan on export is planned
for Phase 5.

## Following an investigation

`what_changed(investigation, after_seq)` returns every event of the investigation with `seq` above the cursor,
in order, and `next_after` for the next call. Events are plan events (`proposed`, `approved`, `submitted`,
`paused`, `continued`, `state_changed`, ...) and the events that have no plan: `investigation_created`,
`investigation_updated`, `session_started` and `session_ended`. The cursor is the global `seq`, not a
timestamp. A client merges events for display if it wants a state view.

## Citations

A result is cited as `[[aiida:<uuid>]]`. Every headline `cite` is `"<task_id> [[aiida:<uuid>]] (pk=<pk>)"`. The
pk is for convenience and does not survive an archive import.

A **view** is computed when asked and is stored nowhere. Its output is for display and is not citable. This
includes the chi(R) of the EXAFS `series` view. The stored chi(R) is the `chir` output of
`exafs.ensemble.v1`, computed by aiida-feff at its default Fourier parameters. `exafs.chir.v1` stores one with
other parameters, from an ensemble's averaged spectrum or a stored `XasData`. The `exafs.chir.v1` process records the
parameters it was given as `overrides`, and its output records them as `fourier_params`.

## Archives

All the records of an investigation are in its Group, so one command exports them:

```bash
verdi archive create --groups investigation/<slug> investigation.aiida
```

The archive then holds the group and its extras, the stamped processes with their inputs and outputs (AiiDA's
default link traversal), the approval nodes, the session records, the transcripts and the environment node,
with all extras. Importing it elsewhere merges by uuid. `plans.sqlite` is not exported.

## Not in Phase 1

- `open` mode. `policy_mode: open` is accepted in the config and stamped, and `capabilities` reports
  `core.local` as `auto` for it, but the service still requires approval of every plan. Agents may only propose
  registered tasks (`trust` is always `registered`).
- Investigation notebook, backlinks, linter and notebook snapshots (Phase 2).
- WorkGraph composition, snippets with declared inputs, ephemeral runs (Phase 3).
- Session containers, patch snapshots of changed code, images built by digest (Phase 4).
- More than one workspace, a commons profile, policy checks on archive import, `detect-secrets` on export,
  real user accounts for approvers (Phase 5).
- Push events, budgets, durable agent integration (Phase 6).
- A task protocol and MD defaults held in the plugins instead of the task definitions. Until then they are
  pins and recorded values.
- An interactive Fourier-parameter UI for chi(R).
