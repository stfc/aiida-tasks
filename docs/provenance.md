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
  seconds without a call that carried its id (`propose_run`, `create_investigation`, `update_investigation`,
  `what_changed`). A long wait should poll `what_changed` with the session id. An ended session is not reused,
  except that a session the timeout closed can still receive its transcript, once.
- A **plan** is what a person approves. Approving it approves every step as shown, with a new approval when a
  step differs (below).
- `correlation_id` traces one request chain. It is not a session id.

## What is stored where

| What | Where | Mutable |
|---|---|---|
| Process (step), its inputs and outputs | AiiDA nodes | no |
| Stamps of a process | extras on the process node | set at submit |
| Approval evidence | `orm.Dict` node, in the investigation Group | no |
| Structure of a step | `StructureData` node, in the Group: stored at approval, or derived at advance for a chained step | no |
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
| `policy_mode` | `locked` (the only mode in Phase 1) |
| `trust` | `registered` (the only value in Phase 1) |
| `note` | the step's why note, or null |
| `protocol` | the protocol name the task built from, null when it has none |
| `overrides` | what the task applied on top of the protocol, as plain JSON (AiiDA nodes as `{"uuid"}`). A task without a protocol records the values it chose itself, for example the MD ensemble, timestep and trajectory interval. |
| `clean_workdir` | `true` or `false` as set from the target config, `"unsupported"` when the process has no such input, null when not recorded |
| `pins` | the task's declared pins (for example the SSSP family and the QE pinned inputs) |
| `environment` | uuid of the environment node |

The process is recorded in the plan first. It, its environment node and its approval node then join the
investigation Group, and every advance repeats the join for the latest process, so a Group lost mid-submission
pauses the plan without orphaning or resubmitting the process. A step is never submitted without an approval
node.

A why note is optional in the plan and sits outside the task fingerprint. The runtime skill always asks for
one. Defaults a task holds as pins or applies itself are released physics (plugin code plus the pinned
defaults of the task definition). They are recorded on the node, never silent, and any number an agent quotes
must come from a stored node.

## Approval evidence

Approval is by a person, through a route an agent cannot reach: the approval page (`/approve/<plan_id>`) or
`aiida-tasks approve`, which reads the approver token with `getpass` and refuses without a terminal. The server
keeps only `approver_token_sha256`, so no plaintext approver token exists on it. `init` creates no token: the
operator runs `aiida-tasks approver-token` in a terminal (it refuses unless stdout is one), and until then the
config holds a placeholder hash that nothing matches. A hand-set hash must be of a high-entropy token. Details are
in `handoff.md` section 4.2.

Each approval stores an immutable `orm.Dict` and adds it, with the structure nodes created at approval, to the
Group, before the plan is marked approved, so the structure of a step that never runs is archived too. It
holds `plan_id`, `investigation`, `correlation_id`, `session_id`, `workspace`, the approved `spec`, the
`steps` it covers, the `resolved` steps (with target, transport type, the computer's label, uuid, hostname, scheduler type and workdir, the code uuid
per role, scheduler options per role, the step's note and the predicted quantities), the task `fingerprints`, `taskset_hash`, the `structure_nodes` created at approval, the
`policy` as it stood and `policy_mode`, `approved_by`, `approved_via` and `at`. Its extras are
`aiida_tasks_kind: "approval"`, `plan_id` and `investigation`.

- `approved_by` is the free-text name the approver gave, `approver` by default. Accounts come later.
- `approved_via` is `cli`, `approve_page` or `http`. A client states it in the `X-Aiida-Tasks-Client` header. It
  is a label for the record, not an authentication.
- **Re-approval.** Before a step is submitted, the service evaluates it again against the real upstream
  outputs. It pauses with `pause_code: differs` when the target's transport type or computer (label, uuid, hostname, scheduler type or workdir),
  the code of any role (uuid) or the scheduler options differ from the approved ones, when a predicted quantity
  is larger than the approved one, or when a policy limit is now exceeded. Filling in a step reference does not
  count as a difference. A smaller prediction does not either. `continue` on that pause re-approves the
  **paused step only**: the approver is shown the differences in the `paused` event, and `continue` evaluates
  the step again and is refused (409 `differences_changed`, the plan paused again with the new differences)
  when they are no longer the ones shown. Otherwise it stores a **new approval node** with a
  `supersedes_approval` extra naming the previous one, and holds the accepted `differences` (the `continued`
  event repeats them). The new node covers the paused step and those after it,
  but later steps keep the values they were approved with, so each is evaluated when due and pauses with its
  own `differs` if it differs. Processes carry the uuid of the approval they ran under in `approval`. A limit
  that is exceeded cannot be approved: the plan must be proposed again, or the operator raises the limit and
  the approver checks and continues.

## Environment record

`provenance.environment_record` is computed once at service start and holds `python_version`; `packages`
(version for each distribution: aiida-core, aiida-tasks, every distribution providing an `aiida_tasks.tasks`
entry point, `Settings.environment_packages`, their direct requirements, and the requirements of those that
are AiiDA plugins; an editable install adds `editable: true` and a `source_sha256` of its source tree);
`lock_sha256` (the file named by `AIIDA_TASKS_LOCK_PATH`); `image_digest` (`AIIDA_TASKS_IMAGE_DIGEST`); and
`taskset_hash`. A missing lock or digest is null, and a missing digest logs a warning. An editable install's
`source_sha256` covers every file of the tree except `.git`, `.venv`, caches, `build`, `dist`, `*.egg-info`,
`node_modules` and `*.pyc`, so a changed log or data file changes it too; keep generated files out of the source
directory of an editable install.

The record is computed in the service process. The daemon runs the processes but does not compute it, so the
service and the daemon must run the same image; the compose stack uses one image for both. A daemon on another
image would leave the record describing software the processes did not run on.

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
A session that the idle timeout closed can still receive its transcript, once: `session_end` with a transcript
stores it, sets the extra and records a `session_ended` event with the transcript. A client-ended session, or one
that already has a transcript, is a 409. Request text is bounded (a 422 over the limit): the transcript at 20
million characters, a goal at 10,000, a step note at 5,000, and the harness, model, skill and MCP names and
values at 200.

Redaction, version 1, reads the transcript line by line. A line that parses as a message object is redacted and
capped structurally. Any other line is text: secrets are replaced and the line is capped.

- Tool-role content over `transcript_max_tool_output` bytes (default 4096) keeps its first and last five
  lines, is cut to about that size, and gains `[truncated, N bytes]` with N the original size. Content that is
  not a string is measured by its JSON size. Text inside list-of-blocks content, and inside nested
  `tool_result` blocks, is cut the same way, and any other oversized block is replaced by a block that keeps
  its `type`, `name` and `id` (short strings) and holds the marker as `truncated`.
- Every other message, its `tool_calls` and every text line is capped at four times that size, so no single
  message is unbounded.
- Known secret values are replaced with `[REDACTED:<name>]`, raw and JSON-escaped: the agent token, and the
  value of every environment variable whose name ends in `_TOKEN`, `_KEY` or `_SECRET` or contains `PASSWORD`.
  Values shorter than 8 characters are never replaced.
- Any run of `[A-Za-z0-9_-]` at least 32 long, or any 43-character window of a run up to 512 long, whose
  SHA-256 is the approver token's hash is replaced with `[REDACTED:APPROVER_TOKEN]`, so a pasted approver
  token does not reach a transcript. A run over 512 characters is replaced by `[REDACTED:LONG_TOKEN_RUN, N
  chars]` without being searched. Searching costs one hash per window, so each transcript has a budget of
  2,000,000 hashes; once it is spent, every further run of 43 to 512 characters becomes
  `[REDACTED:UNSCANNED_TOKEN_RUN, N chars]`.
- Dict keys inside a message are redacted like values.
- Invalid surrogate characters become `?`.

The size check, the secret lookup and the redaction run on the caller's thread, not the AiiDA worker; only the
storage runs on the worker, so a large transcript does not block other requests.

This is not a secret scanner. Only literal occurrences inside one string are found: a secret the service does
not know, one split across messages or lines, or one encoded (base64, URL-encoded, hex) passes through. A scan
on export is planned for Phase 5.

## Following an investigation

`what_changed(investigation, after_seq, limit, session_id)` returns every event of the investigation with `seq`
above the cursor, in order, and `next_after` for the next call. An optional `session_id` counts as activity, so
polling with it keeps the session from timing out. If the session has already ended (for example the
timeout closed it while the agent was polling), the events are still returned and the session is not touched,
so the agent sees the `session_ended` event and can start a new session; an unknown session is a 404 and one of
another investigation a 409. Events are plan events (`proposed`, `approved`, `submitted`,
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

`verdi archive create` needs sealed processes, so archive an investigation once its processes have finished. A
plan still running has unsealed processes in the Group, and the export refuses.

## Not in Phase 1

- `open` mode. `policy_mode: open` is rejected at load ("open mode arrives in a later phase"), and `capabilities`
  reports `plan` for every transport. Agents may only propose registered tasks (`trust` is always `registered`).
- Investigation notebook, backlinks, linter and notebook snapshots (Phase 2).
- WorkGraph composition, snippets with declared inputs, ephemeral runs (Phase 3).
- Session containers, patch snapshots of changed code, images built by digest (Phase 4).
- More than one workspace, a commons profile, policy checks on archive import, `detect-secrets` on export,
  real user accounts for approvers (Phase 5).
- Push events, budgets, durable agent integration (Phase 6).
- A task protocol and MD defaults held in the plugins instead of the task definitions. Until then they are
  pins and recorded values.
- An interactive Fourier-parameter UI for chi(R).
