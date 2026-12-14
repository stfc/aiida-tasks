---
name: aiida-tasks
description: Run computational tasks (MLIP, MD, EXAFS, DFT, shell scripts) through the aiida-tasks service, with a person approving every plan and every result recorded in AiiDA. Use for any request to plan, run, follow or report on such calculations, or to cite their results.
metadata:
  version: "1"
---

# aiida-tasks

The service runs chains of registered tasks on AiiDA. You plan. A person approves. Nothing runs before that,
and you cannot approve, continue or stop a plan. Everything you do lands in an investigation, so that a person
or another agent can pick it up from the record.

Each call has a CLI form (`aiida-tasks <command>`, JSON on stdout) and an MCP tool form. Use whichever your
harness has. Both reach the same service with the agent token.

## Workflow

Do the steps in order. Each ends on a criterion.

1. **Capabilities.** `aiida-tasks capabilities` / tool `capabilities`. Done when you know the policy mode, the
   allowed actions and the limits. Plan only inside them.
2. **Investigation.** `list-investigations` / `list_investigations`, then `get-investigation SLUG` or
   `create-investigation SLUG --goal "..."` / `create_investigation`. A slug is lowercase letters, digits,
   `.`, `_`, `-`. Done when you hold the slug of the investigation this work belongs to. Continue an existing
   one when its goal matches.
3. **Session.** `session-start SLUG --harness NAME --harness-version V --model M --skill aiida-tasks=1
   --mcp aiida-tasks=V --goal "..."` / `session_start`. Done when you hold the `session_id`. Pass it to
   every call that takes one. A session closes on its own after it has been idle too long; if a call says
   `session_ended`, start a new one. A closed session can still take its transcript (step 10), once.
4. **Search.** `search [QUERY]` / `search_tasks`. Returns compact summaries by default (`id`, `version`,
   `description`, `targets`, `unavailable`, `outputs`). Pass `--full` / `detail="full"` with a `query`
   naming the task(s) you plan to use to read their `usage`, `input_schema` and `examples`. Done when every
   step you plan uses a listed task, its exact `version`, and a target that is not unavailable. Use only
   inputs the schema lists.
5. **Propose.** Write the plan as JSON (`steps`, each with `task_id`, `version`, `inputs`, `target`, `note`).
   `aiida-tasks propose plan.json --investigation SLUG --session SESSION_ID` / `propose_run`. **Every step
   carries a `note`**: why this step is run and why its inputs have these values, in a sentence or two. It is
   stored on the step's process. Chain steps with `{"step": i, "output": "port"}`. Done when the reply holds a
   `plan_id`. If it holds errors, change the inputs they name and propose again. To replace a plan, set
   `supersedes` to its `plan_id`.
6. **Hand over for approval.** Under MCP elicitation, `propose_run` asks the person directly through an
   inline confirmation form: when it returns `approved: true`, the plan is already approved and running —
   go straight to step 7 and do not ask the person to open `approve_url`. Only when the state is still
   `awaiting_approval` (CLI, URL mode, or declined/unsupported form) give the person the `approve_url` as a
   clickable Markdown link (never in backticks) with a summary of the plan (steps, predicted sizes, notes)
   and tell them they must open it and approve. Approval needs the approver token or confirmation, which
   only the person holds: you never `approve`, `continue` or `stop`, and you never ask for or pass that token.
7. **Follow.** `what-changed SLUG --after N --session SESSION_ID` / `what_changed`: start at `0`, then pass
   the reply's `next_after` as the next `after`. Always pass the session id: polling with it keeps your session
   from timing out while a long run goes on; if the reply shows `session_ended` for your session, the timeout
   closed it: start a new one. It returns every event of the investigation in order: plan, session and
   investigation events. `check PLAN_ID` / `check` gives one plan's state, its `next_actions`, each step's
   `structure_uuid` and `process_uuid`, and every finished step's `envelope` (including `outputs`). To find
   existing plans, filter `list` / `list_chains` by `investigation`, `element`, `query`, `task_id`, `states`
   or `active` (newest first, with `investigation` and `formulas`). Done when the plan is `finished`, `failed`
   or `stopped`.
8. **Pauses.** A paused plan waits for a person. Read `pause_code` and `pause_reason`, tell the person, and
   wait.
   - `differs`: a later step would run differently from what was approved (another transport, computer,
     code or scheduler options, a larger predicted size, or a limit now exceeded). The `paused` event lists
     each difference. The person approves that step as it now stands with `continue`, which stores a new
     approval for it; later steps keep their approved values and pause in turn if they differ. If what
     differs changed meanwhile, `continue` is refused (`differences_changed`): `check` the plan, show the
     person the new differences and let them continue again. When a limit is exceeded, propose again instead.
   - `flags`: the person decides whether the failed flags are acceptable.
   - `fingerprint_changed`, `step_blocked`: propose again with `supersedes`.
9. **Results & 3D viewer.** `result UUID` / `get_result`. Use `check(plan_id)` to get any step's input
   `structure_uuid` (present after approval, and for chained steps after the upstream step finishes) or
   finished `envelope.outputs[port]` UUID directly (no need to scan `plan_events`). Calling
   `get_result(uuid)` on a `StructureData` or `TrajectoryData` renders it inline in the 3D viewer; use
   `get_view` for plots (`series`) or standalone `view_url` links (always as clickable Markdown links).
   Done when every number you will quote comes from an envelope or a stored node you read in this session.
10. **End.** Write the session as JSONL, one `{"role", "content", "tool"?}` per line, then
    `session-end SESSION_ID --transcript FILE` / `session_end`. The service shortens long tool output and
    removes known secrets (and any pasted approver token) before it stores the transcript, and caps every
    message, and it replaces any unbroken run of over 512 letters, digits, `-` or `_` with a marker, so
    summarise very long output yourself. Done when the reply shows `state: ended`. If the idle
    timeout closed the session first, call `session_end` with the transcript anyway: it is stored once.

When the goal is reached, `update-investigation SLUG --status done`. A status is a label for readers, not a
record. To archive an investigation (`verdi archive create OUT.aiida --groups investigation/SLUG`), wait until its
processes have finished: the export needs sealed processes and refuses a running one.

## Citing

- Cite a result as `[[aiida:<uuid>]]`. Every headline `cite` string already carries it: copy the string as
  given. The pk in it is a convenience.
- Cite a stored output by its own uuid, from the envelope's `outputs` (port to uuid).
- A **view** (`view UUID NAME` / `get_view`) is computed on request and stored nowhere. It is for display. Its
  numbers are not citable, and no later step may be built on them. The `series` view's chi(R) is one such
  value: cite the stored `chir` output of the `exafs.ensemble.v1` step instead. For a transform with other
  Fourier parameters, run `exafs.chir.v1` on the ensemble's `averaged_xas__all` output (or on a stored
  `XasData` by uuid) and cite its `chir` output.
- Every number in your answer comes from a stored node. A value you computed or remembered yourself is not
  quoted. When a number you need is not stored, say so and propose a step that stores it.

## Departing from defaults

A task's defaults and protocol are the released physics. Depart from them only through the task's own
documented inputs (its `usage` names them, for example `protocol` or `timestep`). There is no free-form
`overrides` input. The service records the protocol and the values applied as `protocol` and `overrides` on
the process. Say in the step's `note` what you changed and why.

## Reading the record

Each process carries these extras: `workspace`, `investigation`, `session`, `plan_id`, `step`, `task_id`,
`task_version`, `fingerprint`, `approval` (uuid of the approval node), `policy_mode`, `trust`, `note`,
`protocol`, `overrides`, `clean_workdir`, `pins` and `environment` (uuid of the environment record). Quote them
from the node when you describe how a result was made.

## Commands and tools

| Call | CLI | MCP tool |
|---|---|---|
| deployment limits | `capabilities` | `capabilities` |
| investigations | `create-investigation`, `list-investigations`, `get-investigation`, `update-investigation` | `create_investigation`, `list_investigations`, `get_investigation`, `update_investigation` |
| sessions | `session-start`, `session-end` | `session_start`, `session_end` |
| tasks | `search` | `search_tasks` |
| plans | `propose`, `check`, `list` | `propose_run`, `check`, `get_proposal`, `list_chains` |
| follow | `what-changed`, `events [--plan ID]` | `what_changed`, `events`, `plan_events` |
| results | `result`, `view` | `get_result`, `get_view` |

`advance` exists on the CLI and HTTP only. The service advances plans itself about every 30 seconds. The
`aiida_tasks_guide` MCP prompt carries the task catalogue and the advice for each plan state.
