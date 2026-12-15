# aiida-tasks

Prototype of the service in `docs/handoff.md`, which describes it as built (architecture, operations,
task contract, plan store). Everything runs in containers. **Never install anything on the host** (no
pip/uv/venv/brew). Never push to GitHub.

## Running things

```bash
make viewers                    # builds gitignored plot_viewer.html & structure_viewer.html in a node container
make build                      # builds aiida-tasks-dev:latest from uv.lock (also builds viewers in-image)
podman run --rm -v $PWD:/app aiida-tasks-dev:latest pytest -q tests/test_x.py
podman run --rm -v $PWD:/app aiida-tasks-dev:latest ruff check src tests   # image lacks ruff: uv pip install --system ruff in a throwaway container run
make openapi                    # regenerates docs/openapi.json; commit it with every API change
```

The host repo is bind-mounted over `/app`; the install is editable, so new `.py` files are picked up
without a rebuild. On a fresh checkout, run `make viewers` once so the gitignored single-file viewer
HTML bundles exist under `src/aiida_tasks/transports/` for bind-mounted test runs (`make test` runs
it automatically when they are absent). New entry points, entry-point groups or dependencies need
`make build`. The Podman
machine has 2GiB RAM: unit tests only, with the in-process `aiida_profile` fixture
(`aiida.tools.pytest_fixtures`, sqlite backend, no broker); start no RabbitMQ or Postgres. The image is
arm64 on the Mac, and the bundled FEFF binary is x86_64-only, so tests use a fake FEFF script as
aiida-feff's own tests do (`tests/test_ensemble_run.py` in the aiida-feff repository).

## Style

Python 3.12, ruff `E,F,I`, line length 100, snake_case, domain modules (no `utils.py`), factual
docstrings, comments only where non-obvious. Pydantic models for wire types live in `models.py`.
One clear API: no compat shims, no migration code, no deprecated aliases (the package is unreleased).
Tests assert behaviour, not text.

## Layout

The **kernel** is every module in `src/aiida_tasks/` except `tasks/`, `transports/` and `presets/`. It
names no engine (MD, MLIP, janus, EXAFS, FEFF, QE, VASP) and no code role; `tests/test_kernel_names.py`
scans the source for this. Engine knowledge lives in `tasks/` and `presets/`: a new task is one module
and one entry point, with no kernel or transport edit. Module roles are in each module's docstring;
`models.py` and `task.py` hold the contracts.

`ops.py` is the one table of operations and says which are approver-only. HTTP routes, MCP tools and CLI
commands derive from it, and parity tests check them. Approver operations never reach MCP, and `advance`
never does either. Every AiiDA call runs on the single `worker.py` thread, and plan writes happen there only.

## Tasks

Physics belongs to the plugin's workchain and protocol, so a task stays agnostic: it selects the
protocol, supplies the structure and the inputs the plugin cannot choose (pseudos, codes), maps outputs
onto the envelope, and exposes few physics inputs. Defaults, thresholds and algorithms stay in the plugin.
A value a task does pin is held in `pins`, so the fingerprint carries it.

To add or change a task over a WorkChain or CalcJob, use the `add-workchain-task` skill
(`.agents/skills/add-workchain-task/SKILL.md`). The rules every task follows:

- `id` and `version` come from the plugin's exported `TASK_ID` where it exists (`aiida_feff.summary.TASK_ID`).
  Plans name `(task_id, version)`; nothing resolves to "latest". Any physics change bumps the version.
- The fingerprint (`registry.fingerprint`) covers the declarations, `pins` and the plugin distribution's
  name and version. Approval is refused when it changed.
- A task declares `targets`, `code_roles` and `optional_code_roles`, and never names a code label, queue,
  partition or computer. The operator maps roles to codes per target.
- Scheduler options, `prepend_text` and environment come from operator config through
  `targets.metadata_options`. A task may override `max_wallclock_seconds` and the machine and MPI counts,
  and take `omp_threads` (an int, which becomes an `OMP_NUM_THREADS` line).
- Tasks never submit and never store nodes: `build_inputs` returns a builder that may hold unstored nodes,
  and only `execution.py` submits. Validate AiiDA-side with `process_class.spec().inputs.validate(...)`,
  which writes nothing.
- `preflight(target)` runs on the worker thread; an error marks the task `unavailable` for that target
  (it is not delisted). `classify(node)` returns `finished`, `partial` (pauses the plan, can be
  overridden) or `failed`; the kernel reads no exit codes.
- `units` are authoritative. A headline value is `{"value","unit","cite"}` with
  `cite = "<task_id> [[aiida:<uuid>]] (pk=<pk>)"` (`workchain.citation` builds it).
- `clean_workdir` comes from the operator's target config only: `WorkChainTask.build_inputs` sets the
  process's `clean_workdir` input when its spec has one and records the value (`"unsupported"` when
  not). A task that does not subclass `WorkChainTask` calls `workchain.apply_clean_workdir` itself.
- Every task reports `calcjobs` in its prediction and in `quantities`. Operator limits name the other
  `Prediction.quantities` entries.
- `role_plugins` (role -> fnmatch pattern over a code's `default_calc_job_plugin`) lets
  `init-config --from-profile` map a profile's codes to the task's roles; it stays out of the fingerprint.
- `usage` and `examples` document the task for clients and stay out of the fingerprint, so editing them
  needs no version bump. Each example validates against `input_model`.
- Derived structures (a supercell) are the kernel's job, through `derive_structure` and
  `derive_prediction`; see `docs/handoff.md` section 6.3.
- The daemon env never imports torch, mace or janus calculators; the `mlip.*` tasks only build aiida-mlip inputs.
- `tests/test_conformance.py` runs every task the entry points load. A task whose examples need stored
  nodes or database state adds one `CASES` entry.

## Rules for implementation subagents

Read `AGENTS.md`, `models.py`, `task.py` and the relevant parts of `docs/handoff.md` first. Do not edit
files owned by other modules. The contracts in `models.py` and `task.py` are fixed: if one must change,
describe the needed change in your report. Run at most ONE test container at a time (exit 137 = OOM:
retry once, then report). Write focused pytest tests for your modules, make them pass, and run ruff on
your files. Make decisions without asking the user. On a significant problem (a contract cannot be
satisfied, a plugin API differs from the handoff, an arm64 issue) STOP and report it precisely rather than
improvising.
