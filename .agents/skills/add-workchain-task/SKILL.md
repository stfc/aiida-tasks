---
name: add-workchain-task
description: Add a task over an AiiDA WorkChain or CalcJob to the aiida-tasks registry (a new dft.*, Hubbard or muon task, a shell-like CalcJob task), or change an existing task's inputs, pins, headlines or base class.
---

# Add a workchain task

Run every step in the `aiida-tasks-dev` container (see AGENTS.md, "Running things"). The contracts a task
must meet are in AGENTS.md, "Conventions the tasks must follow". This skill is the order of work and the
gotchas.

## 1. Read the plugin

Print the process spec and read the plugin source (`/usr/local/lib/python3.12/site-packages/<plugin>`):

```bash
podman run --rm -i -v $PWD:/app aiida-tasks-dev:latest python - <<'EOF'
from aiida.plugins import WorkflowFactory
spec = WorkflowFactory("quantumespresso.pw.relax").spec()
print({k: getattr(v, "valid_type", None) for k, v in spec.outputs.items()})
EOF
```

Read `get_builder_from_protocol`, the protocol YAML (`workflows/protocols/`) and the `define` and outline of
the workchain. Done when you can name every CalcJob namespace, every output port with its type, the keys the
protocol builder sets, and which inputs the protocol sets are not Dicts (Bool, Int, Float).

## 2. Ask the user

The plugin's workchain and protocol own the physics, so the task stays agnostic (AGENTS.md, "Tasks"). Put
the remaining choices to the user with a recommended option each, before writing code: which few inputs the
agent controls, which protocol values the task pins, the headline values (prefer a value the plugin already
outputs over one the task derives), whether `calcjobs` is an upper bound or a typical count, and the
targets. Done when each is answered.

## 3. Write the module

One module in `src/aiida_tasks/tasks/`. A task that runs `pw.x` on one structure subclasses
`qe_common.PwTask` with a `PwInputs` model and implements `process_class`, `predict` and `make_builder`
(`dft_relax.py` and `dft_bands.py` list two namespaces in `options_paths` and `pinned`). Any other task
subclasses `tasks.workchain.WorkChainTask` (see `dft_scf.py`), and also implements `validate_inputs`.

1. Declare the `Task` fields (`id`, `version`, `targets`, `input_model`, `code_roles`, `output_types`,
   `units`, `usage`, `examples`) and implement `process_class`, `predict` (report `calcjobs`) and
   `make_builder`.
2. `make_builder(inputs, ctx)` returns the unstored builder with no scheduler options. For a plugin with
   `get_builder_from_protocol` call `self.protocol_builder(process_class, ctx, code_args={role: kwarg},
   structure_arg="structure", protocol=..., overrides=..., **kwargs)` (`PwTask.pw_builder` wraps it). A
   plugin without one: assemble the builder in `make_builder`, and wrap any plugin call that takes
   overrides in `strict_overrides(self.id)`.
   - A composite workchain (relax, bands) validates every sub-builder against the code's scheduler as the
     plugin assigns it, before `build_inputs` writes the options, and the plugin's own default resources
     hold only `num_machines`. Pass the operator's options to the plugin's `options=` argument (`pw_builder`
     does); `options_paths` still applies them afterwards.
3. `options_paths = {role: (path, ...)}`: dotted builder paths of the namespace that owns a CalcJob's
   `metadata.options` (`"pw"`, `"base_relax.pw"`, `""` for the builder itself). The base writes
   `targets.metadata_options(...)` for the role at `<path>.metadata.options` and raises
   `options_path_missing` when a path does not resolve, so list every CalcJob namespace of the workchain by
   hand: some plugins ignore their own `options=` argument. Per-step values come from
   `scheduler_overrides(inputs, role)` (only `targets.OVERRIDABLE` keys) and `omp_threads(inputs, role)`.
   The base also sets the process's `clean_workdir` input from the target config when the spec has that
   port, and records `"unsupported"` when it has not (`workchain.apply_clean_workdir`). Check the port in
   step 1; a task that bypasses `WorkChainTask.build_inputs` calls the function itself.
4. `pinned = {"pw.parameters": ("CONTROL.etot_conv_thr", ...)}`: Dict inputs the built builder must set
   (`pinned_input_missing` otherwise). The key names are merged into `pins`, so they are fingerprinted; put
   the protocol and other constants in `pins`.
   - `check_pinned` reads Dict-like inputs only. A Bool, Int or Float input (for example
     `max_meta_convergence_iterations`) goes into `overrides` explicitly, with its constant in `pins`.
   - Keys that exist for some input values only (`CELL.press_conv_thr` is absent in a fixed-cell relax) are
     checked with `check_pinned` inside `make_builder` under that condition, with their key names in `pins`.
5. `headlines = {name: "output_port.key.path" | callable(node) -> value | None}`, each name with a unit in
   `units`. A callable reads outputs through a helper that returns None for a missing port, and returns
   None itself for a run without results. Give a derived headline its definition in `usage`. The base
   builds each `cite` as `"<task_id> [[aiida:<uuid>]] (pk=<pk>)"`; a task that builds its own envelope
   calls `workchain.citation(self.id, node)`. Override
   `envelope_extra(node)` for `Envelope.extra`; `classify`, `flags` and `summarise` default to finished-OK
   or failed.
6. `predict` reports `calcjobs` as an upper bound when the count cannot be known at propose time, and the
   policy limit equals that bound. When the task outputs a structure that a later step may chain, return
   it in `Prediction.structure` with `cell=None` if the cell is unknown, so the chained check still sees the
   symbols.

Done when `make_builder` output passes `process_class().spec().inputs.validate(builder._inputs(prune=True))`
for every input variant.

## 4. Wire it in

Done when each file below changed:

- `pyproject.toml`: the `aiida_tasks.tasks` entry point.
- `src/aiida_tasks/presets/policy.example.yaml`: an entry with `targets`, `default_target`, `limits`. This file
  is a template: a deployed service reads its own policy file (step 6).
- `src/aiida_tasks/presets/compute.yaml`: a `<role>@localhost` code for every code role (the conformance
  suite builds with it); `config.example.yaml` maps the role on each target the policy lists.
- `tests/test_conformance.py`: a `CASES` entry when the examples need a structure, upstream shapes, stored
  nodes or fixtures.
- `tests/test_policy.py`: the two stub registries (`test_example_policy_matches_the_tasks`,
  `test_problems_empty_when_consistent`) list every task; add a `make_task` for the new one to both.
- `tests/test_registry.py`: the ids in `test_installed_group_loads_the_in_repo_tasks`.
- `tests/test_task_<name>.py`: contract and entry point, input schema, `predict`, `validate_inputs`, the
  builder (pins, pseudos or other inputs, options at every path), and envelopes from hand-built nodes.
- Docs: `docs/handoff.md` (the task paragraph in 6.5 and the policy example), the `README.md` task list,
  and the deploy docs where they name the task.

## 5. Verify

New entry points are absent from the image until `make build`. Run the check in a throwaway container that
installs them first:

```bash
podman run --rm -v $PWD:/app aiida-tasks-dev:latest sh -c 'uv pip install --system setuptools -q \
  && uv pip install --system --no-deps --no-build-isolation -e . -q && uv pip install --system ruff -q \
  && ruff check src/aiida_tasks/tasks tests && pytest -q tests'
```

Then run `make build` so the image carries the entry points (the install above is discarded with the
container). `make openapi` is needed only when a route or wire model changed; a new task does not.

When you move code out of an existing task (a shared base, a helper), its fingerprint must stay the same,
or the version bumps. Compare HEAD with the working tree: extract HEAD with `git archive HEAD src | tar -x -C
$TMP/head`, mount `$TMP` into the container, and print `Registry().fingerprint(Registry().get(id, version))`
once plainly and once with `PYTHONPATH=/head/src`. Done when the full suite and ruff pass and the hashes of
every touched existing task match.

## 6. Roll out

Merging a task changes the repo only. A deployed service needs four more things, in this order:

1. Rebuild the runtime image, so it carries the new entry point.
2. Add the task's `task_id@version` entry to the deployed policy (copy it from `policy.example.yaml`), and
   map any new code role on each target the entry lists in the deployed config. Back the policy up first.
   A version with no entry cannot be proposed (`task_not_in_policy`).
3. Recreate the service container: it loads entry points and the policy at startup, and the daemon needs
   the new image too. Do it when no process is running.
4. Run `aiida-tasks doctor`. It reports `task <id> ready` and a passing policy check even when the policy
   has no entry for the task, so also confirm the policy file names it (`Policy.load(path).tasks`).

Done when `doctor` is green for the task on every target its policy entry lists and the policy names it.

A StepRef resolves `output` against the producing process's link labels, and AiiDA flattens a namespaced
output (`averaged_xas.all`) to `averaged_xas__all`. A task that others should chain from a namespace key
declares that flat label in `output_types` (see `exafs_ensemble.py`); a bare namespace name does not resolve
at advance. A task that runs no CalcJob (`exafs_chir.py`: a workchain over a calcfunction) has no code roles,
reports `calcjobs` 0 and sets `limits: {calcjobs: 0}` in the policy.

## Test patterns

- A result node is `orm.WorkChainNode()`, stored, then `set_process_state` and `set_exit_status`; store each
  output node, then `output.base.links.add_incoming(node, LinkType.RETURN, label)`. Stored nodes are
  immutable: build the variants you need from parameters of the helper. `TrajectoryData` needs
  `set_trajectory(...)` before `set_array`, `BandsData` needs `set_kpoints` before `set_bands`.
- Build tests use the `bare_localhost` fixture (a Computer with no `default_mpiprocs_per_machine`, as
  `compute apply` creates it). The pytest fixture Computer defaults to 1 MPI process, which makes AiiDA
  fill in resources and hides a builder that reaches validation without the operator's options. A test
  target carries both `num_machines` and `num_mpiprocs_per_machine`, as a real config does.
- Fixtures: `sssp_family` in `tests/task_fixtures.py`; the `clean_db`, `fe_family` and `pw_code` fixtures in
  `tests/test_task_dft_scf.py` are the template.
- Edit files with the edit tool: macOS `sed -i` needs a backup-suffix argument.
- No test runs `pw.x` or another engine; builds and envelopes are the whole surface.

## Reference

`protocol_builder` raises `unknown_override` when the plugin warns about an unrecognised override key (a
`UserWarning` mentioning "override", which aiida-quantumespresso 5.x emits from `_validate_override_keys`;
the plugin otherwise ignores the key). It copies the dicts and lists it passes, and the mutable defaults of
the arguments you leave out, so a plugin that mutates them cannot leak state between builds. A plugin
`ValueError` propagates for the task to translate (for example `structure_unsupported`).

A CalcJob works the same way: `script_shell.py` sets `options_paths = {"script": ("",)}` (the builder's own
`metadata.options`) and builds a `ShellJob` builder in `make_builder`. `ShellJob` only takes `Data` nodes with
a `value` or a file, so a structure goes in as an unstored `SinglefileData` (extended XYZ), not a
`StructureData`. The `script` role is whatever executable the operator registered; the registered code is
the trust boundary.
