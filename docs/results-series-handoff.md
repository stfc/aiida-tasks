# Handoff: plot-ready results series for exafs.ensemble.v1

Decided with the user in a grilling session (2026-11-05). Implement it; do not re-open the decisions.
Background: `docs/handoff.md` (platform design), `AGENTS.md` (this repo's rules and module map),
`deploy/README.md` (stack). Read those first.

## Goal

Let a user see plots of `exafs.ensemble.v1` results by reusing md-exafs's plotting code:
chat Results panel first (sanity check), a scientist-facing UI later (custom, TBD, not in scope).

## Decisions (final)

1. **Audience**: chat user sanity check first; scientist exploring second (later, out of scope).
2. **Contract**: versioned, plot-ready **data series**. Rendered artefacts are derived from it.
3. **Owner**: the **md-exafs library**. aiida-feff / aiida-tasks only call it.
4. **Averages**: plot the stored `overall_average`; also recompute it from the stored frame averages
   with md-exafs's own masked averaging (`average_chi_arrays`, see `md_exafs/spectra.py`) and attach
   a warning to the series if the two disagree beyond a tolerance (pick a defensible relative
   tolerance, document it, expose it as a parameter). md-exafs's commit 542fbaf ("recompute averages
   rather than trust the stored aggregates") is the reason for the check.
5. **v1 views**: overall chi(k) with std band and contributor counts; chi(R) magnitude/real/imag;
   per-site averages; per-frame spectra overlay (cap 20 frames, subsampled evenly; each frame:
   chi(k) and |chi(R)|). **Deferred**: top paths, sigma^2(R)/MSRD. **No derived convergence
   statistic**: aiida-feff deliberately removed one (commits 493caf3, 840f730); show raw per-frame
   spectra only.
6. **Serving**: HTTP only. `GET /results/{uuid}/series` where `uuid` is the `exafs.ensemble.v1`
   workchain (or its `archive` output) UUID; query `format=series|vega-lite` (default `series`),
   `max_points` (downsampling; hard server cap), agent or approver token. NOT an MCP tool, NOT
   inline in the envelope. The envelope gets only a small pointer, `Envelope.extra["series_url"]`
   (relative path `/results/{uuid}/series`) for finished steps that have an archive.
   goldilocks proxies it with the same ownership checks as `/api/aiida/plans/{id}`.
7. **Drawing**: the React panel renders **Vega-Lite specs produced by md-exafs's altair builders**
   (`md_exafs/viz.py`: `build_chi_chart`, `build_chir_chart`) via `vega-embed`. Altair goes into the
   service image (md-exafs lists it as a dependency; it is missing from the dev image today).
   The builders take path-oriented DataFrames: feed `site` or `frame` into the column they call
   `path`. The series stays the contract; the spec is a derived view of it.
8. **Repos**: new LOCAL md-exafs worktree (already created, see below), additive change targeted at
   md-exafs 0.3.1 (aiida-feff pins `md-exafs>=0.3.0,<0.4`). The service image is built from that
   local checkout until it is released, exactly as aiida-mlip and aiida-feff already are. Add
   "md-exafs 0.3.1 release" to the blocking-release list in `docs/handoff.md` section 16 (this is the
   one permitted edit to that file, a single added bullet; mention it in the report).

## Details to fill in (decided, unless you find a real problem)

- The series has its own `schema_version` (start at 1), the FT params used (kmin, kmax, kweight, dk,
  rmax, window), units (`k` in A^-1, `r` in A, chi dimensionless, say what kweight was applied),
  and a `warnings` list (including the stored-vs-recomputed mismatch).
- `max_points` downsampling must preserve peaks sensibly (e.g. min/max-per-bucket or LTTB; state which).
- The per-frame overlay is capped at 20 frames, evenly subsampled; record which frame indices.
- Tests: md-exafs tests use a small synthetic archive with a known chi(k) (build it with md-exafs's
  own `EnsembleWriter`, see `md_exafs/hdf5.py`); aiida-tasks tests cover the route, auth and ownership;
  Vega-Lite specs are checked structurally (valid JSON, expected encodings, data present).
- Also fix in md-exafs while there ONLY if tiny and safe: `ArchiveReader.k` is documented as
  "Trajectory frame indices" but is named `k` (do not rename; just note it in the report).

## Where things are

- md-exafs local worktree (branch `series-api` from main 39830e3), **work here**:
  `/Users/jks/coding/alc-dls-exafs-series`. The main checkout `/Users/jks/coding/alc-dls-exafs` has
  the user's uncommitted `notebooks/paths_explorer.py` edits: never touch it.
  Package dir: `md_exafs/` (flat layout), reader `md_exafs/hdf5.py` (`ArchiveReader` at ~295,
  `EnsembleWriter` ~147 writing `aggregates/overall_average`, `aggregates/site_averages/site_NNNN`,
  `aggregates/frame_averages/frame_NNNN`, `top_paths/path_NNNN`), charts `md_exafs/viz.py`, FT
  `md_exafs/spectra.py` (`xftf_arrays`, `average_chi_arrays`), marimo apps `notebooks/`.
- aiida-feff (agent-api worktree): `/Users/jks/.local/share/opencode/worktree/3f3a2b/agent-api`
  (`ExafsArchiveData` in `src/aiida_feff/data/archive.py`: `.reader()`, `.to_xas_data()`,
  `.k/.chi/.r/.chir_mag`). Read-only for this task unless a one-line accessor is unavoidable (then
  report it).
- aiida-tasks (this repo): `/Users/jks/coding/aiida-tasks`. Relevant: `adapters/http.py`, `client.py`,
  `core.py` (`get_result`), `tasks/exafs_ensemble.py` (`summarise`), `models.py` (`Envelope`),
  `deploy/Dockerfile`, `deploy/Dockerfile.service`, `deploy/docker-compose.yml` (named build
  contexts `feff`, `mlip`; add `mdexafs`), `Makefile`, `scripts/sync-to-vm.sh`, `deploy/.env*.example`.
- goldilocks worktree: `/Users/jks/orca/goldilocks-agent-aiida-tasks` (branch aiida-tasks-client).
  Backend proxy in `src/goldilocks_agent/server.py` + `tools/aiida_tasks/client.py`; frontend in
  `app/src/components/AiidaResultsPanel.tsx`, `app/src/aiidaTasks.ts`.

## Work packages (do in this order; one haiku subagent per package, you review each)

**WP1 md-exafs** (in `/Users/jks/coding/alc-dls-exafs-series`): `ArchiveReader` accessors
(overall average incl. std, n_contributors; top_paths reader may be added but is not used in v1);
new module `md_exafs/archive_series.py` with a pure
`archive_series(path, *, max_points=None, max_frames=20, rel_tol=...) -> dict` (versioned, JSON-safe:
lists, no numpy/NaN: NaN -> null) and `series_to_vega_lite(series, view=...) -> dict` wrapping
`build_chi_chart` / `build_chir_chart` (views: `chi_k`, `chi_r`, `sites`, `frames`; return a dict
per view). Export in `__init__`. CHANGELOG entry, version -> 0.3.1 only if the project convention is
to bump on feature branches (check CHANGELOG/CONTEXT.md; otherwise leave the version alone and say so).
Run md-exafs tests in a container (its own tooling: look at pyproject/CONTRIBUTING; python image +
`uv`/`pip`, nothing on the host) and add tests with a synthetic archive. Verify against the marimo
app's expectations by reading `notebooks/paths_explorer.py` (read-only) so the chart look is
consistent; do not edit notebooks.
**WP2 aiida-tasks service**: add `mdexafs` named build context + install in both Dockerfiles
(editable from `/opt/md-exafs`, installed AFTER aiida-feff so it overrides the released md-exafs; the
pip resolver must accept the local version: aiida-feff pins `<0.4`), `MDEXAFS_SRC` in `.env*.example`,
compose `additional_contexts`, Makefile, `scripts/sync-to-vm.sh` (4th -> 5th tree
`/Users/jks/coding/alc-dls-exafs-series` -> `./md-exafs`). Add `altair` explicitly to aiida-tasks
`pyproject.toml` dependencies. New core method `AiidaTasks.get_series(uuid, fmt, max_points, view)`
(runs on the AiiDA worker thread: resolve workchain -> `archive` output node -> temp file ->
`md_exafs.archive_series`; errors as structured `TaskError` (404 unknown uuid, 409 no archive,
422 bad params); enforce a hard cap on `max_points` and on payload), HTTP route
`GET /results/{uuid}/series`, `TasksClient.get_series`, envelope pointer
`Envelope.extra["series_url"]` in `ExafsEnsembleTask.summarise` when an archive output exists.
NOT an MCP tool (add a test that the MCP tool list is unchanged). Tests incl. 401/403 matrix and a
real archive built with md-exafs's writer inside the aiida_profile fixture.
**WP3 goldilocks**: backend proxy route `GET /api/aiida/plans/{plan_id}/steps/{index}/series`
(ownership-checked via the plan row, agent token, passes `format`/`max_points`/`view` through, 404
when the tool is not registered); frontend: add `vega-embed` (+ peer deps `vega`, `vega-lite`),
render the views in `AiidaResultsPanel.tsx` under finished EXAFS steps (tabs: chi(k), chi(R), sites,
frames; lazy fetch on expand; loading/error states; show the series `warnings`; PK/UUID stay
visible). Containerised node/python runs per that repo's AGENTS.md. Tests for helpers and the proxy.
**WP4 deploy + verify** (see VM rules): sync, rebuild `service` image, recreate ONLY the service, then
verify on the VM with the existing finished EXAFS workchain (find it with
`verdi process list -a`; PK 104 / UUID 13400ff6-ff50-4e42-ab91-2ae874df3f95 from an earlier run, may
not be the only one): `GET /results/<uuid>/series` and `?format=vega-lite&view=chi_k`, check
numbers against the envelope headline (`chir_first_peak_*`), check the stored-vs-recomputed warning
logic does not fire on a healthy archive, check size and latency, then goldilocks route + that the
panel bundle builds. Also render one returned Vega-Lite spec to a PNG inside a throwaway container
(vl-convert or node vega-cli) so a human can eyeball it; save it under
`/Users/jks/coding/aiida-tasks/docs/images/` and mention the path.

## Hard rules

- Everything in containers (podman on the Mac, docker on the VM). **Install nothing on the Mac.**
  Podman machine has 2GiB: one container at a time, exit 137 = retry once then report.
- **Never push to GitHub**, no PRs/issues, no tags/releases. Commits stay local.
- VM (`ssh stfccloud`): ONLY compose project `goldilocks_aiida`, files under
  `/home/ubuntu/coding/goldilocks_aiida`, images `aiida-tasks-runtime`, `aiida-tasks-janus`,
  `goldilocks-aiida-prototype`. `P="-p goldilocks_aiida -f deploy/docker-compose.yml -f deploy/docker-compose.goldilocks.yml --env-file deploy/.env"`,
  run from `/home/ubuntu/coding/goldilocks_aiida/aiida-tasks`. No sudo, no `system prune`, never touch
  other containers/volumes/ports. Never print tokens or API keys; never look for them.
- **Do not recreate the daemon, postgres or rabbitmq** unless `verdi process list -a -p1` (in the
  daemon container) shows no MD/EXAFS job waiting or running (the user may have jobs in flight).
  Use `docker compose $P build service` then `docker compose $P up -d --no-deps service` and
  `... up -d --no-deps goldilocks` for the frontend/proxy. The daemon container uses the same image
  tag but keeps running the old image until recreated: fine for this feature (series is service-side),
  but note it in the report.
- A concurrency queue exists (policy `concurrency`, default local=1). Do not submit new MD runs for
  testing; reuse existing finished results. If you must create a test archive, build a synthetic one.
- **Stop and ask the user (do not improvise)** on: connection problems, anything unexpected on the
  VM, a conflict with the decisions above, a needed change in aiida-feff beyond a trivial accessor,
  the md-exafs test suite failing for reasons unrelated to your change, or anything that would touch
  the user's main md-exafs checkout.
- Follow each repo's code style (md-exafs: ruff/mypy config in pyproject; aiida-tasks/goldilocks: see
  their AGENTS.md). Comments only where non-obvious; factual docstrings.

## Report back (final message, <= 50 lines)

Per work package: what was built (files), tests run and results, deviations from this brief, VM state
(which services were recreated, which were not), the PNG path, the exact commits made in each repo
(hashes), blockers/decisions for the user, and the updated blocking-release list (md-exafs 0.3.1 added).
