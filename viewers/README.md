# Viewers

Offline, single-file viewers for the MCP apps and standalone `/ui/*` pages. Everything runs in
containers: nothing is installed on the host and there is no `node_modules` here. Measured
benchmarks from the initial evaluation are in `RESULTS.md`.

Run `make viewers` from the repository root to build the gitignored lean bundles into
`src/aiida_tasks/transports/{plot_viewer,structure_viewer}.html` for local bind-mounted dev runs.
Container builds (`deploy/Dockerfile` and `deploy/Dockerfile.service`) run the same Vite build
automatically in a `node:24-bookworm-slim` build stage, so built HTML files are never committed.

| viewer | source | single-file output |
|---|---|---|
| plot (Vega-Lite) | `plot/` | `dist/plot.html` (with fixtures), `dist/plot.lean.html` (without) |
| matterviz Structure + Trajectory | `structure-trajectory/` | `dist/structure-trajectory.html`, `.lean.html` |
| matterviz Bands/DOS + Phonon Mode Explorer | `spectral-phonon/` | `dist/spectral-phonon.html`, `.lean.html` |
| unified result viewer | `result-viewer/` | `dist/result-viewer.html`, `.lean.html` |

`lean` replaces the bundled fixtures by `null`, which is what a shipped page weighs (a shipped page
gets its data from the host). Size verdicts use the lean builds; the default builds exist so that the
standalone mode renders without a host.

## Layout

- `src/aiida_tasks/transports/app_bridge.js` and `app_common.css` are the single source of truth;
  `build.sh` mounts `src/aiida_tasks/transports/` read-only into the build container so
  `shared/vite-common.mjs` inlines them along with a `<meta http-equiv="Content-Security-Policy">`
  matching `ResourceCsp()`. `shared/poc.js` sets `window.__poc` (timing marks the tests read).
- `fixtures/`: test data and the scripts that make it (`gen_plot.py` Altair + `md_exafs.series_to_vega_lite`,
  `gen_structure.mjs`, `gen_phonon.py` with phonopy, `verify_phonon.py` the Bloch-phase oracle).
- `test/`: Containerfile (Playwright + Chromium), mock host, static servers, the test scripts,
  `report.cjs`, and `out/` (JSON, screenshots).
- `package.json` versions are exact, `package-lock.json` is committed per viewer.

## Build

```sh
make viewers                                    # rebuild plot + structure-trajectory into src/
cd viewers
./build.sh plot                                 # also: structure-trajectory, spectral-phonon, result-viewer
./build.sh plot lean                            # without bundled fixtures -> dist/plot.lean.html
```

`build.sh` is the only host-side script and only calls `podman run docker.io/library/node:24-bookworm-slim`
with `viewers` mounted at `/work` and `src/aiida_tasks/transports` at `/transports`. Inside,
`container-build.sh` copies the viewer, `shared/`, the bridge/CSS, and `fixtures/` to a named volume
(`viewers-build`), runs `npm ci` there (npm cache in `viewers-npm`), runs `vite build` (Vite 8.4.0,
`vite-plugin-singlefile` 2.3.4) and copies the one HTML file to `dist/`.
First run of a viewer without a lockfile does `npm install --save-exact` and copies the lockfile back.
If a build exits 137 (OOM): `NODE_OPTIONS=--max-old-space-size=2048 ./build.sh ...` (not needed here).

`VIEWER_ANALYZE=/work/analyze.json ./build.sh structure-trajectory lean` writes rendered bytes per package.

## Fixtures

```sh
podman run --rm -v $PWD/fixtures:/fix localhost/aiida-tasks-dev:exp-compare python -W ignore /fix/gen_plot.py
podman run --rm -v $PWD/fixtures:/fix localhost/aiida-tasks-dev:exp-compare python -W ignore /fix/gen_phonon.py
podman run --rm -v $PWD/fixtures:/fix docker.io/library/node:24-bookworm-slim node /fix/gen_structure.mjs
```

(The dev image ships altair 6.3.0, md_exafs, phonopy 4.10.0.) Phonon fixture: zinc-blende 2-atom primitive
cell with a toy spring force field (no inversion centre, so the eigenvectors are complex), path
GAMMA-X-W-L-GAMMA, 94 q-points, phonopy eigenvectors at every q-point, plus a total DOS.

## Test

```sh
podman build -t viewers-test -f test/Containerfile test      # once
for t in plot st sp; do
  podman run --rm --shm-size=2g -v $PWD:/work -w /work/test viewers-test node $t.test.cjs
done
podman run --rm -v $PWD/fixtures:/fix -v $PWD/test/out:/out localhost/aiida-tasks-dev:exp-compare \
  python -W ignore /fix/verify_phonon.py /out/phonon_pattern_lean.json
podman run --rm -v $PWD:/work -w /work/test docker.io/library/node:24-bookworm-slim node report.cjs   # RESULTS.md
```

Cleanup of what the work left in Podman (not on the host): `podman volume rm viewers-npm viewers-build`,
`podman rmi viewers-test`.

## Follow-up changes (spectral and structure pages)

- Spectral page: the DOS panel is drawn only when the payload has a non-empty `dos`; otherwise `Bands`
  alone is drawn. A payload with `band_structure` (matterviz `ElectronicBandStructure`, the `bands` view)
  and no `phonon_modes` shows the bands only (no mode explorer). `fixtures/gen_bands.py` writes
  `bands.json`, `phonon_modes_nodos.json`, `phonon_modes_emptydos.json` and the too-large payloads (run it in
  the dev image with the repo mounted at `/app` and `fixtures` at `/fix`).
- Structure page: a payload with `too_large: true` shows its `notice` and, when `download_url` is set, a
  link opened through `ui/open-link`; no 3D scene is mounted.
- Tests: `test/sp-nodos.test.cjs` and `test/st-large.test.cjs` (same `podman run` as the others); their
  results are in `RESULTS.md`. The st and sp tests were re-run on the new builds (`out/*.q47.json`): 0 CSP
  violations, 0 page errors, 0 other console errors, 0 non-document requests in every session.

## Verdicts (details and all numbers: `RESULTS.md`)

Environment caveat for every timing: headless Chromium on arm64 in a VM, **no GPU**; WebGL2 is SwiftShader.
Run to run the 3D timings varied by up to 2x (ranges below come from two full runs of PoC 2 and 3).

| criterion | PoC 1 plot | PoC 2 structure + trajectory | PoC 3 bands/DOS + phonon modes |
|---|---|---|---|
| 0 CSP violations | PASS (0 in every session) | PASS (0) | PASS (0) |
| 0 network requests | PASS (0 beyond the documents) | PASS (0) | PASS (0) |
| size, lean | PASS: 874,343 B raw, 297,591 B gzip -9 (limit 1.0 MB / 300 KB; the build with fixtures is 1,027,826 / 331,822) | FAIL: 3,635,943 raw, 1,150,905 gzip (limit 2.5 MB / 750 KB) | FAIL: 3,834,500 raw, 1,222,339 gzip |
| first render | 30-78 ms | structure 185-199 ms, trajectory 267-559 ms (7 of 8 samples under 500) | FAIL: 530-1098 ms hosted (0 of 3 samples under 500); standalone 779 ms and one 5.1 s cold start |
| fps >= 24 | n/a | FAIL as measured: 13-18 steps/s with the linked plots, 16-28 for the structure pane alone, rAF 13-28/s; the page's main thread was busy under 15% of the time, a trivial WebGL2 page runs at 60/s. Not measured on a GPU. | FAIL as measured: 3.7-7.2 steps/s, same for 1x1x1 and 3x3x3, so not a function of the site count. Not measured on a GPU. |
| other | Altair brush drag works (selection signal and detail panel update) | works with `sandbox="allow-scripts"` (opaque origin) and with `allow-same-origin` | Bloch phase correct (below); clicking the dispersion moves the selection; complex eigenvectors animate |

Bloch phase oracle: the displacement pattern matterviz builds for q = (1/3, 0, 1/3), 3x3x3 supercell, satisfies
`Phi c = m w^2 c` of the supercell force constants with relative residual 1.9e-7; the same eigenvector with the
phase of the lattice vector only (the formula in doc section 6) gives 0.47.

## What `docs/viewer-options.md` got wrong or left out

1. **Size.** The doc estimates 1.8-2.5 MB for the matterviz viewers; measured 3.6-3.8 MB lean (3.5 MB of it
   minified JS). `three` is ~2.0 MB before minification: matterviz 0.10.0 renders only through three's
   `WebGPURenderer` (`scene/bind-renderer.svelte.js`), so `three/webgpu` + `three/tsl` + `three/core` ship even
   though the page runs on the WebGL2 backend. It is under the doc's 4 MB fallback trigger but 1.1-1.3 MB over the target.
2. **`disable_workers()` is not enough for one file.** It stops workers running, but `new Worker(new URL('./x-worker.js', import.meta.url))`
   in nine matterviz modules still makes the bundler emit each worker as a separate file. `shared/vite-common.mjs`
   `stripWorkers()` rewrites those constructor calls. Also alias bare `three` to
   `matterviz/dist/scene/three-compat.js` (matterviz's own convention; saves ~0.4 MB and avoids two copies of three).
   `h5wasm` and `@spglib/moyo-wasm` are aliased to stubs; `Structure` and `Trajectory` get `analyze_symmetry={false}`
   (the stub is never reached; I did not test without that prop).
3. **WebGPU/WebGL.** The doc speaks of WebGL. The 3D canvas only mounts when `'gpu' in navigator`
   (`webgpu_available()`, secure contexts only); without an adapter three falls back to WebGL2 and logs two
   console warnings (`No available adapters`, `WebGPU is not available, running under WebGL2 backend`), which the
   tests list as expected. A host page served from a non-secure origin would show no 3D (read in source, not run).
4. **Phase formula in section 6** is wrong for phonopy eigenvectors: the phase is `exp(2 pi i q.(R_l + tau_kappa))`
   (full position, which is what matterviz does, `cell_position = abc * scaling`), not `q.R_l`.
5. **Exporter details that bit during the PoC:** q-positions need >= 9 decimals (matterviz tests commensurability
   with 1e-8; 7 decimals gave "not periodic in 3x3x3"); `lattice` must be the cell whose reciprocal basis the q-points
   use (phonopy 4.10 with `primitive_matrix=None` chose its own primitive cell, which silently made the exported
   lattice inconsistent with the q-points; the generator passes `np.eye(3)` and asserts); eigenvectors must be
   normalised (matterviz checks sum |e|^2 = 1).
6. Vega-Lite: `vega-embed` with `ast: true` + `vega-interpreter` needed no `unsafe-eval`; an Altair 6.3.0 spec
   (schema v6.4.1) renders under vega-lite 6.5.0. The doc's ~830 KB estimate holds (874 KB with glue). The gzip margin
   is 2.4 KB.

## Verified in source but not run

- WebGPU path on real hardware (all runs used the WebGL2 fallback); behaviour in a real MCP Apps host (VS Code,
  Claude Desktop); several 3D viewers in one chat transcript (WebGL context limits).
- `h5wasm`-backed formats and symmetry analysis (stubbed out on purpose).
- The 15.5 MB `dist/elements/` bundle was not built or measured; only the Svelte sources were compiled.
