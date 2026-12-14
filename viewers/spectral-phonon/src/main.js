import { mount, tick } from 'svelte';
import 'matterviz/app.css';
import { disable_workers } from 'matterviz/workers';
import {
  phonon_band_structure_from_modes, phonon_supercell, phonon_mode_pattern,
} from 'matterviz/spectral';
import App from './App.svelte';
import { setView } from './state.svelte.js';
import { poc, mark, log } from '../../shared/poc.js';
import phononFixture from '../../fixtures/phonon_modes.json';

// First-draw probe (see structure-trajectory/src/main.js).
const noteDraw = () => { if (poc.marks.data !== undefined && poc.marks.first_draw === undefined) mark('first_draw'); };
const gl2 = window.WebGL2RenderingContext && window.WebGL2RenderingContext.prototype;
['drawElements', 'drawArrays', 'drawElementsInstanced', 'drawArraysInstanced', 'drawRangeElements'].forEach((name) => {
  if (!gl2 || !gl2[name]) return;
  const orig = gl2[name];
  gl2[name] = function (...args) { noteDraw(); return orig.apply(this, args); };
});
if (window.GPUQueue) {
  const submit = window.GPUQueue.prototype.submit;
  window.GPUQueue.prototype.submit = function (...args) { noteDraw(); return submit.apply(this, args); };
}

disable_workers();

const AppKit = window.AppKit;
const $ = (id) => document.getElementById(id);

mount(App, { target: $('app') });

const afterPaint = () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));

async function waitFor(pred, timeoutMs = 8000) {
  const t0 = performance.now();
  for (;;) {
    if (pred()) return true;
    if (performance.now() - t0 > timeoutMs) return false;
    await new Promise((r) => requestAnimationFrame(r));
  }
}

const hasDos = (dos) => !!dos && Array.isArray(dos.densities) && dos.densities.length > 0;
const isBands = (b) => !!b && Array.isArray(b.bands) && Array.isArray(b.qpoints) && Array.isArray(b.branches);

// A get_view payload: `{phonon_modes, dos?}` (bands built from the modes, the explorer too) or
// `{band_structure, dos?}` (bands only), or a bare PhononModeData or band structure. A payload
// with no DOS, or an empty one, has no DOS panel.
function normalise(data) {
  const modes = data && (data.phonon_modes || (data.qpoints && data.atoms ? data : null));
  if (modes) return { modes, bands: phonon_band_structure_from_modes(modes), dos: hasDos(data.dos) ? data.dos : null };
  const bands = data && (data.band_structure || (isBands(data) ? data : null));
  if (isBands(bands)) return { modes: null, bands, dos: hasDos(data.dos) ? data.dos : null };
  throw new Error('The result holds no phonon mode data.');
}

async function show(data) {
  delete poc.marks.first_draw;
  mark('data');
  poc.ready = 0;
  AppKit.showStatus($('status'), '');
  AppKit.showNotices($('notices'), [], 'err');
  try {
    const { modes, bands, dos } = normalise(data);
    mark('parsed');
    setView({ kind: modes ? 'phonon' : 'bands', bands, dos, dataset: modes ? { modes } : null });
    $('meta').textContent = modes
      ? `${modes.qpoints.length} q-points, ${modes.n_atoms} atoms`
      : `${bands.qpoints.length} k-points, ${bands.nb_bands} bands`;
    await tick();
    const drew = modes ? await waitFor(() => poc.marks.first_draw !== undefined) : null;
    const bandsDrawn = await waitFor(() => document.querySelectorAll('svg path').length > 6);
    await afterPaint();
    mark('rendered');
    poc.first_draw_seen = drew;
    poc.bands_svg_seen = bandsDrawn;
    poc.first_draw_ms = modes ? poc.marks.first_draw - poc.marks.data : null;
    poc.render_ms = poc.marks.rendered - poc.marks.data;
    poc.parse_ms = poc.marks.parsed - poc.marks.data;
    poc.view_kind = modes ? 'phonon' : 'bands';
    poc.has_dos = !!dos;
    poc.ready = 1;
    AppKit.reportSizeSoon();
  } catch (e) {
    log('error ' + e.message);
    poc.error = e.message;
    AppKit.showNotices($('notices'), [e.message], 'err');
  }
}

// Independent handle for the test: the displacement pattern matterviz builds for a mode in a
// supercell, so the Bloch phase can be checked against a force-constant oracle outside the page.
poc.pattern = (modes, selection, scaling) => {
  const sc = phonon_supercell(modes, scaling);
  const pattern = phonon_mode_pattern(sc, modes, selection);
  return {
    scaling: sc.scaling, n_atoms: sc.n_atoms,
    atom_idx: Array.from(sc.atom_idx), cell_position: Array.from(sc.cell_position),
    displacements: Array.from(pattern.displacements), frequency: pattern.frequency,
    q_position: pattern.q_position, is_commensurate: pattern.is_commensurate,
    lattice: modes.lattice, atoms: modes.atoms,
  };
};

AppKit.init('spectral-viewer', {
  onToolInput: (a) => { if (a && a.title) $('title').textContent = a.title; },
  onToolResult: (r) => {
    if (r.error) {
      AppKit.showNotices($('notices'), r.error.map(AppKit.issueText), 'err');
      AppKit.showStatus($('status'), 'The result could not be loaded.');
      return;
    }
    show(r.data);
  },
  onCancelled: () => AppKit.showStatus($('status'), 'The tool call was cancelled.'),
  onError: (t) => AppKit.showStatus($('status'), t),
  onStandalone: () => {
    if (!phononFixture) {
      AppKit.showStatus($('status'), 'Open this page through an MCP Apps host (it needs the host to send a result).');
      return;
    }
    show(phononFixture);
  },
});
