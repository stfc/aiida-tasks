import { mount, tick } from 'svelte';
import 'matterviz/app.css';
import { disable_workers } from 'matterviz/workers';
import { structure_from_json } from 'matterviz/structure/parse';
import { trajectory_from_json } from 'matterviz/trajectory';
import {
  phonon_band_structure_from_modes,
  phonon_supercell,
  phonon_mode_pattern,
} from 'matterviz/spectral';
import vegaEmbed from 'vega-embed';
import { expressionInterpreter } from 'vega-interpreter';
import App from './App.svelte';
import { setView } from './state.svelte.js';
import { poc, mark, log } from '../../shared/poc.js';
import altairMulti from '../../fixtures/altair_multipanel.vl.json';
import structureFixture from '../../fixtures/structure_64.json';
import trajectoryFixture from '../../fixtures/trajectory_100.json';
import phononFixture from '../../fixtures/phonon_modes.json';
import bandsFixture from '../../fixtures/bands.json';

mark('module_loaded');

// First-draw probe: time of the first GPU draw call after data arrived (WebGL2 or WebGPU),
// so "first render" for 3D views measures a drawn frame rather than an empty <canvas>.
const noteDraw = () => {
  if (poc.marks.data !== undefined && poc.marks.first_draw === undefined) mark('first_draw');
};
const gl2 = window.WebGL2RenderingContext && window.WebGL2RenderingContext.prototype;
['drawElements', 'drawArrays', 'drawElementsInstanced', 'drawArraysInstanced', 'drawRangeElements'].forEach((name) => {
  if (!gl2 || !gl2[name]) return;
  const orig = gl2[name];
  gl2[name] = function (...args) {
    noteDraw();
    return orig.apply(this, args);
  };
});
if (window.GPUQueue) {
  const submit = window.GPUQueue.prototype.submit;
  window.GPUQueue.prototype.submit = function (...args) {
    noteDraw();
    return submit.apply(this, args);
  };
}

// Workers need worker-src (blob:), which the default CSP does not grant: parse on the main thread.
disable_workers();

const AppKit = window.AppKit;
const $ = (id) => document.getElementById(id);
const TOO_LARGE = 'Trajectory too large to visualise here. Download it and view locally.';
const DISPLAY_ONLY_PILL = 'Display only, not citable';
const FIXTURES = Object.fromEntries(
  Object.entries({
    'altair multi-panel': altairMulti,
    'structure (64 atoms)': structureFixture,
    'trajectory (100 frames)': trajectoryFixture,
    'phonon modes': phononFixture,
    'electronic bands': bandsFixture,
  }).filter(([, data]) => data),
);

mount(App, { target: $('app') });

const afterPaint = () =>
  new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));

async function waitFor(pred, timeoutMs = 8000) {
  const t0 = performance.now();
  for (;;) {
    if (pred()) return true;
    if (performance.now() - t0 > timeoutMs) return false;
    await new Promise((r) => requestAnimationFrame(r));
  }
}

function isObj(v) {
  return v !== null && typeof v === 'object' && !Array.isArray(v);
}

function hasDos(dos) {
  if (!isObj(dos)) return false;
  if (Array.isArray(dos.densities)) return dos.densities.length > 0;
  if (isObj(dos.densities)) {
    return Object.values(dos.densities).some((arr) => Array.isArray(arr) && arr.length > 0);
  }
  return false;
}

function isBands(b) {
  return isObj(b) && Array.isArray(b.bands) && Array.isArray(b.qpoints) && Array.isArray(b.branches);
}

function isVegaSpec(p) {
  return (
    isObj(p) &&
    (typeof p.$schema === 'string' ||
      Boolean(p.mark || p.layer || p.concat || p.vconcat || p.hconcat || p.facet || p.repeat))
  );
}

function isEnvelope(d) {
  return isObj(d) && d.task_id !== undefined;
}

function isNodeDescriptor(d) {
  return isObj(d) && typeof d.uuid === 'string' && typeof d.type === 'string';
}

function citeUuid(cite) {
  if (typeof cite !== 'string') return null;
  const m = /\[\[aiida:([^\]]+)\]\]/.exec(cite);
  return m ? m[1] : null;
}

function extractUuid(data, ctx) {
  if (isObj(data)) {
    const s = isObj(data.summary) ? data.summary : null;
    if (s) {
      const fromCite = citeUuid(s.cite);
      if (fromCite) return fromCite;
      if (typeof s.band_structure === 'string') return s.band_structure;
      if (typeof s.uuid === 'string') return s.uuid;
    }
    if (typeof data.uuid === 'string') return data.uuid;
    if (isObj(data.trajectory) && isObj(data.trajectory.metadata) && typeof data.trajectory.metadata.source === 'string') {
      return data.trajectory.metadata.source;
    }
    const um = isObj(data.usermeta) ? data.usermeta : (isObj(data.spec) && isObj(data.spec.usermeta) ? data.spec.usermeta : null);
    if (um && typeof um.uuid === 'string') return um.uuid;
  }
  return ctx && typeof ctx.uuid === 'string' ? ctx.uuid : null;
}

function displayOnlyNote(data) {
  if (!isObj(data)) return null;
  const info =
    (isObj(data.display_only) && data.display_only) ||
    (isObj(data.summary) && isObj(data.summary.display_only) && data.summary.display_only) ||
    (isObj(data.usermeta) && isObj(data.usermeta.display_only) && data.usermeta.display_only) ||
    (isObj(data.spec) && isObj(data.spec.usermeta) && isObj(data.spec.usermeta.display_only) && data.spec.usermeta.display_only) ||
    null;
  return info && typeof info.note === 'string' ? info.note : null;
}

let theme = null;
let vegaView = null;
let seq = 0;
let readyCount = 0;
let lastInput = {};
let currentEntry = null; // { data, ctx, kind }
let history = [];

function clearVega() {
  if (vegaView) {
    vegaView.finalize();
    vegaView = null;
  }
  poc.view = null;
  $('chart').textContent = '';
  $('chart').hidden = true;
}

function clearCard() {
  $('card').textContent = '';
  $('card').hidden = true;
}

function renderProvenance(data, ctx, isView) {
  const box = $('provenance');
  box.textContent = '';
  if (!isView) {
    box.hidden = true;
    return;
  }
  const uuid = extractUuid(data, ctx);
  if (uuid) box.appendChild(AppKit.chip(uuid, openNode));
  const note = displayOnlyNote(data) || 'Display only, not citable. Cite stored [[aiida:<uuid>]] nodes.';
  box.appendChild(AppKit.el('span', { 'class': 'pill warn', title: note, text: DISPLAY_ONLY_PILL }));
  box.hidden = false;
}

function updateBackButton() {
  $('back').hidden = history.length === 0;
}

function summarizeValue(v) {
  if (v === null || v === undefined) return String(v);
  if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') return String(v);
  if (Array.isArray(v)) return `list of ${v.length}`;
  if (isObj(v)) return `object with ${Object.keys(v).length} keys`;
  return String(v);
}

function renderJsonFallback(data, ctx) {
  const card = AppKit.el('section', { 'class': 'card' });
  const heading = (isObj(data) && typeof data.view === 'string' && data.view) || ctx.title || 'View data';
  card.appendChild(AppKit.el('h3', {}, AppKit.el('span', { text: heading })));
  if (isObj(data)) {
    const src = isObj(data.summary) ? data.summary : data;
    const keys = Object.keys(src).filter((k) => k !== 'display_only');
    if (keys.length) {
      const dl = AppKit.el('dl');
      keys.slice(0, 16).forEach((k) => {
        AppKit.row(dl, k, summarizeValue(src[k]));
      });
      card.appendChild(dl);
    }
    const note = displayOnlyNote(data);
    if (note) card.appendChild(AppKit.el('div', { 'class': 'meta', text: note }));
  }
  card.appendChild(
    AppKit.el(
      'details',
      {},
      AppKit.el('summary', { text: 'Raw JSON' }),
      AppKit.el('pre', { 'class': 'raw', text: AppKit.json(data) }),
    ),
  );
  $('card').appendChild(card);
  $('card').hidden = false;
}

function openNode(uuid) {
  if (!uuid) return;
  if (currentEntry && currentEntry.kind === 'card' && isObj(currentEntry.data) && currentEntry.data.uuid === uuid) {
    return;
  }
  AppKit.showNotices($('notices'), [], 'err');
  AppKit.call('get_result', { uuid })
    .then((data) => {
      if (currentEntry) history.push(currentEntry);
      show(data, { uuid });
    })
    .catch((e) => {
      AppKit.showNotices($('notices'), [e.message], 'err');
      AppKit.reportSizeSoon();
    });
}

function openView(name, uuid) {
  AppKit.showNotices($('notices'), [], 'err');
  AppKit.call('get_view', { uuid, name, params: {} })
    .then((data) => {
      if (currentEntry) history.push(currentEntry);
      show(data, { uuid, title: name });
    })
    .catch((e) => {
      AppKit.showNotices($('notices'), [e.message], 'err');
      AppKit.reportSizeSoon();
    });
}

$('back').addEventListener('click', () => {
  const prev = history.pop();
  if (prev) show(prev.data, prev.ctx);
});

async function show(data, ctx = {}) {
  const my = ++seq;
  delete poc.marks.first_draw;
  mark('data');
  poc.error = null;
  poc.too_large = false;
  poc.has_dos = false;
  AppKit.showStatus($('status'), '');
  AppKit.showNotices($('notices'), [], 'err');
  AppKit.showNotices($('notices'), [], 'warn');
  clearVega();
  clearCard();
  updateBackButton();

  try {
    // 1. phonon_modes -> BandsAndDos (when dos non-empty) or Bands alone, + PhononModeExplorer
    const modes = isObj(data)
      ? data.phonon_modes || (Array.isArray(data.qpoints) && Array.isArray(data.atoms) ? data : null)
      : null;
    if (modes) {
      const bands = phonon_band_structure_from_modes(modes);
      const dos = hasDos(data.dos) ? data.dos : null;
      mark('parsed');
      setView({ kind: 'phonon', bands, dos, dataset: { modes } });
      currentEntry = { data, ctx, kind: 'phonon' };
      $('title').textContent = ctx.title || 'Phonon modes';
      $('meta').textContent = `${modes.qpoints.length} q-points, ${modes.n_atoms} atoms`;
      renderProvenance(data, ctx, true);
      await tick();
      const drew = await waitFor(() => poc.marks.first_draw !== undefined);
      const bandsDrawn = await waitFor(() => document.querySelectorAll('svg path').length > 6);
      if (my !== seq) return;
      await afterPaint();
      mark('rendered');
      poc.kind = 'phonon';
      poc.view_kind = 'phonon';
      poc.has_dos = !!dos;
      poc.first_draw_seen = drew;
      poc.bands_svg_seen = bandsDrawn;
      poc.first_draw_ms = poc.marks.first_draw !== undefined ? poc.marks.first_draw - poc.marks.data : null;
      poc.parse_ms = poc.marks.parsed - poc.marks.data;
      poc.render_ms = poc.marks.rendered - poc.marks.data;
      poc.ready = ++readyCount;
      AppKit.reportSizeSoon();
      return;
    }

    // 2. band_structure -> Bands, or BandsAndDos if dos is present and non-empty
    const bs = isObj(data) ? data.band_structure || (isBands(data) ? data : null) : null;
    if (isBands(bs)) {
      const dos = hasDos(data.dos) ? data.dos : null;
      mark('parsed');
      setView({ kind: 'bands', bands: bs, dos, dataset: null });
      currentEntry = { data, ctx, kind: 'bands' };
      $('title').textContent = ctx.title || 'Band structure';
      $('meta').textContent = `${bs.qpoints.length} k-points, ${bs.nb_bands} bands`;
      renderProvenance(data, ctx, true);
      await tick();
      const bandsDrawn = await waitFor(() => document.querySelectorAll('svg path').length > 6);
      if (my !== seq) return;
      await afterPaint();
      mark('rendered');
      poc.kind = 'bands';
      poc.view_kind = 'bands';
      poc.has_dos = !!dos;
      poc.first_draw_seen = null;
      poc.bands_svg_seen = bandsDrawn;
      poc.first_draw_ms = null;
      poc.parse_ms = poc.marks.parsed - poc.marks.data;
      poc.render_ms = poc.marks.rendered - poc.marks.data;
      poc.ready = ++readyCount;
      AppKit.reportSizeSoon();
      return;
    }

    // 3a. too_large trajectory -> notice + optional Download link via ui/open-link, no 3D scene
    if (isObj(data) && data.too_large === true) {
      setView({ kind: null });
      currentEntry = { data, ctx, kind: 'too_large' };
      $('title').textContent = ctx.title || 'Trajectory';
      const s = isObj(data.summary) ? data.summary : null;
      $('meta').textContent = s && s.n_frames ? `${s.n_frames} frames` : '';
      renderProvenance(data, ctx, true);
      AppKit.showNotices($('notices'), [data.notice || TOO_LARGE], 'warn');
      const box = $('notices').querySelector('.notice.warn');
      if (box && data.download_url) {
        const link = AppKit.el('a', { href: data.download_url, text: 'Download', 'class': 'download' });
        link.addEventListener('click', (ev) => {
          ev.preventDefault();
          AppKit.openLink(data.download_url).catch(() => {
            AppKit.showStatus($('status'), 'The host did not open the link: ' + data.download_url);
          });
        });
        box.appendChild(document.createTextNode(' '));
        box.appendChild(link);
      }
      if (isNodeDescriptor(data)) {
        $('card').appendChild(AppKit.nodeCard(data, { onOpen: openNode, onView: openView }));
        $('card').hidden = false;
      }
      await afterPaint();
      mark('rendered');
      poc.kind = 'too_large';
      poc.view_kind = 'too_large';
      poc.too_large = true;
      poc.render_ms = poc.marks.rendered - poc.marks.data;
      poc.ready = ++readyCount;
      AppKit.reportSizeSoon();
      return;
    }

    // 3b. trajectory -> compact header + matterviz Trajectory
    if (Array.isArray(data) || (isObj(data) && (data.trajectory || Array.isArray(data.frames)))) {
      const run = trajectory_from_json(isObj(data) && data.trajectory ? data.trajectory : data);
      mark('parsed');
      setView({ kind: 'trajectory', run });
      currentEntry = { data, ctx, kind: 'trajectory' };
      const formula = isObj(data) && isObj(data.summary) && data.summary.formula;
      $('title').textContent = ctx.title || (formula ? `${formula} trajectory` : 'Trajectory');
      $('meta').textContent = `${run.frame_count} frames`;
      renderProvenance(data, ctx, true);
      await tick();
      const ok = await waitFor(() => poc.marks.first_draw !== undefined);
      if (my !== seq) return;
      await afterPaint();
      mark('rendered');
      poc.kind = 'trajectory';
      poc.view_kind = 'trajectory';
      poc.first_draw_seen = ok;
      poc.first_draw_ms = poc.marks.first_draw !== undefined ? poc.marks.first_draw - poc.marks.data : null;
      poc.parse_ms = poc.marks.parsed - poc.marks.data;
      poc.render_ms = poc.marks.rendered - poc.marks.data;
      poc.ready = ++readyCount;
      AppKit.reportSizeSoon();
      return;
    }

    // 4. structure -> compact header + matterviz Structure
    if (isObj(data) && (data.structure || Array.isArray(data.sites))) {
      const structure = structure_from_json(data.structure || data);
      mark('parsed');
      setView({ kind: 'structure', structure });
      currentEntry = { data, ctx, kind: 'structure' };
      const formula = isObj(data.summary) && data.summary.formula;
      $('title').textContent = ctx.title || (formula ? `${formula} structure` : 'Structure');
      $('meta').textContent = `${structure.sites.length} sites`;
      renderProvenance(data, ctx, true);
      await tick();
      const ok = await waitFor(() => poc.marks.first_draw !== undefined);
      if (my !== seq) return;
      await afterPaint();
      mark('rendered');
      poc.kind = 'structure';
      poc.view_kind = 'structure';
      poc.first_draw_seen = ok;
      poc.first_draw_ms = poc.marks.first_draw !== undefined ? poc.marks.first_draw - poc.marks.data : null;
      poc.parse_ms = poc.marks.parsed - poc.marks.data;
      poc.render_ms = poc.marks.rendered - poc.marks.data;
      poc.ready = ++readyCount;
      AppKit.reportSizeSoon();
      return;
    }

    // 5. Vega-Lite spec -> vega-embed with ast: true, actions: false
    const vegaSpec = isObj(data) && isVegaSpec(data.spec) ? data.spec : isVegaSpec(data) ? data : null;
    if (vegaSpec) {
      setView({ kind: null });
      currentEntry = { data, ctx, kind: 'vega' };
      const um = isObj(vegaSpec.usermeta) ? vegaSpec.usermeta : {};
      $('title').textContent = ctx.title || (um.view ? `Plot: ${um.view}` : 'Plot');
      $('meta').textContent = um.view ? `view: ${um.view}` : '';
      renderProvenance(data, ctx, true);
      $('chart').hidden = false;
      const res = await vegaEmbed('#chart', vegaSpec, {
        ast: true,
        expr: expressionInterpreter,
        actions: false,
        renderer: 'svg',
        theme: theme === 'dark' ? 'dark' : undefined,
      });
      if (my !== seq) {
        res.finalize();
        return;
      }
      vegaView = res.view;
      poc.view = vegaView;
      mark('embedded');
      await afterPaint();
      mark('rendered');
      poc.kind = 'vega';
      poc.view_kind = 'vega';
      poc.render_ms = poc.marks.rendered - poc.marks.data;
      poc.ready = ++readyCount;
      AppKit.reportSizeSoon();
      return;
    }

    // 6. Envelope or NodeDescriptor -> AppKit.nodeCard with onOpen and onView
    if (isEnvelope(data) || isNodeDescriptor(data)) {
      setView({ kind: null });
      currentEntry = { data, ctx, kind: 'card' };
      const title = isEnvelope(data)
        ? `${data.task_id} v${data.task_version}`
        : data.type || 'Node';
      $('title').textContent = title;
      $('meta').textContent = data.uuid ? AppKit.shortId(data.uuid) : '';
      renderProvenance(data, ctx, false);
      $('card').appendChild(AppKit.nodeCard(data, { onOpen: openNode, onView: openView }));
      $('card').hidden = false;
      await afterPaint();
      mark('rendered');
      poc.kind = isEnvelope(data) ? 'envelope' : 'node';
      poc.view_kind = poc.kind;
      poc.render_ms = poc.marks.rendered - poc.marks.data;
      poc.ready = ++readyCount;
      AppKit.reportSizeSoon();
      return;
    }

    // 7. Anything else JSON -> display-only summary + collapsible JSON (no error notice)
    setView({ kind: null });
    currentEntry = { data, ctx, kind: 'json' };
    $('title').textContent = ctx.title || (isObj(data) && typeof data.view === 'string' ? data.view : 'Result view');
    $('meta').textContent = '';
    renderProvenance(data, ctx, true);
    renderJsonFallback(data, ctx);
    await afterPaint();
    mark('rendered');
    poc.kind = 'json';
    poc.view_kind = 'json';
    poc.render_ms = poc.marks.rendered - poc.marks.data;
    poc.ready = ++readyCount;
    AppKit.reportSizeSoon();
  } catch (e) {
    log('error ' + e.message);
    poc.error = e.message;
    AppKit.showNotices($('notices'), [e.message], 'err');
    AppKit.reportSizeSoon();
  }
}

// Independent handle for the Bloch-phase oracle test.
poc.pattern = (modes, selection, scaling) => {
  const sc = phonon_supercell(modes, scaling);
  const pattern = phonon_mode_pattern(sc, modes, selection);
  return {
    scaling: sc.scaling,
    n_atoms: sc.n_atoms,
    atom_idx: Array.from(sc.atom_idx),
    cell_position: Array.from(sc.cell_position),
    displacements: Array.from(pattern.displacements),
    frequency: pattern.frequency,
    q_position: pattern.q_position,
    is_commensurate: pattern.is_commensurate,
    lattice: modes.lattice,
    atoms: modes.atoms,
  };
};

AppKit.init('result-viewer', {
  onToolInput: (a) => {
    lastInput = isObj(a) ? a : {};
    if (lastInput.title || lastInput.name) $('title').textContent = lastInput.title || lastInput.name;
    if (typeof lastInput.uuid === 'string') $('meta').textContent = AppKit.shortId(lastInput.uuid);
  },
  onToolResult: (r) => {
    if (r.error) {
      AppKit.showNotices($('notices'), r.error.map(AppKit.issueText), 'err');
      AppKit.showStatus($('status'), 'The result could not be loaded.');
      return;
    }
    history = [];
    show(r.data, { uuid: lastInput.uuid, title: lastInput.title || lastInput.name });
  },
  onTheme: (t) => {
    theme = t;
    if (currentEntry && currentEntry.kind === 'vega') {
      show(currentEntry.data, currentEntry.ctx);
    }
  },
  onCancelled: () => AppKit.showStatus($('status'), 'The tool call was cancelled.'),
  onError: (t) => AppKit.showStatus($('status'), t),
  onStandalone: () => {
    if (!Object.keys(FIXTURES).length) {
      AppKit.showStatus(
        $('status'),
        'Open this page through an MCP Apps host (it needs the host to send a result or view).',
      );
      return;
    }
    const box = $('fixtures');
    box.hidden = false;
    Object.entries(FIXTURES).forEach(([name, data]) => {
      const b = AppKit.el('button', { type: 'button', text: name });
      b.addEventListener('click', () => {
        history = [];
        show(data, { title: name });
      });
      box.appendChild(b);
    });
    const first = Object.entries(FIXTURES)[0];
    show(first[1], { title: first[0] });
  },
});
