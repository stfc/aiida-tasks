import vegaEmbed from 'vega-embed';
import { expressionInterpreter } from 'vega-interpreter';
import { poc, mark, log } from '../../shared/poc.js';
import altairMulti from '../../fixtures/altair_multipanel.vl.json';
import exafsChik from '../../fixtures/exafs_chik.vl.json';
import exafsSites from '../../fixtures/exafs_sites.vl.json';

const AppKit = window.AppKit;
const $ = (id) => document.getElementById(id);
const FIXTURES = Object.fromEntries(Object.entries({
  'altair multi-panel': altairMulti,
  'exafs chi(k)': exafsChik,
  'exafs sites': exafsSites,
}).filter(([, spec]) => spec));

let theme = null;
let redraw = null;
let view = null;
let seq = 0;

const isObj = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);

function isVega(p) {
  return isObj(p) &&
    ((typeof p.$schema === 'string' && p.$schema.includes('vega')) ||
      Boolean(p.layer || p.vconcat || p.hconcat || p.concat || p.facet || p.repeat || p.mark));
}

// The spec itself, or a payload wrapping it as {spec} or {data: spec | {spec}}.
function findSpec(d) {
  for (const c of [d, isObj(d) && d.spec, isObj(d) && d.data, isObj(d) && isObj(d.data) && d.data.spec]) {
    if (isVega(c)) return c;
  }
  return null;
}

function displayNote(d) {
  const um = isObj(d) && (isObj(d.spec) ? d.spec.usermeta : d.usermeta);
  const info = (isObj(d) && d.display_only) || (isObj(um) && um.display_only);
  return isObj(info) && typeof info.note === 'string' ? info.note : null;
}

function showPill(d) {
  const note = displayNote(d) || 'Display only, not citable. Cite stored [[aiida:<uuid>]] nodes.';
  const box = $('provenance');
  box.textContent = '';
  box.appendChild(AppKit.el('span', { 'class': 'pill warn', title: note, text: 'Display only, not citable' }));
  box.hidden = false;
}

function summarize(v) {
  if (Array.isArray(v)) return `list of ${v.length}`;
  if (isObj(v)) return `object with ${Object.keys(v).length} keys`;
  return String(v);
}

// A get_view payload that is not a Vega-Lite spec (a plain series): keys and the raw JSON.
function showJson(d) {
  redraw = null;
  if (view) { view.finalize(); view = null; }
  const card = AppKit.el('section', { 'class': 'card' });
  $('chart').textContent = '';
  $('chart').appendChild(card);
  card.appendChild(AppKit.el('h3', { text: (isObj(d) && typeof d.view === 'string' && d.view) || 'View data' }));
  if (isObj(d)) {
    const dl = AppKit.el('dl');
    Object.keys(d).filter((k) => k !== 'display_only').slice(0, 16)
      .forEach((k) => AppKit.row(dl, k, summarize(d[k])));
    card.appendChild(dl);
  }
  card.appendChild(AppKit.el('details', {}, AppKit.el('summary', { text: 'Raw JSON' }),
    AppKit.el('pre', { 'class': 'raw', text: AppKit.json(d) })));
  showPill(d);
  poc.kind = 'json';
  poc.ready = (poc.ready || 0) + 1;
  AppKit.reportSizeSoon();
}

async function show(spec, host = $('chart')) {
  const my = ++seq;
  mark('data');
  poc.kind = 'vega';
  if (view) { view.finalize(); view = null; }
  host.textContent = '';
  AppKit.showStatus($('status'), '');
  AppKit.showNotices($('notices'), [], 'err');
  try {
    const res = await vegaEmbed(host, spec, {
      ast: true,
      expr: expressionInterpreter,
      actions: false,
      renderer: 'svg',
      theme: theme === 'dark' ? 'dark' : undefined,
    });
    if (my !== seq) { res.finalize(); return; }
    view = res.view;
    poc.view = view;
    mark('embedded');
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    mark('rendered');
    poc.render_ms = poc.marks.rendered - poc.marks.data;
    poc.ready = (poc.ready || 0) + 1;
    const um = spec.usermeta || {};
    if (!host.dataset.keepMeta) $('meta').textContent = um.view ? 'view: ' + um.view : '';
    AppKit.reportSizeSoon();
  } catch (e) {
    log('error ' + e.message);
    AppKit.showNotices($('notices'), [e.message], 'err');
  }
}

function showSpec(spec) {
  redraw = () => show(spec);
  return show(spec);
}

// ---- EXAFS format="series" payloads: Vega-Lite specs built from the series arrays.

const arr = (v) => (Array.isArray(v) ? v : []);

function isExafsSeries(d) {
  return isObj(d) && isObj(d.overall) && (arr(d.overall.k).length > 0 || arr(d.overall.r).length > 0);
}

function traces(entries, xkey, ykey) {
  const rows = [];
  entries.forEach(([label, sp]) => {
    if (!isObj(sp)) return;
    const xs = arr(sp[xkey]);
    const ys = arr(sp[ykey]);
    xs.forEach((x, i) => { if (x !== null && ys[i] !== null && ys[i] !== undefined) rows.push({ trace: label, x, y: ys[i] }); });
  });
  return rows;
}

function lineLayer(rows, xTitle, yTitle, opts = {}) {
  const many = new Set(rows.map((r) => r.trace)).size > 12;
  return {
    data: { values: rows },
    mark: { type: 'line', clip: true, strokeWidth: opts.width || 1.5, opacity: many ? 0.5 : 1 },
    encoding: {
      x: { field: 'x', type: 'quantitative', title: xTitle },
      y: { field: 'y', type: 'quantitative', title: yTitle },
      color: { field: 'trace', type: 'nominal', title: null, legend: many ? null : {} },
      tooltip: [{ field: 'trace' }, { field: 'x', title: xTitle, format: '.4g' }, { field: 'y', title: yTitle, format: '.4g' }],
    },
  };
}

function markerLayers(values, color, dash) {
  return values.filter((v) => typeof v === 'number').map((v) => ({
    data: { values: [{ x: v }] },
    mark: { type: 'rule', color, strokeDash: dash, strokeWidth: 1, opacity: 0.8 },
    encoding: { x: { field: 'x', type: 'quantitative' } },
  }));
}

function chart(title, layers) {
  const real = layers.filter(Boolean);
  return { $schema: 'https://vega.github.io/schema/vega-lite/v5.json', title, width: 520, height: 240, layer: real };
}

function extraEntries(d) {
  const out = [['overall', d.overall]];
  if (isObj(d.experiment)) out.push(['experiment', d.experiment]);
  if (isObj(d.comparison) && isObj(d.comparison.overall_adjusted)) out.push(['overall (S0²/E0 adjusted)', d.comparison.overall_adjusted]);
  return out;
}

function spectraEntries(section, key) {
  const spectra = isObj(section) ? arr(section.spectra) : [];
  return spectra.map((sp) => [`${key} ${sp[key + '_idx']}`, sp]);
}

function specChiK(d, entries, title) {
  const ft = isObj(d.ft_params) ? d.ft_params : {};
  const w = ft.kweight ?? 2;
  const rows = traces(entries, 'k', 'chi_weighted');
  const win = typeof ft.kmin === 'number' && typeof ft.kmax === 'number' ? [{
    data: { values: [{ a: ft.kmin, b: ft.kmax }] },
    mark: { type: 'rect', color: '#888', opacity: 0.12 },
    encoding: { x: { field: 'a', type: 'quantitative' }, x2: { field: 'b' } },
  }] : [];
  return chart(title, [...win, lineLayer(rows, 'k (Å⁻¹)', `k^${w}·χ(k) (Å^-${w})`)]);
}

function specChiR(d, entries, title) {
  const ft = isObj(d.ft_params) ? d.ft_params : {};
  const lim = isObj(d.ft_limits) ? d.ft_limits : {};
  const w = ft.kweight ?? 2;
  const unit = `Å^-${w + 1}`;
  const valid = markerLayers([lim.rmax_valid], '#c0392b', [4, 3]);
  const mag = chart(`${title}: |χ(R)|`, [lineLayer(traces(entries, 'r', 'chir_mag'), 'R (Å)', `|χ(R)| (${unit})`), ...valid]);
  const parts = [];
  entries.forEach(([label, sp]) => {
    if (!isObj(sp)) return;
    ['chir_re', 'chir_im'].forEach((f) => {
      const t = traces([[`${label} ${f === 'chir_re' ? 'Re' : 'Im'}`, sp]], 'r', f);
      if (t.length) parts.push(...t);
    });
  });
  if (!parts.length) return mag;
  const ri = chart(`${title}: Re / Im χ(R)`, [lineLayer(parts, 'R (Å)', `χ(R) (${unit})`, { width: 1 }), ...valid]);
  return { $schema: mag.$schema, vconcat: [mag, ri] };
}

function seriesTabs(d) {
  const tabs = [];
  const o = d.overall;
  if (arr(o.k).length) tabs.push({ id: 'chi_k', label: 'χ(k)', spec: () => specChiK(d, extraEntries(d), 'Overall χ(k)') });
  if (arr(o.r).length) tabs.push({ id: 'chi_r', label: 'χ(R)', spec: () => specChiR(d, extraEntries(d), 'Overall') });
  [['sites', 'site', 'Sites'], ['frames', 'frame', 'Frames']].forEach(([sec, key, label]) => {
    const entries = spectraEntries(d[sec], key);
    if (!entries.length) return;
    tabs.push({
      id: sec,
      label,
      spec: () => {
        const k = specChiK(d, entries, `${label}: χ(k)`);
        if (!entries.some(([, sp]) => arr(sp.r).length)) return k;
        return { $schema: k.$schema, vconcat: [k, specChiR(d, entries, label)] };
      },
    });
  });
  return tabs;
}

function requestedView(d, input) {
  const fromUrl = (u) => { try { return new URL(u, location.href).searchParams.get('view'); } catch (e) { return null; } };
  return (isObj(input) && isObj(input.params) && input.params.view) ||
    (typeof d.view_url === 'string' && fromUrl(d.view_url)) ||
    new URLSearchParams(location.search).get('view') || null;
}

function showSeries(d, input) {
  const tabs = seriesTabs(d);
  if (!tabs.length) { showJson(d); return; }
  const want = requestedView(d, input);
  let active = tabs.find((t) => t.id === want) || tabs[0];
  const root = $('chart');
  if (view) { view.finalize(); view = null; }
  root.textContent = '';
  const bar = AppKit.el('div', { 'class': 'fixtures', role: 'tablist' });
  const host = AppKit.el('div');
  host.dataset.keepMeta = '1';
  root.appendChild(bar);
  root.appendChild(host);
  root.appendChild(AppKit.el('details', {}, AppKit.el('summary', { text: 'Raw JSON' }),
    AppKit.el('pre', { 'class': 'raw', text: AppKit.json(d) })));
  const draw = () => {
    Array.from(bar.children).forEach((b) => b.setAttribute('aria-selected', String(b.dataset.id === active.id)));
    $('meta').textContent = 'view: ' + active.id;
    return show(active.spec(), host);
  };
  tabs.forEach((t) => {
    const b = AppKit.el('button', { type: 'button', role: 'tab', text: t.label });
    b.dataset.id = t.id;
    b.addEventListener('click', () => { active = t; draw(); });
    bar.appendChild(b);
  });
  redraw = draw;
  showPill(d);
  AppKit.showNotices($('notices'), arr(d.warnings).filter((w) => typeof w === 'string'), 'warn');
  draw();
}

function fixtureButtons() {
  const box = $('fixtures');
  box.hidden = false;
  Object.keys(FIXTURES).forEach((name) => {
    const b = AppKit.el('button', { type: 'button', text: name });
    b.addEventListener('click', () => showSpec(FIXTURES[name]));
    box.appendChild(b);
  });
}

let lastInput = null;

AppKit.init('plot-viewer', {
  onToolInput: (a) => {
    lastInput = a;
    $('title').textContent = (a && a.name) || 'Result view';
  },
  onToolResult: (r) => {
    if (r.error) {
      AppKit.showNotices($('notices'), r.error.map(AppKit.issueText), 'err');
      AppKit.showStatus($('status'), 'The view could not be loaded.');
      return;
    }
    AppKit.showStatus($('status'), '');
    AppKit.showNotices($('notices'), [], 'err');
    AppKit.showNotices($('notices'), [], 'warn');
    const spec = findSpec(r.data);
    if (spec) { showPill(r.data); showSpec(spec); } else if (isExafsSeries(r.data)) showSeries(r.data, lastInput);
    else showJson(r.data);
  },
  onTheme: (t) => { theme = t; if (redraw) redraw(); },
  onCancelled: () => AppKit.showStatus($('status'), 'The tool call was cancelled.'),
  onError: (t) => AppKit.showStatus($('status'), t),
  onStandalone: () => {
    if (!Object.keys(FIXTURES).length) {
      AppKit.showStatus($('status'), 'Open this page through an MCP Apps host (it needs the host to send a view).');
      return;
    }
    fixtureButtons();
    showSpec(FIXTURES['altair multi-panel']);
  },
});
