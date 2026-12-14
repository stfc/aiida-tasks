// Spectral page with and without a DOS, and with a bands-only payload: the DOS panel is drawn
// only when the payload has a DOS; 0 CSP violations and 0 console errors in every case.
const fs = require('node:fs');
const path = require('node:path');
const L = require('./lib.cjs');

const OUT = (n) => path.join(__dirname, 'out', n);
const EXPECTED = (m) => /No available adapters|WebGPU is not available|both allow-scripts and allow-same-origin/.test(m);
const CASES = [
  { tag: 'dos', fixture: 'phonon_modes.json', dos: true, explorer: true },
  { tag: 'nodos', fixture: 'phonon_modes_nodos.json', dos: false, explorer: true },
  { tag: 'emptydos', fixture: 'phonon_modes_emptydos.json', dos: false, explorer: true },
  { tag: 'bands-only', fixture: 'bands.json', dos: false, explorer: false },
];

async function run(browser, c) {
  const url = `${L.HOST}host.html?app=${encodeURIComponent(L.APP + 'spectral-phonon.lean.html')}&fixture=${encodeURIComponent('/fixtures/' + c.fixture)}`;
  const { context, page, rec } = await L.open(browser, url, { width: 1100, height: 900 });
  const frame = L.appFrame(page, true);
  await frame.waitForFunction(() => window.__poc && (window.__poc.ready === 1 || window.__poc.error), null, { timeout: 40000 });
  await page.waitForTimeout(1000);
  const out = { tag: c.tag, fixture: c.fixture, expect_dos: c.dos };
  Object.assign(out, await frame.evaluate(() => ({
    error: window.__poc.error || null,
    view_kind: window.__poc.view_kind,
    has_dos: window.__poc.has_dos,
    headings: [...document.querySelectorAll('h2')].map((h) => h.textContent),
    bands_and_dos_panels: document.querySelectorAll('.bands-and-dos').length,
    plot_frames: document.querySelectorAll('.plot-frame').length,
    canvases: document.querySelectorAll('canvas').length,
    svg_paths: document.querySelectorAll('svg path').length,
    bands_svg_seen: window.__poc.bands_svg_seen,
  })));
  await page.screenshot({ path: OUT(`sp-nodos-${c.tag}.png`), fullPage: true });
  const col = await L.collect(page, rec, [L.HOST, L.APP]);
  out.csp_violations = col.csp_violations;
  out.page_errors = col.page_errors;
  out.console_unexpected = col.console_errors_and_warnings.filter((m) => !EXPECTED(m));
  out.requests_non_document = col.requests_non_document;
  out.pass = !out.error && out.csp_violations.length === 0 && out.page_errors.length === 0 && out.console_unexpected.length === 0
    && out.has_dos === c.dos && (c.dos === out.bands_and_dos_panels > 0)
    && (out.canvases > 0) === c.explorer;
  await context.close();
  return out;
}

(async () => {
  const srv = await L.servers();
  const browser = await L.launch();
  const out = { viewer: 'spectral-phonon (lean)', browser: browser.version(), cases: [] };
  for (const c of CASES) out.cases.push(await run(browser, c));
  fs.writeFileSync(OUT('sp-nodos.json'), JSON.stringify(out, null, 2));
  console.log(JSON.stringify(out, null, 2));
  await browser.close(); srv.close();
  if (!out.cases.every((c) => c.pass)) process.exit(1);
})().catch((e) => { console.error(e); process.exit(1); });
