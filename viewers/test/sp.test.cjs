// PoC 3 test: matterviz BandsAndDos + PhononModeExplorer single-file viewer under the strict CSP.
const fs = require('node:fs');
const path = require('node:path');
const L = require('./lib.cjs');

const OUT = (n) => path.join(__dirname, 'out', n);
const FIXTURE = JSON.parse(fs.readFileSync(path.join(L.ROOT, 'fixtures', 'phonon_modes.json'), 'utf8'));
const MODES = FIXTURE.phonon_modes;
// q = (1/3, 0, 1/3) on GAMMA-X (index 20 of 31): commensurate with a 3x3x3 supercell
const NON_GAMMA = { qpoint_idx: 20, mode_idx: 3 };

async function mainThread(page, fn) {
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Performance.enable');
  const get = async () => Object.fromEntries((await cdp.send('Performance.getMetrics')).metrics.map((m) => [m.name, m.value]));
  const a = await get();
  const result = await fn();
  const b = await get();
  await cdp.detach();
  const d = (k) => +(b[k] - a[k]).toFixed(2);
  return { ...result, main_thread_s: { task: d('TaskDuration'), script: d('ScriptDuration') } };
}

// Animation frames of the explorer's Trajectory: counts distinct step changes (polled each rAF).
async function animate(frame, fps, ms) {
  return frame.evaluate(async ({ fps, ms }) => {
    const poc = window.__poc;
    poc.controller.pause();
    poc.set_fps(fps);
    await new Promise((r) => setTimeout(r, 300));
    let raf = 0, changes = 0, last = poc.controller.state().current_step_idx, running = true;
    const tick = () => {
      raf++;
      const idx = poc.controller.state().current_step_idx;
      if (idx !== last) { changes++; last = idx; }
      if (running) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
    const t0 = performance.now();
    poc.controller.play();
    await new Promise((r) => setTimeout(r, ms));
    const secs = (performance.now() - t0) / 1000;
    poc.controller.pause();
    running = false;
    return { configured_fps: fps, seconds: +secs.toFixed(2), step_changes: changes, steps_per_s: +(changes / secs).toFixed(1), raf_per_s: +(raf / secs).toFixed(1) };
  }, { fps, ms });
}

async function exercise(frame, page, tag, { full = true } = {}) {
  const res = {};
  const num = async (k) => +(await frame.evaluate((k) => window.__poc[k], k)).toFixed(1);
  res.render_ms = await num('render_ms');
  res.first_draw_ms = await num('first_draw_ms');
  res.parse_ms = await num('parse_ms');
  res.first_draw_seen = await frame.evaluate(() => window.__poc.first_draw_seen);
  res.bands_svg_seen = await frame.evaluate(() => window.__poc.bands_svg_seen);
  res.error = await frame.evaluate(() => window.__poc.error || null);
  res.canvas_count = await frame.evaluate(() => document.querySelectorAll('canvas').length);
  res.svg_paths = await frame.evaluate(() => document.querySelectorAll('svg path').length);
  res.q_count = MODES.qpoints.length;
  await page.waitForTimeout(800);
  await page.screenshot({ path: OUT(`sp-${tag}-default.png`), fullPage: true });
  if (!full) return res;

  res.default_selection = await frame.evaluate(() => window.__poc.get_selection());
  await frame.evaluate((sel) => window.__poc.set_selection(sel), NON_GAMMA);
  await page.waitForTimeout(1200);
  res.selection_after_set = await frame.evaluate(() => window.__poc.get_selection());
  res.q_position = MODES.qpoints[NON_GAMMA.qpoint_idx].q_position;
  res.frequency_thz = MODES.qpoints[NON_GAMMA.qpoint_idx].modes[NON_GAMMA.mode_idx].frequency;
  res.eigvec_has_complex = MODES.qpoints[NON_GAMMA.qpoint_idx].modes[NON_GAMMA.mode_idx].eigenvector.flat().some((c) => Math.abs(c[1]) > 1e-3);
  const a = await page.screenshot();
  await page.waitForTimeout(250);
  const b = await page.screenshot({ path: OUT(`sp-${tag}-nongamma.png`), fullPage: true });
  res.animation_changes_pixels = !a.equals(b);
  res.supercell_in_use = await frame.evaluate(() => 'set via App.svelte: [3,3,3]');

  // Bloch-phase handle: the pattern matterviz builds for this mode in a 3x3x3 supercell
  const pattern = await frame.evaluate(({ modes, sel }) => window.__poc.pattern(modes, sel, [3, 3, 3]), { modes: MODES, sel: NON_GAMMA });
  fs.writeFileSync(OUT(`phonon_pattern_${tag}.json`), JSON.stringify(pattern));
  res.pattern = { n_sites: pattern.atom_idx.length, is_commensurate: pattern.is_commensurate, q: pattern.q_position };

  // click the dispersion: does the selection follow? (linked clicker)
  const before = await frame.evaluate(() => window.__poc.get_selection());
  const target = await frame.evaluate(() => {
    const svg = [...document.querySelectorAll('.plot-frame svg')].find((el) => el.querySelectorAll('circle').length > 100);
    if (!svg) return null;
    const circles = svg.querySelectorAll('circle');
    const r = circles[Math.floor(circles.length * 0.43)].getBoundingClientRect();
    return { x: r.x + r.width / 2, y: r.y + r.height / 2, n_circles: circles.length };
  });
  res.click_target = target;
  if (target) {
    await page.mouse.move(target.x, target.y);
    await page.mouse.click(target.x, target.y);
    await page.waitForTimeout(1000);
  }
  res.selection_before_click = before;
  res.selection_after_click = await frame.evaluate(() => window.__poc.get_selection());

  // restore the non-gamma selection, then measure animation rate
  await frame.evaluate((sel) => window.__poc.set_selection(sel), NON_GAMMA);
  await page.waitForTimeout(1000);
  res.animation = [];
  for (const fps of [24, 60]) res.animation.push(await mainThread(page, () => animate(frame, fps, 4000)));
  // how the rate scales with the number of displayed sites (software-GL cost check)
  res.animation_by_supercell = [];
  for (const sc of [[1, 1, 1], [2, 2, 2], [3, 3, 3]]) {
    await frame.evaluate((v) => window.__poc.set_supercell(v), sc);
    await page.waitForTimeout(1500);
    const r = await mainThread(page, () => animate(frame, 60, 3000));
    res.animation_by_supercell.push({ supercell: sc.join('x'), ...r });
  }
  // does the Brillouin-zone inset (a second WebGL canvas) account for the frame cost?
  await frame.evaluate(() => window.__poc.set_bz_inset(false));
  await page.waitForTimeout(1500);
  res.animation_without_bz_inset = await mainThread(page, () => animate(frame, 60, 3000));
  res.canvas_count_without_bz_inset = await frame.evaluate(() => document.querySelectorAll('canvas').length);
  await frame.evaluate(() => window.__poc.set_bz_inset(true));
  return res;
}

async function standalone(browser) {
  const { context, page, rec } = await L.open(browser, L.APP + 'spectral-phonon.html', { width: 1100, height: 900 });
  const frame = page.mainFrame();
  await frame.waitForFunction(() => window.__poc && (window.__poc.ready === 1 || window.__poc.error), null, { timeout: 40000 });
  const out = { mode: 'standalone', ...(await exercise(frame, page, 'sa')) };
  out.collected = await L.collect(page, rec, [L.APP]);
  await context.close();
  return out;
}

async function hosted(browser, file, sandbox, tag, full) {
  const url = `${L.HOST}host.html?app=${encodeURIComponent(L.APP + file)}&fixture=${encodeURIComponent('/fixtures/phonon_modes.json')}&sandbox=${encodeURIComponent(sandbox)}`;
  const { context, page, rec } = await L.open(browser, url, { width: 1100, height: 900 });
  const frame = L.appFrame(page, true);
  await frame.waitForFunction(() => window.__poc && (window.__poc.ready === 1 || window.__poc.error), null, { timeout: 40000 });
  const out = { mode: 'hosted', sandbox };
  out.frame_origin = await frame.evaluate(() => `${location.origin} / window.origin=${window.origin}`);
  const t = await frame.evaluate(() => ({ origin: window.__poc.time_origin, rendered: window.__poc.marks.rendered }));
  const h = await page.evaluate(() => ({ origin: window.__host.timeOrigin, sent: window.__host.sentAt }));
  out.host_to_render_ms = +((t.origin + t.rendered) - (h.origin + h.sent)).toFixed(1);
  Object.assign(out, await exercise(frame, page, tag, { full }));
  out.collected = await L.collect(page, rec, [L.HOST, L.APP]);
  await context.close();
  return out;
}

(async () => {
  const srv = await L.servers();
  const browser = await L.launch();
  const out = { viewer: 'spectral-phonon', browser: browser.version(), sizes: {} };
  for (const f of ['spectral-phonon.html', 'spectral-phonon.lean.html']) out.sizes[f] = L.sizes(path.join(L.ROOT, 'dist', f));
  out.standalone = await standalone(browser);
  out.hosted = [];
  const lean = 'spectral-phonon.lean.html';
  out.hosted.push(await hosted(browser, lean, 'allow-scripts allow-same-origin', 'lean', true));
  out.hosted.push(await hosted(browser, lean, 'allow-scripts', 'lean-opaque', false));
  out.policy = await L.policyProbe(browser);
  out.baseline_webgl2 = await L.baseline(browser);
  fs.writeFileSync(OUT(`sp${process.env.RUN_TAG || ''}.json`), JSON.stringify(out, null, 2));
  console.log(JSON.stringify(out, null, 2));
  await browser.close(); srv.close();
})().catch((e) => { console.error(e); process.exit(1); });
