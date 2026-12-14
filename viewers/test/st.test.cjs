// PoC 2 test: matterviz Structure + Trajectory single-file viewer under the strict CSP.
const fs = require('node:fs');
const path = require('node:path');
const L = require('./lib.cjs');

const OUT = (n) => path.join(__dirname, 'out', n);

// Counts animation frames and trajectory steps over `ms` while the trajectory plays at `fps`.
async function playback(frame, fps, ms) {
  return frame.evaluate(async ({ fps, ms }) => {
    const poc = window.__poc;
    poc.controller.pause();
    poc.set_fps(fps);
    await new Promise((r) => setTimeout(r, 300));
    let raf = 0, running = true;
    const tick = () => { raf++; if (running) requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
    const s0 = poc.steps;
    const t0 = performance.now();
    poc.controller.play();
    await new Promise((r) => setTimeout(r, ms));
    const secs = (performance.now() - t0) / 1000;
    const steps = poc.steps - s0;
    poc.controller.pause();
    running = false;
    return { configured_fps: fps, seconds: +secs.toFixed(2), steps, steps_per_s: +(steps / secs).toFixed(1), raf_per_s: +(raf / secs).toFixed(1), step_idx: poc.controller.state().current_step_idx };
  }, { fps, ms });
}

// Main-thread time spent (CDP Performance metrics, summed over all frames of the page) during `fn`.
async function mainThread(page, fn) {
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Performance.enable');
  const get = async () => Object.fromEntries((await cdp.send('Performance.getMetrics')).metrics.map((m) => [m.name, m.value]));
  const a = await get();
  const result = await fn();
  const b = await get();
  const d = (k) => +((b[k] - a[k])).toFixed(2);
  await cdp.detach();
  return { ...result, main_thread_s: { task: d('TaskDuration'), script: d('ScriptDuration'), layout: d('LayoutDuration'), style: d('RecalcStyleDuration') } };
}

async function exercise(frame, page, kind, tag) {
  const res = {};
  res.render_ms = +(await frame.evaluate(() => window.__poc.render_ms)).toFixed(1);
  res.first_draw_ms = +(await frame.evaluate(() => window.__poc.first_draw_ms)).toFixed(1);
  res.first_draw_seen = await frame.evaluate(() => window.__poc.first_draw_seen);
  res.parse_ms = +(await frame.evaluate(() => window.__poc.parse_ms)).toFixed(1);
  res.canvas_count = await frame.evaluate(() => document.querySelectorAll('canvas').length);
  res.svg_plots = await frame.evaluate(() => document.querySelectorAll('svg path').length);
  res.error = await frame.evaluate(() => window.__poc.error || null);
  await page.waitForTimeout(800);
  const shot1 = await page.screenshot({ path: OUT(`st-${tag}-${kind}.png`) });
  res.screenshot_bytes = shot1.length;
  if (kind === 'trajectory') {
    await frame.evaluate(() => window.__poc.controller.set_step(0));
    await page.waitForTimeout(600);
    const a = await page.screenshot();
    await frame.evaluate(() => window.__poc.controller.set_step(60));
    await page.waitForTimeout(800);
    const b = await page.screenshot({ path: OUT(`st-${tag}-${kind}-step60.png`) });
    res.frames_differ = !a.equals(b);
    res.state_after_seek = await frame.evaluate(() => window.__poc.controller.state());
    res.playback = [];
    for (const fps of [30, 60]) res.playback.push(await mainThread(page, () => playback(frame, fps, 4000)));
    await frame.evaluate(() => window.__poc.set_display_mode('structure'));
    await page.waitForTimeout(800);
    res.playback_structure_only = await mainThread(page, () => playback(frame, 60, 4000));
    await page.screenshot({ path: OUT(`st-${tag}-${kind}-structure-only.png`) });
    await frame.evaluate(() => window.__poc.set_display_mode('auto'));
  }
  return res;
}

async function standalone(browser, file, tag) {
  const { context, page, rec } = await L.open(browser, L.APP + file, { width: 1100, height: 900 });
  const frame = page.mainFrame();
  const out = { mode: 'standalone', file };
  await frame.waitForFunction(() => window.__poc && window.__poc.ready === 1, null, { timeout: 30000 });
  out.structure = await exercise(frame, page, 'structure', `${tag}-sa`);
  await page.click('#fixtures button:text-is("trajectory (100 frames)")');
  await frame.waitForFunction(() => window.__poc.kind === 'trajectory' && window.__poc.ready === 1, null, { timeout: 30000 });
  out.trajectory = await exercise(frame, page, 'trajectory', `${tag}-sa`);
  out.collected = await L.collect(page, rec, [L.APP]);
  await context.close();
  return out;
}

async function hosted(browser, file, fixture, kind, sandbox, tag, width = 1100) {
  const url = `${L.HOST}host.html?app=${encodeURIComponent(L.APP + file)}&fixture=${encodeURIComponent('/fixtures/' + fixture)}&sandbox=${encodeURIComponent(sandbox)}`;
  const { context, page, rec } = await L.open(browser, url, { width, height: 900 });
  const frame = L.appFrame(page, true);
  const out = { mode: 'hosted', sandbox, fixture, viewport_width: width };
  out.frame_origin = await frame.evaluate(() => `${location.origin} / window.origin=${window.origin}`);
  await frame.waitForFunction(() => window.__poc && (window.__poc.ready === 1 || window.__poc.error), null, { timeout: 30000 });
    const t = await frame.evaluate(() => ({ origin: window.__poc.time_origin, rendered: window.__poc.marks.rendered }));
  const h = await page.evaluate(() => ({ origin: window.__host.timeOrigin, sent: window.__host.sentAt }));
  out.host_to_render_ms = +((t.origin + t.rendered) - (h.origin + h.sent)).toFixed(1);
  Object.assign(out, await exercise(frame, page, kind, tag));
  out.collected = await L.collect(page, rec, [L.HOST, L.APP]);
  await context.close();
  return out;
}

(async () => {
  const srv = await L.servers();
  const browser = await L.launch();
  const out = { viewer: 'structure-trajectory', browser: browser.version(), sizes: {} };
  for (const f of ['structure-trajectory.html', 'structure-trajectory.lean.html']) out.sizes[f] = L.sizes(path.join(L.ROOT, 'dist', f));
  out.standalone = await standalone(browser, 'structure-trajectory.html', 'full');
  out.hosted = [];
  const lean = 'structure-trajectory.lean.html';
  out.hosted.push(await hosted(browser, lean, 'structure_64.json', 'structure', 'allow-scripts allow-same-origin', 'lean'));
  out.hosted.push(await hosted(browser, lean, 'trajectory_100.json', 'trajectory', 'allow-scripts allow-same-origin', 'lean'));
  out.hosted.push(await hosted(browser, lean, 'trajectory_100.json', 'trajectory', 'allow-scripts', 'lean-opaque'));
  out.hosted.push(await hosted(browser, lean, 'trajectory_100.json', 'trajectory', 'allow-scripts allow-same-origin', 'lean-720', 720));
  out.policy = await L.policyProbe(browser);
  out.baseline_webgl2 = await L.baseline(browser);
  fs.writeFileSync(OUT(`st${process.env.RUN_TAG || ''}.json`), JSON.stringify(out, null, 2));
  console.log(JSON.stringify(out, null, 2));
  await browser.close(); srv.close();
})().catch((e) => { console.error(e); process.exit(1); });
