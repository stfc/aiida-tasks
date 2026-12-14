// PoC 1 test: plot viewer (Vega-Lite via vega-embed, ast:true) under the strict CSP.
const fs = require('node:fs');
const path = require('node:path');
const L = require('./lib.cjs');

const FIXTURES = [
  ['altair_multipanel.vl.json', 'altair multi-panel'],
  ['exafs_chik.vl.json', 'exafs chi(k)'],
  ['exafs_sites.vl.json', 'exafs sites'],
];

const svgStats = () => {
  const svg = document.querySelector('#chart svg');
  return {
    svg_count: document.querySelectorAll('#chart svg').length,
    line_paths: document.querySelectorAll('#chart g.mark-line path').length,
    area_paths: document.querySelectorAll('#chart g.mark-area path').length,
    symbols: document.querySelectorAll('#chart g.mark-symbol path').length,
    text_nodes: document.querySelectorAll('#chart svg text').length,
    svg_width: svg ? svg.getBoundingClientRect().width : 0,
  };
};

async function standalone(browser) {
  const res = { fixtures: {} };
  const { context, page, rec } = await L.open(browser, L.APP + 'plot.html');
  let expected = 1;
  for (const [i, [file, label]] of FIXTURES.entries()) {
    if (i > 0) { await page.click(`#fixtures button:text-is("${label}")`); expected++; }
    await page.waitForFunction((n) => window.__poc.ready >= n, expected);
    const stats = await page.evaluate(svgStats);
    const render_ms = await page.evaluate(() => window.__poc.render_ms);
    await page.screenshot({ path: path.join(__dirname, 'out', `plot-standalone-${i}.png`), fullPage: true });
    res.fixtures[label] = { render_ms: +render_ms.toFixed(1), ...stats };
  }
  // brush on the altair spec: real mouse drag on the overview strip
  await page.click('#fixtures button:text-is("altair multi-panel")'); expected++;
  await page.waitForFunction((n) => window.__poc.ready >= n, expected);
  const before = await page.evaluate(() => document.querySelector('#chart g.concat_0_layer_0_marks path').getAttribute('d'));
  const box = await page.locator('#chart g.mark-area path').first().boundingBox();
  await page.mouse.move(box.x + box.width * 0.2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height / 2, { steps: 8 });
  await page.mouse.up();
  await page.waitForTimeout(300);
  const after = await page.evaluate(() => ({
    brush: JSON.stringify(window.__poc.view.signal('brush')),
    d: document.querySelector('#chart g.concat_0_layer_0_marks path').getAttribute('d'),
  }));
  res.brush = { signal: after.brush, detail_path_changed: before !== after.d };
  await page.screenshot({ path: path.join(__dirname, 'out', 'plot-brush.png'), fullPage: true });
  res.collected = await L.collect(page, rec, [L.APP]);
  res.policy = await L.policyProbe(browser);
  await context.close();
  return res;
}

async function hosted(browser, file, input, theme) {
  const app = encodeURIComponent(L.APP + file);
  const url = `${L.HOST}host.html?app=${app}&fixture=${encodeURIComponent('/fixtures/' + input)}&theme=${theme}`;
  const { context, page, rec } = await L.open(browser, url, { colorScheme: theme });
  const f = L.appFrame(page, true);
  await f.waitForFunction(() => window.__poc && window.__poc.ready >= 1, null, { timeout: 20000 });
  const out = {
    fixture: input, theme,
    render_ms: +(await f.evaluate(() => window.__poc.render_ms)).toFixed(1),
    ...(await f.evaluate(svgStats)),
    data_attr_theme: await f.evaluate(() => document.documentElement.getAttribute('data-theme')),
    host_size_reports: await page.evaluate(() => window.__host.sizes.length),
  };
  await page.screenshot({ path: path.join(__dirname, 'out', `plot-hosted-${input.split('.')[0]}-${theme}.png`) });
  out.collected = await L.collect(page, rec, [L.HOST, L.APP]);
  await context.close();
  return out;
}

(async () => {
  const srv = await L.servers();
  const browser = await L.launch();
  const out = { viewer: 'plot', browser: browser.version(), sizes: {} };
  for (const f of ['plot.html', 'plot.lean.html']) out.sizes[f] = L.sizes(path.join(L.ROOT, 'dist', f));
  out.standalone = await standalone(browser);
  out.hosted = [];
  for (const [file] of FIXTURES) out.hosted.push(await hosted(browser, 'plot.lean.html', file, 'light'));
  out.hosted.push(await hosted(browser, 'plot.lean.html', FIXTURES[0][0], 'dark'));
  fs.writeFileSync(path.join(__dirname, 'out', 'plot.json'), JSON.stringify(out, null, 2));
  console.log(JSON.stringify(out, null, 2));
  await browser.close(); srv.close();
})().catch((e) => { console.error(e); process.exit(1); });
