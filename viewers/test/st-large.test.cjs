// Structure page given a payload flagged too_large: a notice (and a link when the payload has a
// download_url), no 3D scene; 0 CSP violations and 0 console errors.
const fs = require('node:fs');
const path = require('node:path');
const L = require('./lib.cjs');

const OUT = (n) => path.join(__dirname, 'out', n);
const NOTICE = 'Trajectory too large to visualise here. Download it and view locally.';
const EXPECTED = (m) => /No available adapters|WebGPU is not available|both allow-scripts and allow-same-origin/.test(m);
const CASES = [
  { tag: 'no-url', fixture: 'trajectory_too_large.json', link: false },
  { tag: 'with-url', fixture: 'trajectory_too_large_link.json', link: true },
];

async function run(browser, c) {
  const url = `${L.HOST}host.html?app=${encodeURIComponent(L.APP + 'structure-trajectory.lean.html')}&fixture=${encodeURIComponent('/fixtures/' + c.fixture)}`;
  const { context, page, rec } = await L.open(browser, url, { width: 1100, height: 900 });
  const frame = L.appFrame(page, true);
  await frame.waitForFunction(() => window.__poc && (window.__poc.ready === 1 || window.__poc.error), null, { timeout: 30000 });
  await page.waitForTimeout(500);
  const out = { tag: c.tag, fixture: c.fixture };
  Object.assign(out, await frame.evaluate(() => {
    const notice = document.querySelector('.notice.warn');
    const link = notice && notice.querySelector('a');
    return {
      error: window.__poc.error || null,
      too_large: window.__poc.too_large,
      notice_text: notice ? notice.textContent : null,
      link_text: link ? link.textContent : null,
      link_href: link ? link.getAttribute('href') : null,
      canvases: document.querySelectorAll('canvas').length,
    };
  }));
  if (c.link) {
    await frame.click('.notice.warn a');
    await page.waitForTimeout(500);
    out.link_click_reached_host = await page.evaluate(() => window.__host.toolCalls.includes('ui/open-link'));
  }
  await page.screenshot({ path: OUT(`st-large-${c.tag}.png`) });
  const col = await L.collect(page, rec, [L.HOST, L.APP]);
  out.csp_violations = col.csp_violations;
  out.page_errors = col.page_errors;
  out.console_unexpected = col.console_errors_and_warnings.filter((m) => !EXPECTED(m));
  out.pass = !out.error && out.too_large === true && out.notice_text.startsWith(NOTICE) && out.canvases === 0
    && (out.link_text === 'Download') === c.link
    && out.csp_violations.length === 0 && out.page_errors.length === 0 && out.console_unexpected.length === 0
    && (!c.link || out.link_click_reached_host === true);
  await context.close();
  return out;
}

(async () => {
  const srv = await L.servers();
  const browser = await L.launch();
  const out = { viewer: 'structure-trajectory (lean)', browser: browser.version(), cases: [] };
  for (const c of CASES) out.cases.push(await run(browser, c));
  fs.writeFileSync(OUT('st-large.json'), JSON.stringify(out, null, 2));
  console.log(JSON.stringify(out, null, 2));
  await browser.close(); srv.close();
  if (!out.cases.every((c) => c.pass)) process.exit(1);
})().catch((e) => { console.error(e); process.exit(1); });
