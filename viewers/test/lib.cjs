// Shared test plumbing: static servers (strict CSP header on the app origin), a Playwright
// page with CSP/console/request collectors, and size measurements.
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');
const { chromium } = require('/opt/pw/node_modules/playwright');

const ROOT = path.resolve(__dirname, '..');
const CSP = "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self' data:; connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'self';";
const MIME = { '.html': 'text/html; charset=utf-8', '.json': 'application/json', '.js': 'text/javascript' };

function serve(port, routes, headers) {
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://x');
    for (const [prefix, dir] of routes) {
      if (url.pathname.startsWith(prefix)) {
        const file = path.join(dir, url.pathname.slice(prefix.length));
        if (file.startsWith(dir) && fs.existsSync(file) && fs.statSync(file).isFile()) {
          res.writeHead(200, { 'content-type': MIME[path.extname(file)] || 'application/octet-stream', 'cache-control': 'no-store', ...headers });
          return fs.createReadStream(file).pipe(res);
        }
      }
    }
    res.writeHead(404); res.end('not found');
  });
  return new Promise((resolve) => server.listen(port, '0.0.0.0', () => resolve(server)));
}

async function servers() {
  const app = await serve(8081, [['/__probe/', __dirname], ['/', path.join(ROOT, 'dist')]], { 'content-security-policy': CSP });
  const host = await serve(8080, [['/fixtures/', path.join(ROOT, 'fixtures')], ['/', __dirname]], {});
  return { app, host, close: () => { app.close(); host.close(); } };
}

const APP = 'http://localhost:8081/';
const HOST = 'http://localhost:8080/';

async function launch() {
  return chromium.launch({
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--enable-webgl'],
  });
}

// Opens `url` in a fresh context with collectors. Everything the page does after navigation
// is recorded: console errors, securitypolicyviolation events, requests (data:/blob: counted apart).
async function open(browser, url, { width = 1000, height = 800, colorScheme = 'light' } = {}) {
  const context = await browser.newContext({ viewport: { width, height }, colorScheme });
  await context.addInitScript(() => {
    window.__csp = [];
    document.addEventListener('securitypolicyviolation', (e) =>
      window.__csp.push(`${e.violatedDirective} blocked=${e.blockedURI} src=${e.sourceFile || ''}:${e.lineNumber || ''} sample=${(e.sample || '').slice(0, 80)}`));
    window.__errors = [];
    window.addEventListener('error', (e) => window.__errors.push(String(e.message)));
    window.addEventListener('unhandledrejection', (e) => window.__errors.push('unhandledrejection: ' + String(e.reason && e.reason.message || e.reason)));
  });
  const page = await context.newPage();
  const rec = { console: [], requests: [], failed: [], loadedAt: null };
  page.on('console', (m) => { if (['error', 'warning'].includes(m.type())) rec.console.push(`${m.type()}: ${m.text()}`.slice(0, 400)); });
  page.on('pageerror', (e) => rec.console.push('pageerror: ' + String(e.message).slice(0, 400)));
  page.on('request', (r) => rec.requests.push({ url: r.url().slice(0, 160), type: r.resourceType(), t: Date.now() }));
  page.on('requestfailed', (r) => rec.failed.push(`${r.url().slice(0, 120)} ${r.failure() && r.failure().errorText}`));
  await page.goto(url, { waitUntil: 'load' });
  rec.loadedAt = Date.now();
  return { context, page, rec };
}

// The frame running the viewer: the page itself, or the single child frame under the host page.
function appFrame(page, hosted) {
  return hosted ? page.frames().find((f) => f !== page.mainFrame()) : page.mainFrame();
}

async function collect(page, rec, docs) {
  const frames = page.frames();
  const csp = [], errors = [];
  for (const f of frames) {
    csp.push(...(await f.evaluate(() => window.__csp).catch(() => [])));
    errors.push(...(await f.evaluate(() => window.__errors).catch(() => [])));
  }
  const net = rec.requests.filter((r) => !r.url.startsWith('data:') && !r.url.startsWith('blob:'));
  const nonDoc = net.filter((r) => !docs.some((d) => r.url.startsWith(d)) && r.type !== 'document');
  const after = net.filter((r) => r.t > rec.loadedAt + 50);
  return {
    csp_violations: csp,
    page_errors: errors,
    console_errors_and_warnings: rec.console,
    requests_total: rec.requests.length,
    requests_data_or_blob: rec.requests.length - net.length,
    requests_non_document: nonDoc.map((r) => `${r.type} ${r.url}`),
    requests_after_load: after.map((r) => `${r.type} ${r.url}`),
    requests_failed: rec.failed,
  };
}

function sizes(file) {
  const buf = fs.readFileSync(file);
  return { file: path.basename(file), raw: buf.length, gzip9: zlib.gzipSync(buf, { level: 9 }).length };
}

// Evidence that the policy is enforced by this browser/server pair: a page served with the same
// header tries eval, new Function, WASM and a blob: worker from its own inline script.
async function policyProbe(browser) {
  const context = await browser.newContext();
  const page = await context.newPage();
  await page.goto(APP + '__probe/probe.html');
  await page.waitForFunction(() => window.__probe && window.__probe.wasm);
  const probe = await page.evaluate(() => window.__probe);
  await context.close();
  return probe;
}

// Capability of the test machine itself: rAF rate on a page that only clears and draws one
// triangle into a WebGL2 canvas of the same size as the viewers' 3D pane, for 3 s.
async function baseline(browser, width = 1100, height = 560) {
  const context = await browser.newContext({ viewport: { width: 1100, height: 900 } });
  const page = await context.newPage();
  await page.setContent(`<canvas id=c width=${width} height=${height}></canvas>`);
  const res = await page.evaluate(async () => {
    const gl = document.getElementById('c').getContext('webgl2', { antialias: true });
    if (!gl) return { webgl2: false };
    const renderer = gl.getParameter(gl.RENDERER);
    let n = 0, run = true;
    const t0 = performance.now();
    const loop = () => { gl.clearColor(Math.random(), 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT); n++; if (run) requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
    await new Promise((r) => setTimeout(r, 3000));
    run = false;
    return { webgl2: true, renderer, raf_per_s: +(n / ((performance.now() - t0) / 1000)).toFixed(1) };
  });
  await context.close();
  return res;
}

module.exports = { baseline, ROOT, CSP, APP, HOST, servers, launch, open, appFrame, collect, sizes, policyProbe };
