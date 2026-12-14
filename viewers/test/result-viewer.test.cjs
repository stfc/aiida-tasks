// Unified result-viewer test: verifies all 7 dispatcher branches, too_large notice (with and
// without download_url), in-place view switching from nodeCard views buttons, provenance chips
// and display-only pills, Bloch-phase pattern extraction, cold parse + first-render latency,
// 0 CSP violations, 0 unexpected console errors, and 0 non-document network requests.
const fs = require('node:fs');
const path = require('node:path');
const L = require('./lib.cjs');

const OUT = (n) => path.join(__dirname, 'out', n);
const EXPECTED = (m) =>
  /No available adapters|WebGPU is not available|both allow-scripts and allow-same-origin/.test(m);
const NOTICE = 'Trajectory too large to visualise here. Download it and view locally.';
const TEST_UUID = '11111111-2222-3333-4444-555555555555';
const OUTPUT_UUID = 'aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee';
const NON_GAMMA = { qpoint_idx: 20, mode_idx: 3 };

const PHONON_FIXTURE = JSON.parse(
  fs.readFileSync(path.join(L.ROOT, 'fixtures', 'phonon_modes.json'), 'utf8'),
);
const BANDS_FIXTURE = JSON.parse(
  fs.readFileSync(path.join(L.ROOT, 'fixtures', 'bands.json'), 'utf8'),
);
const ALTAIR_FIXTURE = JSON.parse(
  fs.readFileSync(path.join(L.ROOT, 'fixtures', 'altair_multipanel.vl.json'), 'utf8'),
);

const ENVELOPE_PAYLOAD = {
  task_id: 'dft.bands.v1',
  task_version: 1,
  status: 'finished',
  uuid: TEST_UUID,
  pk: 42,
  headline: {
    band_gap: { value: 1.12, unit: 'eV', cite: `dft.bands.v1 [[aiida:${TEST_UUID}]] (pk=42)` },
  },
  outputs: { band_structure: OUTPUT_UUID },
  flags: {},
  warnings: [],
  views: [
    { name: 'bands', description: 'Electronic band structure', url: `/results/${TEST_UUID}/views/bands` },
    { name: 'series', description: 'Plot series', url: `/results/${TEST_UUID}/views/series` },
  ],
};

const NODE_DESCRIPTOR_PAYLOAD = {
  uuid: OUTPUT_UUID,
  pk: 43,
  type: 'data.core.array.bands.BandsData',
  label: 'Si bands',
  producer: { uuid: TEST_UUID, pk: 42, task_id: 'dft.bands.v1' },
  summary: { n_kpoints: 60, n_bands: 8 },
  views: [{ name: 'bands', description: 'Electronic band structure', url: `/results/${OUTPUT_UUID}/views/bands` }],
};

const RAW_JSON_PAYLOAD = {
  view: 'series',
  format: 'series',
  k: [1.0, 2.0, 3.0, 4.0],
  chi: [0.01, -0.02, 0.03, -0.01],
  summary: { uuid: TEST_UUID, cite: `[[aiida:${TEST_UUID}]]`, n_points: 4, units: '1/Angstrom' },
  display_only: { stored: false, citable: false, note: 'Display only test series.' },
};

async function openHosted(browser, { fixture = null, input = null, theme = 'light', sandbox = 'allow-scripts allow-same-origin' } = {}) {
  const params = new URLSearchParams({ app: L.APP + 'result-viewer.lean.html', theme, sandbox });
  if (fixture) params.set('fixture', '/fixtures/' + fixture);
  if (input) params.set('input', JSON.stringify(input));
  const url = `${L.HOST}host.html?${params.toString()}`;
  const { context, page, rec } = await L.open(browser, url, { width: 1100, height: 900, colorScheme: theme });
  const frame = L.appFrame(page, true);
  await page.waitForFunction(() => window.__host && window.__host.initialized === true, null, { timeout: 20000 });
  return { context, page, rec, frame };
}

async function checkHygiene(page, rec) {
  const col = await L.collect(page, rec, [L.HOST, L.APP]);
  return {
    csp_violations: col.csp_violations,
    page_errors: col.page_errors,
    console_unexpected: col.console_errors_and_warnings.filter((m) => !EXPECTED(m)),
    requests_non_document: col.requests_non_document,
    requests_after_load: col.requests_after_load,
  };
}

function hygienePass(h) {
  return (
    h.csp_violations.length === 0 &&
    h.page_errors.length === 0 &&
    h.console_unexpected.length === 0 &&
    h.requests_non_document.length === 0
  );
}

async function readCommon(frame, page) {
  const common = await frame.evaluate(() => {
    const prov = document.getElementById('provenance');
    const chip = prov ? prov.querySelector('.chip') : null;
    const pill = prov ? prov.querySelector('.pill.warn') : null;
    return {
      error: window.__poc.error || null,
      kind: window.__poc.kind,
      render_ms: +(window.__poc.render_ms || 0).toFixed(1),
      module_loaded_ms: +(window.__poc.marks.module_loaded || 0).toFixed(1),
      has_dos: window.__poc.has_dos,
      too_large: window.__poc.too_large,
      canvases: document.querySelectorAll('canvas').length,
      chart_svgs: document.querySelectorAll('#chart svg').length,
      svg_paths: document.querySelectorAll('svg path').length,
      headings: [...document.querySelectorAll('h2')].map((h) => h.textContent),
      bands_and_dos_panels: document.querySelectorAll('.bands-and-dos').length,
      cards: document.querySelectorAll('#card .card').length,
      err_notices: document.querySelectorAll('#notices .notice.err').length,
      warn_notices: document.querySelectorAll('#notices .notice.warn').length,
      provenance_visible: prov ? !prov.hidden : false,
      chip_text: chip ? chip.textContent : null,
      display_only_pill: pill ? pill.textContent : null,
      rendered_at: window.__poc.marks.rendered,
      time_origin: window.__poc.time_origin,
    };
  });
  const h = await page.evaluate(() => ({ origin: window.__host.timeOrigin, sent: window.__host.sentAt }));
  common.host_to_render_ms = h.sent != null ? +((common.time_origin + common.rendered_at) - (h.origin + h.sent)).toFixed(1) : null;
  delete common.rendered_at;
  delete common.time_origin;
  return common;
}

async function runCase(browser, name, fn) {
  const out = { name };
  Object.assign(out, await fn(browser));
  return out;
}

(async () => {
  const srv = await L.servers();
  const browser = await L.launch();
  const report = {
    viewer: 'result-viewer',
    browser: browser.version(),
    sizes: {
      'result-viewer.html': L.sizes(path.join(L.ROOT, 'dist', 'result-viewer.html')),
      'result-viewer.lean.html': L.sizes(path.join(L.ROOT, 'dist', 'result-viewer.lean.html')),
    },
    policy: await L.policyProbe(browser),
    cases: [],
  };

  // 1. Vega-Lite (Altair multi-panel, light + provenance via tool-input)
  report.cases.push(
    await runCase(browser, 'vega_altair', async () => {
      const { context, page, rec, frame } = await openHosted(browser, {
        fixture: 'altair_multipanel.vl.json',
        input: { uuid: TEST_UUID, name: 'series' },
      });
      await frame.waitForFunction(() => window.__poc && (window.__poc.ready >= 1 || window.__poc.error), null, { timeout: 25000 });
      const s = await readCommon(frame, page);
      const h = await checkHygiene(page, rec);
      await context.close();
      return {
        ...s,
        ...h,
        pass:
          !s.error &&
          s.kind === 'vega' &&
          s.chart_svgs === 1 &&
          s.canvases === 0 &&
          s.chip_text === `[[aiida:${TEST_UUID}]]` &&
          s.display_only_pill === 'Display only, not citable' &&
          hygienePass(h),
      };
    }),
  );

  // 1b. Vega-Lite wrapped in { spec }
  report.cases.push(
    await runCase(browser, 'vega_wrapped_spec', async () => {
      const { context, page, rec, frame } = await openHosted(browser);
      await page.evaluate(
        ({ spec, uuid }) => window.__host.sendPayload({ spec, summary: { uuid } }, { uuid, name: 'plot' }),
        { spec: ALTAIR_FIXTURE, uuid: TEST_UUID },
      );
      await frame.waitForFunction(() => window.__poc && (window.__poc.ready >= 1 || window.__poc.error), null, { timeout: 25000 });
      const s = await readCommon(frame, page);
      const h = await checkHygiene(page, rec);
      await context.close();
      return {
        ...s,
        ...h,
        pass: !s.error && s.kind === 'vega' && s.chart_svgs === 1 && s.canvases === 0 && hygienePass(h),
      };
    }),
  );

  // 2. Structure (64 atoms)
  report.cases.push(
    await runCase(browser, 'structure_64', async () => {
      const { context, page, rec, frame } = await openHosted(browser, {
        fixture: 'structure_64.json',
        input: { uuid: TEST_UUID, name: 'structure' },
      });
      await frame.waitForFunction(() => window.__poc && (window.__poc.ready >= 1 || window.__poc.error), null, { timeout: 30000 });
      const s = await readCommon(frame, page);
      const h = await checkHygiene(page, rec);
      await context.close();
      return {
        ...s,
        ...h,
        pass:
          !s.error &&
          s.kind === 'structure' &&
          s.canvases >= 1 &&
          s.chip_text === `[[aiida:${TEST_UUID}]]` &&
          s.display_only_pill === 'Display only, not citable' &&
          hygienePass(h),
      };
    }),
  );

  // 3. Trajectory (100 frames)
  report.cases.push(
    await runCase(browser, 'trajectory_100', async () => {
      const { context, page, rec, frame } = await openHosted(browser, {
        fixture: 'trajectory_100.json',
        input: { uuid: TEST_UUID, name: 'trajectory' },
      });
      await frame.waitForFunction(() => window.__poc && (window.__poc.ready >= 1 || window.__poc.error), null, { timeout: 30000 });
      const s = await readCommon(frame, page);
      const meta = await frame.evaluate(() => document.getElementById('meta').textContent);
      const h = await checkHygiene(page, rec);
      await context.close();
      return {
        ...s,
        meta,
        ...h,
        pass:
          !s.error &&
          s.kind === 'trajectory' &&
          s.canvases >= 1 &&
          meta === '100 frames' &&
          s.display_only_pill === 'Display only, not citable' &&
          hygienePass(h),
      };
    }),
  );

  // 4. Phonon modes (with DOS, non-Gamma Bloch-phase pattern + animation pixel change)
  report.cases.push(
    await runCase(browser, 'phonon_modes_dos', async () => {
      const { context, page, rec, frame } = await openHosted(browser, {
        fixture: 'phonon_modes.json',
        input: { uuid: TEST_UUID, name: 'phonon_modes' },
      });
      await frame.waitForFunction(() => window.__poc && (window.__poc.ready >= 1 || window.__poc.error), null, { timeout: 40000 });
      await frame.evaluate((sel) => window.__poc.set_selection(sel), NON_GAMMA);
      await page.waitForTimeout(1000);
      const pattern = await frame.evaluate(
        ({ modes, sel }) => window.__poc.pattern(modes, sel, [3, 3, 3]),
        { modes: PHONON_FIXTURE.phonon_modes, sel: NON_GAMMA },
      );
      fs.writeFileSync(OUT('result_viewer_phonon_pattern.json'), JSON.stringify(pattern));
      const s = await readCommon(frame, page);
      const h = await checkHygiene(page, rec);
      await context.close();
      return {
        ...s,
        pattern_n_sites: pattern.atom_idx.length,
        pattern_commensurate: pattern.is_commensurate,
        ...h,
        pass:
          !s.error &&
          s.kind === 'phonon' &&
          s.has_dos === true &&
          s.bands_and_dos_panels === 1 &&
          s.canvases >= 1 &&
          pattern.is_commensurate === true &&
          s.display_only_pill === 'Display only, not citable' &&
          hygienePass(h),
      };
    }),
  );

  // 4b. Phonon modes without DOS (hides DOS panel)
  report.cases.push(
    await runCase(browser, 'phonon_modes_nodos', async () => {
      const { context, page, rec, frame } = await openHosted(browser, {
        fixture: 'phonon_modes_nodos.json',
        input: { uuid: TEST_UUID, name: 'phonon_modes' },
      });
      await frame.waitForFunction(() => window.__poc && (window.__poc.ready >= 1 || window.__poc.error), null, { timeout: 40000 });
      const s = await readCommon(frame, page);
      const h = await checkHygiene(page, rec);
      await context.close();
      return {
        ...s,
        ...h,
        pass:
          !s.error &&
          s.kind === 'phonon' &&
          s.has_dos === false &&
          s.bands_and_dos_panels === 0 &&
          s.canvases >= 1 &&
          hygienePass(h),
      };
    }),
  );

  // 5. Bands-only (dft_bands_view.py)
  report.cases.push(
    await runCase(browser, 'bands_only', async () => {
      const { context, page, rec, frame } = await openHosted(browser, {
        fixture: 'bands.json',
        input: { uuid: TEST_UUID, name: 'bands' },
      });
      await frame.waitForFunction(() => window.__poc && (window.__poc.ready >= 1 || window.__poc.error), null, { timeout: 30000 });
      const s = await readCommon(frame, page);
      const h = await checkHygiene(page, rec);
      await context.close();
      return {
        ...s,
        ...h,
        pass:
          !s.error &&
          s.kind === 'bands' &&
          s.has_dos === false &&
          s.bands_and_dos_panels === 0 &&
          s.canvases === 0 &&
          s.svg_paths > 6 &&
          s.display_only_pill === 'Display only, not citable' &&
          hygienePass(h),
      };
    }),
  );

  // 6. Envelope + clicking a `views` button loads a view in place (+ Back button returns)
  report.cases.push(
    await runCase(browser, 'envelope_and_view_click', async () => {
      const { context, page, rec, frame } = await openHosted(browser);
      await page.evaluate((bandsPayload) => {
        window.__host.onCall = (m) => {
          if (m.method === 'tools/call' && m.params && m.params.name === 'get_view') {
            return { structuredContent: bandsPayload, content: [] };
          }
          return { error: { code: -32601, message: 'unexpected call' } };
        };
      }, BANDS_FIXTURE);
      await page.evaluate((env) => window.__host.sendPayload(env, { uuid: env.uuid }), ENVELOPE_PAYLOAD);
      await frame.waitForFunction(() => window.__poc && (window.__poc.ready >= 1 || window.__poc.error), null, { timeout: 25000 });
      const envStats = await readCommon(frame, page);
      const cardInfo = await frame.evaluate(() => ({
        title: document.querySelector('#card h3')?.textContent || '',
        chips: [...document.querySelectorAll('#card .chip')].map((c) => c.textContent),
        viewButtons: [...document.querySelectorAll('#card button')].filter((b) => !b.classList.contains('chip')).map((b) => b.textContent),
      }));

      // Click the `bands` view button and verify in-place transition to Bands
      await frame.click('#card button:text-is("bands")');
      await frame.waitForFunction(() => window.__poc && window.__poc.ready >= 2, null, { timeout: 25000 });
      const afterClick = await readCommon(frame, page);
      const calls = await page.evaluate(() => window.__host.callLog);
      const backVisible = await frame.evaluate(() => !document.getElementById('back').hidden);

      // Click Back and verify Envelope returns
      await frame.click('#back');
      await frame.waitForFunction(() => window.__poc && window.__poc.ready >= 3, null, { timeout: 25000 });
      const afterBack = await readCommon(frame, page);
      const h = await checkHygiene(page, rec);
      await context.close();
      return {
        envelope: envStats,
        cardInfo,
        afterClick,
        afterBackKind: afterBack.kind,
        backVisible,
        calls,
        ...h,
        pass:
          !envStats.error &&
          envStats.kind === 'envelope' &&
          envStats.canvases === 0 &&
          envStats.cards === 1 &&
          envStats.provenance_visible === false &&
          cardInfo.chips.includes(`[[aiida:${TEST_UUID}]]`) &&
          cardInfo.viewButtons.includes('bands') &&
          afterClick.kind === 'bands' &&
          afterClick.svg_paths > 6 &&
          afterClick.display_only_pill === 'Display only, not citable' &&
          backVisible === true &&
          afterBack.kind === 'envelope' &&
          calls.some((c) => c.method === 'tools/call' && c.params.name === 'get_view' && c.params.arguments.name === 'bands') &&
          hygienePass(h),
      };
    }),
  );

  // 7. NodeDescriptor
  report.cases.push(
    await runCase(browser, 'node_descriptor', async () => {
      const { context, page, rec, frame } = await openHosted(browser);
      await page.evaluate((nd) => window.__host.sendPayload(nd, { uuid: nd.uuid }), NODE_DESCRIPTOR_PAYLOAD);
      await frame.waitForFunction(() => window.__poc && (window.__poc.ready >= 1 || window.__poc.error), null, { timeout: 25000 });
      const s = await readCommon(frame, page);
      const chips = await frame.evaluate(() => [...document.querySelectorAll('#card .chip')].map((c) => c.textContent));
      const h = await checkHygiene(page, rec);
      await context.close();
      return {
        ...s,
        chips,
        ...h,
        pass:
          !s.error &&
          s.kind === 'node' &&
          s.canvases === 0 &&
          s.cards === 1 &&
          s.provenance_visible === false &&
          chips.includes(`[[aiida:${OUTPUT_UUID}]]`) &&
          chips.includes(`[[aiida:${TEST_UUID}]]`) &&
          hygienePass(h),
      };
    }),
  );

  // 8. Raw JSON fallback (series with format="series")
  report.cases.push(
    await runCase(browser, 'raw_json_fallback', async () => {
      const { context, page, rec, frame } = await openHosted(browser);
      await page.evaluate((payload) => window.__host.sendPayload(payload, { uuid: payload.summary.uuid, name: 'series' }), RAW_JSON_PAYLOAD);
      await frame.waitForFunction(() => window.__poc && (window.__poc.ready >= 1 || window.__poc.error), null, { timeout: 25000 });
      const s = await readCommon(frame, page);
      const fallback = await frame.evaluate(() => ({
        hasDetails: !!document.querySelector('#card details'),
        hasPre: !!document.querySelector('#card pre.raw'),
        summaryRows: document.querySelectorAll('#card dl dt').length,
      }));
      const h = await checkHygiene(page, rec);
      await context.close();
      return {
        ...s,
        ...fallback,
        ...h,
        pass:
          !s.error &&
          s.kind === 'json' &&
          s.canvases === 0 &&
          s.err_notices === 0 &&
          fallback.hasDetails &&
          fallback.hasPre &&
          fallback.summaryRows >= 2 &&
          s.chip_text === `[[aiida:${TEST_UUID}]]` &&
          s.display_only_pill === 'Display only, not citable' &&
          hygienePass(h),
      };
    }),
  );

  // 9a. Too-large trajectory without download_url
  report.cases.push(
    await runCase(browser, 'too_large_no_url', async () => {
      const { context, page, rec, frame } = await openHosted(browser, {
        fixture: 'trajectory_too_large.json',
      });
      await frame.waitForFunction(() => window.__poc && (window.__poc.ready >= 1 || window.__poc.error), null, { timeout: 25000 });
      const s = await readCommon(frame, page);
      const notice = await frame.evaluate(() => {
        const n = document.querySelector('.notice.warn');
        const a = n && n.querySelector('a');
        return { text: n ? n.textContent : null, link: a ? a.textContent : null };
      });
      const h = await checkHygiene(page, rec);
      await context.close();
      return {
        ...s,
        notice,
        ...h,
        pass:
          !s.error &&
          s.kind === 'too_large' &&
          s.too_large === true &&
          s.canvases === 0 &&
          notice.text &&
          notice.text.startsWith(NOTICE) &&
          notice.link === null &&
          hygienePass(h),
      };
    }),
  );

  // 9b. Too-large trajectory with download_url (triggers ui/open-link)
  report.cases.push(
    await runCase(browser, 'too_large_with_url', async () => {
      const { context, page, rec, frame } = await openHosted(browser, {
        fixture: 'trajectory_too_large_link.json',
      });
      await frame.waitForFunction(() => window.__poc && (window.__poc.ready >= 1 || window.__poc.error), null, { timeout: 25000 });
      const s = await readCommon(frame, page);
      const notice = await frame.evaluate(() => {
        const n = document.querySelector('.notice.warn');
        const a = n && n.querySelector('a');
        return { text: n ? n.textContent : null, link: a ? a.textContent : null };
      });
      await frame.click('.notice.warn a');
      await page.waitForTimeout(400);
      const openLinkCalled = await page.evaluate(() => window.__host.toolCalls.includes('ui/open-link'));
      const h = await checkHygiene(page, rec);
      await context.close();
      return {
        ...s,
        notice,
        openLinkCalled,
        ...h,
        pass:
          !s.error &&
          s.kind === 'too_large' &&
          s.too_large === true &&
          s.canvases === 0 &&
          notice.text &&
          notice.text.startsWith(NOTICE) &&
          notice.link === 'Download' &&
          openLinkCalled === true &&
          hygienePass(h),
      };
    }),
  );

  fs.writeFileSync(OUT('result-viewer.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  await browser.close();
  srv.close();
  if (!report.cases.every((c) => c.pass)) process.exit(1);
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
