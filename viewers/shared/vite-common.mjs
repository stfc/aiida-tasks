// Build helpers shared by the viewers. The page shell mirrors mcp_apps.py `_compose`:
// the bridge and the stylesheet are inlined through markers, and a <meta> CSP states the
// default-deny policy of `ResourceCsp()` so a violation shows up even without a CSP header.
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));

export const CSP = [
  "default-src 'none'",
  "script-src 'self' 'unsafe-inline'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data:",
  "media-src 'self' data:",
  "connect-src 'none'",
  "frame-src 'none'",
  "object-src 'none'",
  "base-uri 'self'",
].join('; ') + ';';

export function appShell() {
  const bridge = readFileSync(join(here, 'app_bridge.js'), 'utf8');
  const style = readFileSync(join(here, 'app_common.css'), 'utf8');
  return {
    name: 'aiida-app-shell',
    transformIndexHtml: {
      order: 'pre',
      handler(html) {
        return html
          .replace('<!--@@CSP@@-->', () => `<meta http-equiv="Content-Security-Policy" content="${CSP}">`)
          .replace('/*@@APP_STYLE@@*/', () => style)
          .replace('/*@@APP_BRIDGE@@*/', () => bridge);
      },
    },
  };
}

// VIEWER_LEAN=1 replaces every fixture import by `null`, giving the size a shipped viewer would
// have (a shipped page gets its data from the host, never from a bundled fixture).
export function leanFixtures() {
  return {
    name: 'aiida-lean-fixtures',
    enforce: 'pre',
    resolveId(id) {
      if (process.env.VIEWER_LEAN === '1' && /fixtures\/.*\.json$/.test(id)) return '\0lean:' + id + '.js';
    },
    load(id) {
      if (id.startsWith('\0lean:')) return 'export default null;';
    },
  };
}

// matterviz starts its analysis workers with `new Worker(new URL('./x-worker.js', import.meta.url))`.
// The bundler follows that pattern statically and emits each worker as a separate file, so a
// single-file build needs the call removed even though disable_workers() means it never runs.
export function stripWorkers() {
  const call = /new Worker\(\s*new URL\(\s*[`'"][^`'"]+[`'"]\s*,\s*import\.meta\.url\s*\)\s*,\s*\{[^}]*\}\s*\)/g;
  return {
    name: 'aiida-strip-workers',
    enforce: 'pre',
    transform(code, id) {
      if (!id.includes('matterviz') || !code.includes('new Worker(')) return null;
      let n = 0;
      const out = code.replace(call, () => {
        n++;
        return "(() => { throw new Error('workers are disabled in this build'); })()";
      });
      if (n) this.info(`stripped ${n} worker constructor(s) from ${id.split('node_modules/').pop()}`);
      return n ? { code: out, map: null } : null;
    },
  };
}

// VIEWER_ANALYZE=<file>: writes rendered bytes per package / matterviz directory (pre-minify size).
export function analyze() {
  return {
    name: 'aiida-analyze',
    generateBundle(_o, bundle) {
      const out = process.env.VIEWER_ANALYZE;
      if (!out) return;
      const byPkg = {}, byDir = {}, mods = [];
      for (const chunk of Object.values(bundle)) {
        if (chunk.type !== 'chunk') continue;
        for (const [id, m] of Object.entries(chunk.modules)) {
          const size = m.renderedLength;
          const rel = id.split('node_modules/').pop();
          mods.push([rel, size]);
          const parts = rel.split('/');
          const pkg = rel.startsWith('@') ? parts.slice(0, 2).join('/') : parts[0];
          byPkg[pkg] = (byPkg[pkg] || 0) + size;
          if (pkg === 'matterviz') {
            const dir = parts.slice(2, 3).join('/');
            byDir[dir] = (byDir[dir] || 0) + size;
          }
        }
      }
      const sort = (o) => Object.entries(o).sort((a, b) => b[1] - a[1]).slice(0, 40);
      writeFileSync(out, JSON.stringify({ byPkg: sort(byPkg), byDir: sort(byDir), mods: mods.sort((a, b) => b[1] - a[1]).slice(0, 60) }, null, 1));
    },
  };
}
