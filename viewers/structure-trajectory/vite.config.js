import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import { viteSingleFile } from 'vite-plugin-singlefile';
import { analyze, appShell, leanFixtures, stripWorkers } from '../shared/vite-common.mjs';

const stub = (name) => fileURLToPath(new URL(`./stubs/${name}.js`, import.meta.url));
// matterviz's own builds alias bare `three` (used by three's addons and @threlte) to its
// WebGPU-build shim, so the bundle holds one three instead of two (scene/three-compat.js).
const threeCompat = fileURLToPath(new URL('./node_modules/matterviz/dist/scene/three-compat.js', import.meta.url));

export default defineConfig({
  plugins: [leanFixtures(), appShell(), stripWorkers(), svelte(), analyze(), viteSingleFile()],
  resolve: {
    alias: [
      { find: /^three$/, replacement: threeCompat },
      { find: /^h5wasm(\/.*)?$/, replacement: stub('h5wasm') },
      { find: /^@spglib\/moyo-wasm(\/.*)?$/, replacement: stub('moyo-wasm') },
    ],
    dedupe: ['svelte'],
  },
  build: { target: 'es2022', assetsInlineLimit: Infinity, chunkSizeWarningLimit: 6000 },
});
