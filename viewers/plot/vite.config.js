import { defineConfig } from 'vite';
import { viteSingleFile } from 'vite-plugin-singlefile';
import { appShell, leanFixtures } from '../shared/vite-common.mjs';

export default defineConfig({
  plugins: [leanFixtures(), appShell(), viteSingleFile()],
  build: { target: 'es2022', assetsInlineLimit: Infinity, chunkSizeWarningLimit: 4000 },
});
