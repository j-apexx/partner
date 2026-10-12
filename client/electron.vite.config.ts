import { resolve } from 'node:path'

import react from '@vitejs/plugin-react'
import { defineConfig, externalizeDepsPlugin } from 'electron-vite'

// Three builds out of one project, which is what Electron actually is: a Node process (main), a
// bridge compiled for the isolated preload context, and a browser app (renderer). `src/shared`
// is imported by all three, so it is aliased rather than relative-imported out of each.
//
// There is no `server.proxy` here and no API base URL in the renderer, unlike `dashboard/`: the
// renderer never calls the API. HTTP goes through the main process over IPC (no CORS, and the
// bearer token stays out of the web context) and the only thing the renderer opens itself is the
// WebSocket, which is exempt from CORS. See `src/main/api.ts`.
const shared = { '@shared': resolve('src/shared') }

export default defineConfig({
  main: {
    plugins: [externalizeDepsPlugin()],
    resolve: { alias: shared },
    build: { rollupOptions: { input: resolve('src/main/index.ts') } },
  },
  preload: {
    plugins: [externalizeDepsPlugin()],
    resolve: { alias: shared },
    build: { rollupOptions: { input: resolve('src/preload/index.ts') } },
  },
  renderer: {
    root: 'src/renderer',
    plugins: [react()],
    resolve: { alias: shared },
    build: {
      outDir: resolve('out/renderer'),
      sourcemap: true,
      rollupOptions: { input: resolve('src/renderer/index.html') },
    },
  },
})
