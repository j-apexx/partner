import { resolve } from 'node:path'

import { defineConfig } from 'vitest/config'

// The same `@shared` alias the three electron-vite builds use, so a test can import a module
// that imports from `src/shared` -- the renderer's stream, for one.
export default defineConfig({
  resolve: { alias: { '@shared': resolve('src/shared') } },
})
