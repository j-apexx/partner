/// <reference types="vite/client" />

import type { MsBridge } from '../preload/index'

declare global {
  interface Window {
    /** Everything the main process exposes; see `src/preload/index.ts`. */
    ms: MsBridge
  }
}
