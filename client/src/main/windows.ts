/**
 * Two windows, and the handover between them.
 *
 * `main` is a frameless window showing sign-in or the dashboard; its title bar is drawn by the
 * renderer (`TitleBar` in `ui.tsx`), which drives the window through the `ms:window:*` channels. `session` is the overlay: small,
 * frameless, always on top, parked in the corner of the screen next to the meeting app -- because
 * what it shows is something you read *while talking to someone else*, and a normal window
 * disappears behind Teams the moment you click back into it.
 *
 * Starting a session closes the main window and opens the overlay; ending one does the reverse.
 * The new window is always created *before* the old one closes, so `window-all-closed` never
 * fires in the middle of a handover and quits the app.
 */

import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { BrowserWindow, screen, shell } from 'electron'

/**
 * This file's own directory, `out/main/` in a build.
 *
 * `__dirname` would be shorter and does not exist: the main process is bundled as an ES module
 * (Electron 28+ runs one, and the preload below is one too), where the CommonJS wrappers are
 * absent. Reading it off `import.meta.url` is the ESM spelling of the same thing -- and getting
 * it wrong fails only at window creation, with a message about `__dirname`.
 */
const here = dirname(fileURLToPath(import.meta.url))

/** Where the overlay sits, and the smallest it is still useful at. */
const OVERLAY_WIDTH = 460
const OVERLAY_HEIGHT = 600
const OVERLAY_MARGIN = 24

let main: BrowserWindow | null = null
let session: BrowserWindow | null = null

function load(window: BrowserWindow, route: string): void {
  // electron-vite sets this in dev; a packaged build has files on disk and no server.
  const devServer = process.env.ELECTRON_RENDERER_URL
  if (devServer) {
    void window.loadURL(`${devServer}/index.html#${route}`)
  } else {
    void window.loadFile(join(here, '../renderer/index.html'), { hash: route })
  }
}

function common() {
  return {
    show: false,
    backgroundColor: '#09090b',
    webPreferences: {
      // `.mjs`, which is what electron-vite emits for an ESM preload and what Electron
      // requires the extension to be before it will load one as a module.
      preload: join(here, '../preload/index.mjs'),
      contextIsolation: true,
      nodeIntegration: false,
      // The renderer is built as ESM, and an ES-module preload needs the sandbox off. What
      // guards the boundary is `contextIsolation` plus a preload that exposes five functions
      // and no module loader -- see `src/preload/index.ts`.
      sandbox: false,
    },
  }
}

/** A link to the dashboard or the docs opens in the real browser, never in here. */
function externalLinksOutside(window: BrowserWindow): void {
  window.webContents.setWindowOpenHandler(({ url }) => {
    void shell.openExternal(url)
    return { action: 'deny' }
  })
}

export function openMain(): BrowserWindow {
  if (main && !main.isDestroyed()) {
    main.show()
    main.focus()
    return main
  }
  main = new BrowserWindow({
    ...common(),
    width: 1000,
    height: 740,
    minWidth: 720,
    minHeight: 560,
    frame: false,
    title: 'meeting-support',
  })
  externalLinksOutside(main)
  main.once('ready-to-show', () => main?.show())
  main.on('closed', () => {
    main = null
  })
  const sendMaximized = () => main?.webContents.send('ms:event:maximized', main.isMaximized())
  main.on('maximize', sendMaximized)
  main.on('unmaximize', sendMaximized)
  load(main, '/main')
  return main
}

export function openSession(): BrowserWindow {
  if (session && !session.isDestroyed()) {
    session.show()
    session.focus()
    return session
  }
  const area = screen.getPrimaryDisplay().workArea
  session = new BrowserWindow({
    ...common(),
    width: OVERLAY_WIDTH,
    height: Math.min(OVERLAY_HEIGHT, area.height - OVERLAY_MARGIN * 2),
    minWidth: 320,
    minHeight: 220,
    x: area.x + area.width - OVERLAY_WIDTH - OVERLAY_MARGIN,
    y: area.y + OVERLAY_MARGIN,
    frame: false,
    // Dragged by its header, which is a `-webkit-app-region: drag` strip in the renderer.
    title: 'meeting-support session',
  })
  externalLinksOutside(session)
  // `floating` rather than plain `true`: it has to stay above a maximised meeting window, and
  // the higher levels ("screen-saver") also sit above OS dialogs, which is not ours to do.
  session.setAlwaysOnTop(true, 'floating')
  session.once('ready-to-show', () => session?.show())
  session.on('closed', () => {
    session = null
  })
  load(session, '/session')
  return session
}

export function mainWindow(): BrowserWindow | null {
  return main && !main.isDestroyed() ? main : null
}

export function sessionWindow(): BrowserWindow | null {
  return session && !session.isDestroyed() ? session : null
}

/** Start a session: the overlay replaces every other window. */
export function toSession(): BrowserWindow {
  const overlay = openSession()
  main?.close()
  return overlay
}

/** End one: back to the dashboard, and the overlay goes. */
export function toMain(): BrowserWindow {
  const window = openMain()
  session?.close()
  return window
}

/** Tell whichever windows exist about something that happened in here. */
export function broadcast(channel: string, payload?: unknown): void {
  for (const window of [main, session]) {
    if (window && !window.isDestroyed()) window.webContents.send(channel, payload)
  }
}
