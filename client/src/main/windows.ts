/**
 * Two windows, and the handover between them -- plus the session's own caption and chat windows.
 *
 * `main` is a frameless window showing sign-in or the dashboard; its title bar is drawn by the
 * renderer (`TitleBar` in `ui.tsx`), which drives the window through the `ms:window:*` channels. `session` is the overlay: small,
 * frameless, always on top, parked in the corner of the screen next to the meeting app -- because
 * what it shows is something you read *while talking to someone else*, and a normal window
 * disappears behind Teams the moment you click back into it.
 *
 * At launch a small splash window (`splash.ts`) shows first, while the main window loads hidden;
 * the main window is shown, and the splash closed, once its first screen has rendered.
 *
 * Starting a session closes the main window and opens the overlay; ending one does the reverse.
 * The new window is always created *before* the old one closes, so `window-all-closed` never
 * fires in the middle of a handover and quits the app.
 */

import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { BrowserWindow, screen, shell } from 'electron'

import { SPLASH_HEIGHT, SPLASH_WIDTH, splashUrl } from './splash'

/**
 * This file's own directory, `out/main/` in a build.
 *
 * `__dirname` would be shorter and does not exist: the main process is bundled as an ES module
 * (Electron 28+ runs one, and the preload below is one too), where the CommonJS wrappers are
 * absent. Reading it off `import.meta.url` is the ESM spelling of the same thing -- and getting
 * it wrong fails only at window creation, with a message about `__dirname`.
 */
const here = dirname(fileURLToPath(import.meta.url))

/** Where the overlay sits, and its size when it opens. Longer answers scroll inside it. */
const OVERLAY_WIDTH = 460
const OVERLAY_START_HEIGHT = 400
const OVERLAY_MARGIN = 24
/** The header alone: what is left when the overlay is collapsed. Matches `h-11` in Session.tsx. */
const OVERLAY_HEADER_HEIGHT = 44

/**
 * A see-through overlay. The page paints a semi-transparent black over it (`html.overlay` in
 * `index.css`).
 *
 * Only macOS also blurs what is behind the window. Windows' blur (`backgroundMaterial:
 * 'acrylic'`) was tried and dropped: Windows paints the newly exposed edge white on every
 * resize before the page redraws, and this window resizes whenever it is collapsed, opened or
 * dragged taller. A plain transparent window shows nothing there instead. Linux has no blur material either, and
 * its transparency needs a compositor.
 */
function glass() {
  const clear = { backgroundColor: '#00000000' }
  if (process.platform === 'darwin') {
    return { ...clear, vibrancy: 'under-window' as const, visualEffectState: 'active' as const }
  }
  return { ...clear, transparent: true }
}

/** The caption window: wide and short, along the bottom of the screen like subtitles. */
const CAPTIONS_WIDTH = 760
const CAPTIONS_HEIGHT = 220
/** The chat window: narrow and tall, beside the session overlay. */
const CHAT_WIDTH = 340
const CHAT_HEIGHT = 440
/** The gap between the chat window and the overlay it opens beside. */
const CHAT_GAP = 12

let main: BrowserWindow | null = null
let session: BrowserWindow | null = null
let captions: BrowserWindow | null = null
let chat: BrowserWindow | null = null
let splash: BrowserWindow | null = null

/**
 * The longest the splash waits for the main window to say it has rendered. Past it the main
 * window is shown anyway, as it is: a renderer that failed to load is better seen than hidden.
 */
const SPLASH_MAX_MS = 12_000
/** What the main window is waiting on while the splash shows: its first paint, and its page. */
const reveal = { painted: false, rendered: false, timer: null as ReturnType<typeof setTimeout> | null }

/** Collapsing shrinks the overlay to its header and remembers the height to come back to. */
const overlay = { collapsed: false, expandedHeight: 0 }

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

/** How many screenshots are being taken right now; the windows stay hidden until the last ends. */
let captureHolds = 0
/**
 * The toolbar's switch: keep the session, caption and chat windows out of every capture -- the
 * meeting app's screen share and recordings included -- not just out of this app's own
 * screenshots, and off the Windows taskbar. Those three only: the main window is not touched by it.
 */
let hideFromSharing = false

/** Whether the windows are hidden from screen sharing. */
export function hiddenFromSharing(): boolean {
  return hideFromSharing
}

/** Hide the session, caption and chat windows from screen sharing and recordings, or show them again. */
export function setHiddenFromSharing(hidden: boolean): void {
  hideFromSharing = hidden
  applyCaptureState()
}

/**
 * Leave this app's windows out of screen capture while `take` runs, and only then: the
 * screenshot each ask sends (see `screenshot.ts`) should show the interview rather than the
 * overlay sitting on top of it. The rest of the time the windows are captured like any other,
 * screen shares and recordings included.
 *
 * Windows 10 2004 and later leave the area empty, so whatever is underneath is captured instead;
 * macOS does the same. Other platforms ignore it, and the windows are in the screenshot.
 *
 * The exclusion applies from the next frame the desktop composes, not the instant it is set, so
 * there is a short wait before `take`. Nothing waits on the screenshot but the full answer, which
 * waits seconds for it anyway. A meeting app sharing the screen at that moment loses the windows
 * for the same fraction of a second.
 */
export async function hiddenFromCapture<T>(take: () => Promise<T>): Promise<T> {
  // Already hidden by a screenshot still being taken means nothing to wait for. The switch alone
  // does not count: it leaves the main window captured.
  const alreadyHidden = captureHolds > 0
  captureHolds += 1
  applyCaptureState()
  try {
    if (!alreadyHidden) await new Promise((resolve) => setTimeout(resolve, CAPTURE_SETTLE_MS))
    return await take()
  } finally {
    captureHolds -= 1
    applyCaptureState()
  }
}

/** A few frames at 60Hz: enough for the compositor to have drawn one without the windows. */
const CAPTURE_SETTLE_MS = 80

/**
 * Every window is hidden from capture while a screenshot is being taken. The session, caption and
 * chat windows also while the switch is on; the main window never for the switch.
 */
function applyCaptureState(window?: BrowserWindow): void {
  for (const each of window ? [window] : [main, session, captions, chat]) {
    if (!each || each.isDestroyed()) continue
    const followsSwitch = each === session || each === captions || each === chat
    each.setContentProtection(captureHolds > 0 || (followsSwitch && hideFromSharing))
    // The switch also takes them off the taskbar, where their icon would give the app away to
    // anyone watching a full-screen share. Not for a screenshot: that is a fraction of a second,
    // and the taskbar redrawing would be seen. Windows only -- macOS has no per-window Dock icon.
    if (followsSwitch && process.platform === 'win32') each.setSkipTaskbar(hideFromSharing)
  }
}

/** A link to the dashboard or the docs opens in the real browser, never in here. */
function externalLinksOutside(window: BrowserWindow): void {
  window.webContents.setWindowOpenHandler(({ url }) => {
    void shell.openExternal(url)
    return { action: 'deny' }
  })
}

/**
 * The splash, at launch, before the main window: it opens at once, where the main window takes a
 * while to load. Frameless, centred, and closed by `revealMain` rather than by the user.
 */
export function openSplash(): void {
  if (splash && !splash.isDestroyed()) return
  splash = new BrowserWindow({
    width: SPLASH_WIDTH,
    height: SPLASH_HEIGHT,
    center: true,
    frame: false,
    resizable: false,
    minimizable: false,
    maximizable: false,
    fullscreenable: false,
    show: false,
    backgroundColor: '#09090b',
    title: 'meeting-support',
    // A static page: nothing for a preload or for script to do.
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, javascript: false },
  })
  splash.once('ready-to-show', () => splash?.show())
  splash.on('closed', () => {
    splash = null
  })
  void splash.loadURL(splashUrl())
  reveal.timer = setTimeout(revealMain, SPLASH_MAX_MS)
}

/** The main window's page has rendered its first screen (`ms:window:ready`). */
export function mainRendered(): void {
  reveal.rendered = true
  if (reveal.painted) revealMain()
}

/** Show the main window and close the splash. Once; later calls do nothing. */
function revealMain(): void {
  if (reveal.timer) clearTimeout(reveal.timer)
  reveal.timer = null
  if (main && !main.isDestroyed() && !main.isVisible()) main.show()
  // The main window exists by now, so closing the splash never leaves the app with no window.
  if (splash && !splash.isDestroyed()) splash.destroy()
  splash = null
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
  applyCaptureState(main)
  main.once('ready-to-show', () => {
    // While the splash shows, wait for the page to say it has its first screen as well: the
    // first paint alone may be the "Starting up" placeholder.
    if (!splash) return main?.show()
    reveal.painted = true
    if (reveal.rendered) revealMain()
  })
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
    ...glass(),
    width: OVERLAY_WIDTH,
    height: OVERLAY_START_HEIGHT,
    minWidth: 320,
    minHeight: OVERLAY_HEADER_HEIGHT,
    x: area.x + area.width - OVERLAY_WIDTH - OVERLAY_MARGIN,
    y: area.y + OVERLAY_MARGIN,
    frame: false,
    // Dragged by its header, which is a `-webkit-app-region: drag` strip in the renderer.
    title: 'meeting-support session',
  })
  externalLinksOutside(session)
  applyCaptureState(session)
  // `floating` rather than plain `true`: it has to stay above a maximised meeting window, and
  // the higher levels ("screen-saver") also sit above OS dialogs, which is not ours to do.
  session.setAlwaysOnTop(true, 'floating')
  overlay.collapsed = false
  session.once('ready-to-show', () => session?.show())
  session.on('closed', () => {
    session = null
    // The captions and the chat belong to the session; they have nothing to show without it.
    captions?.close()
    chat?.close()
  })
  load(session, '/session')
  return session
}

/**
 * Moving the overlay by dragging anywhere on it, rather than by a title bar.
 *
 * Done here, from the OS cursor position, instead of with `-webkit-app-region: drag`: a drag
 * region swallows every mouse event, so the answers under it could no longer be scrolled with
 * the wheel or by their scrollbar. And the cursor is read here rather than sent from the page,
 * because this side measures it in the same units as the window's position, whatever the
 * display scaling.
 */
let dragFrom: { cursor: Electron.Point; window: Electron.Rectangle } | null = null

export function sessionDragStart(): void {
  const window = sessionWindow()
  if (!window) return
  dragFrom = { cursor: screen.getCursorScreenPoint(), window: window.getBounds() }
}

export function sessionDragMove(): void {
  const window = sessionWindow()
  if (!window || !dragFrom) return
  const cursor = screen.getCursorScreenPoint()
  // The full bounds, with the size from the start of the drag: moving by position alone on a
  // scaled display can grow the window a pixel per move as the size is re-rounded.
  window.setBounds({
    ...dragFrom.window,
    x: dragFrom.window.x + cursor.x - dragFrom.cursor.x,
    y: dragFrom.window.y + cursor.y - dragFrom.cursor.y,
  })
}

export function sessionDragEnd(): void {
  dragFrom = null
}

/** Collapse the overlay to its header, or open it back up to the height it had. */
export function setSessionCollapsed(collapsed: boolean): void {
  const window = sessionWindow()
  if (!window || collapsed === overlay.collapsed) return
  overlay.collapsed = collapsed
  if (collapsed) {
    overlay.expandedHeight = window.getBounds().height
    // A header-only window has nothing to drag taller; it opens with the + button.
    window.setResizable(false)
    setSessionHeight(window, OVERLAY_HEADER_HEIGHT)
  } else {
    window.setResizable(true)
    // Back to the height it had before it was collapsed.
    setSessionHeight(window, overlay.expandedHeight)
  }
}

function setSessionHeight(window: BrowserWindow, height: number): void {
  const bounds = window.getBounds()
  const area = screen.getDisplayMatching(bounds).workArea
  const max = Math.max(OVERLAY_HEADER_HEIGHT, area.y + area.height - bounds.y - OVERLAY_MARGIN)
  const next = Math.min(max, Math.max(OVERLAY_HEADER_HEIGHT, Math.ceil(height)))
  if (next !== bounds.height) window.setBounds({ ...bounds, height: next })
  // A collapse mid-drag must not have the drag put the old height back.
  if (dragFrom) dragFrom.window.height = next
}

/** Open the caption window, or close it if it is already open. */
export function toggleCaptions(): void {
  if (captions && !captions.isDestroyed()) {
    captions.close()
    return
  }
  const area = screen.getPrimaryDisplay().workArea
  const width = Math.min(CAPTIONS_WIDTH, area.width - OVERLAY_MARGIN * 2)
  captions = new BrowserWindow({
    ...common(),
    ...glass(),
    width,
    height: CAPTIONS_HEIGHT,
    minWidth: 320,
    minHeight: 120,
    x: area.x + Math.round((area.width - width) / 2),
    y: area.y + area.height - CAPTIONS_HEIGHT - OVERLAY_MARGIN,
    frame: false,
    title: 'meeting-support caption',
  })
  externalLinksOutside(captions)
  applyCaptureState(captions)
  captions.setAlwaysOnTop(true, 'floating')
  captions.once('ready-to-show', () => captions?.show())
  captions.on('closed', () => {
    captions = null
    broadcast('ms:event:captionsOpen', false)
  })
  load(captions, '/captions')
  broadcast('ms:event:captionsOpen', true)
}

/**
 * Open the chat window, or close it if it is already open. It opens beside the session overlay,
 * on whichever side has room, and takes the focus so a message can be typed at once.
 */
export function toggleChat(): void {
  if (chat && !chat.isDestroyed()) {
    chat.close()
    return
  }
  const beside = sessionWindow()?.getBounds()
  const area = (beside ? screen.getDisplayMatching(beside) : screen.getPrimaryDisplay()).workArea
  const width = Math.min(CHAT_WIDTH, area.width - OVERLAY_MARGIN * 2)
  const height = Math.min(CHAT_HEIGHT, area.height - OVERLAY_MARGIN * 2)
  let x = area.x + area.width - width - OVERLAY_MARGIN
  let y = area.y + OVERLAY_MARGIN
  if (beside) {
    const left = beside.x - width - CHAT_GAP
    x = left >= area.x ? left : Math.min(beside.x + beside.width + CHAT_GAP, area.x + area.width - width)
    y = Math.min(Math.max(beside.y, area.y), area.y + area.height - height)
  }
  chat = new BrowserWindow({
    ...common(),
    ...glass(),
    width,
    height,
    minWidth: 260,
    minHeight: 200,
    x,
    y,
    frame: false,
    title: 'meeting-support chat',
  })
  externalLinksOutside(chat)
  // Before it is shown, so a window hidden from sharing is never in a share, not even for a frame.
  applyCaptureState(chat)
  chat.setAlwaysOnTop(true, 'floating')
  chat.once('ready-to-show', () => chat?.show())
  chat.on('closed', () => {
    chat = null
    broadcast('ms:event:chatOpen', false)
  })
  load(chat, '/chat')
  broadcast('ms:event:chatOpen', true)
}

export function chatWindow(): BrowserWindow | null {
  return chat && !chat.isDestroyed() ? chat : null
}

export function captionsWindow(): BrowserWindow | null {
  return captions && !captions.isDestroyed() ? captions : null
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
  for (const window of [main, session, captions, chat]) {
    if (window && !window.isDestroyed()) window.webContents.send(channel, payload)
  }
}
