/**
 * The main process: windows, IPC, the global ask shortcut, and the loopback permission.
 *
 * Everything privileged lives here. The renderer gets five groups of functions over
 * `contextBridge` (see `src/preload/index.ts`) and one thing it does for itself: the audio
 * WebSocket, because that is where the audio is.
 */

import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { randomUUID } from 'node:crypto'

import { BrowserWindow, app, clipboard, desktopCapturer, dialog, globalShortcut, ipcMain, session } from 'electron'

import type { CoachCommand } from '@shared/protocol'
import type {
  Account,
  CaptionEvent,
  ClientSettings,
  CoachRun,
  CoachRunInput,
  CoachRunSummary,
  CoachStreamConfig,
  Health,
  Profile,
  ProfileInput,
  PromptSet,
  PromptSetInput,
  PromptSetVersion,
  RoomInfo,
  SessionDetail,
  SessionOverview,
  SessionConfig,
  SessionsPage,
  SignUpResult,
  StartSessionOptions,
  TranscriptPage,
} from '@shared/types'
import { HOTKEY_ACTIONS, type HotkeyAction, type Hotkeys } from '@shared/hotkeys'
import { looksLikeSessionId, normaliseSessionId } from '@shared/share'

import { ApiError, api, getOrigin, joinUrlFor, setBearer, setUnauthorizedHandler, streamUrlFor } from './api'
import * as store from './store'
import * as captions from './captions'
import * as chat from './chat'
import { captureScreen } from './screenshot'
import { pickAndRead } from './importFile'
import {
  broadcast,
  captionsWindow,
  chatWindow,
  setHiddenFromSharing,
  setSessionCollapsed,
  sessionDragEnd,
  sessionDragMove,
  sessionDragStart,
  openMain,
  sessionWindow,
  toggleCaptions,
  toggleChat,
  toMain,
  toSession,
} from './windows'

// The app was called meeting-support, and a packaged build keeps its settings and sign-in in a
// folder named after the app: kept there, so renaming it does not sign everyone out.
if (app.isPackaged) app.setPath('userData', join(app.getPath('appData'), 'meeting-support'))

/**
 * What `startSession` minted, or what `joinSession` joined, or null between sessions. A guest's
 * session id is somebody else's, and it has no prompt or profile of its own.
 */
let current: {
  role: 'host' | 'guest'
  sessionId: string
  systemPrompt: string
  profileId: string | null
  promptSetId: string | null
  hostName: string | null
} | null = null
/**
 * The session that has just ended, for the main window it hands over to. The server takes a few
 * seconds after that to finish it -- the last audio transcribed, the transcript saved, the end
 * recorded -- so a list read the moment the window opens is out of date, and the window keeps
 * re-reading until it is not. Read once.
 */
let justEnded: string | null = null

// ---------------------------------------------------------------- IPC plumbing
//
// `ipcMain.handle` turns a rejection into an Error whose message has been rewritten ("Error
// invoking remote method ..."), which would throw away the server's `{code, message}` -- the
// thing every error screen in this app displays. So every handler answers with an envelope and
// the preload turns it back into a typed error on the other side.

type Envelope<T> = { ok: true; value: T } | { ok: false; error: { status: number; code: string; message: string; retryAfterS?: number } }

function handle<T>(channel: string, handler: (...args: never[]) => Promise<T> | T): void {
  ipcMain.handle(channel, async (_event, ...args): Promise<Envelope<T>> => {
    try {
      return { ok: true, value: await handler(...(args as never[])) }
    } catch (cause) {
      if (cause instanceof ApiError) return { ok: false, error: cause.toShape() }
      const message = cause instanceof Error ? cause.message : String(cause)
      return { ok: false, error: { status: 0, code: 'client_error', message } }
    }
  })
}

// ---------------------------------------------------------------- the API, as the renderer sees it

function accountOf(
  response: { token: string; expires_at: string; user: Account },
  remember: boolean,
): Account {
  store.setSession({
    token: response.token,
    expiresAt: response.expires_at,
    user: response.user,
    remember,
  })
  setBearer(response.token)
  return response.user
}

function register(): void {
  handle('ms:health', () => api<Health>('/healthz', { token: null, anonymous: true }))

  handle('ms:auth:signIn', async (email: string, password: string, remember: boolean) =>
    accountOf(
      await api('/v1/auth/login', {
        method: 'POST',
        body: { email, password },
        token: null,
        anonymous: true,
      }),
      remember === true,
    ),
  )

  handle(
    'ms:auth:signUp',
    async (email: string, name: string, password: string, remember: boolean): Promise<SignUpResult> => {
      const response = await api<{
        token?: string
        expires_at?: string
        user: Account
        approval_required?: boolean
      }>('/v1/auth/signup', {
        method: 'POST',
        body: { email, name, password },
        token: null,
        anonymous: true,
      })
      // Waiting for an admin: no token came back, so there is nothing to sign in with yet.
      if (response.approval_required || !response.token || !response.expires_at) {
        return { user: response.user, approvalRequired: true }
      }
      const user = accountOf(
        { token: response.token, expires_at: response.expires_at, user: response.user },
        remember === true,
      )
      return { user, approvalRequired: false }
    },
  )

  handle('ms:auth:signOut', async () => {
    const stored = store.session()
    // Cleared first, so a failing request cannot leave the UI signed in. Revoking server-side
    // is the point of the button: this token stops working, rather than merely being forgotten.
    store.setSession(null)
    setBearer(null)
    if (stored) {
      await api('/v1/auth/logout', { method: 'POST', token: stored.token, anonymous: true }).catch(
        () => undefined,
      )
    }
  })

  handle('ms:auth:session', () => store.session()?.user ?? null)

  // The account as the server has it now: an admin may have changed its plan since sign-in.
  handle('ms:auth:refresh', async () => {
    const user = await api<Account>('/v1/auth/me')
    store.updateUser(user)
    return user
  })

  handle('ms:auth:updateName', async (name: string) => {
    const user = await api<Account>('/v1/auth/me', { method: 'PATCH', body: { name } })
    store.updateUser(user)
    return user
  })

  // A new token comes back: the server signs the account out everywhere, this app included,
  // and signs this app straight back in.
  handle('ms:auth:changePassword', async (currentPassword: string, newPassword: string) =>
    accountOf(
      await api('/v1/auth/password', {
        method: 'POST',
        body: { current_password: currentPassword, new_password: newPassword },
      }),
      store.session()?.remember ?? false,
    ),
  )

  handle('ms:hotkeys:check', (accelerator: string) => checkHotkey(String(accelerator ?? '')))

  handle('ms:settings:get', () => store.settings())

  handle('ms:settings:save', (patch: Partial<ClientSettings>) => store.updateSettings(patch))

  handle('ms:serverUrl', () => getOrigin())

  // The session id, for the host to hand to whoever is joining. Done here rather than with the
  // web clipboard API, which refuses a window that is not focused -- and the overlay often is not.
  handle('ms:clipboard:write', (text: string) => clipboard.writeText(String(text ?? '')))

  // The title bar is drawn by the renderer (both windows are frameless), so its buttons land here.
  const sender = (event: Electron.IpcMainEvent) => BrowserWindow.fromWebContents(event.sender)
  ipcMain.on('ms:window:minimize', (event) => sender(event)?.minimize())
  ipcMain.on('ms:window:toggleMaximize', (event) => {
    const window = sender(event)
    if (window) window.isMaximized() ? window.unmaximize() : window.maximize()
  })
  ipcMain.on('ms:window:close', (event) => sender(event)?.close())
  // The transcript: the session window sends each line, the caption window shows them.
  ipcMain.on('ms:captions:push', (event, line: CaptionEvent) => {
    if (sender(event) !== sessionWindow() || !line || typeof line.text !== 'string') return
    captions.add(line)
    captionsWindow()?.webContents.send('ms:event:caption', line)
  })
  ipcMain.on('ms:captions:toggle', () => toggleCaptions())
  handle('ms:captions:snapshot', () => captions.snapshot())
  handle('ms:captions:isOpen', () => captionsWindow() !== null)

  // A shared session's chat: the session window owns the socket and sends what it hears, the chat
  // window shows it, and what is typed there goes back to the session window to send.
  const showChat = () => chatWindow()?.webContents.send('ms:event:chat', chat.snapshot())
  ipcMain.on('ms:chat:push', (event, messages: unknown) => {
    if (sender(event) !== sessionWindow()) return
    chat.add(messages)
    showChat()
  })
  ipcMain.on('ms:chat:context', (event, context: unknown) => {
    if (sender(event) !== sessionWindow() || !context || typeof context !== 'object') return
    chat.setContext(context)
    showChat()
  })
  ipcMain.on('ms:chat:send', (event, text: unknown) => {
    if (sender(event) !== chatWindow() || typeof text !== 'string' || !text.trim()) return
    sessionWindow()?.webContents.send('ms:event:chatSend', text)
  })
  ipcMain.on('ms:chat:toggle', () => {
    if (sessionWindow()) toggleChat()
  })
  handle('ms:chat:snapshot', () => chat.snapshot())
  handle('ms:chat:isOpen', () => chatWindow() !== null)

  ipcMain.on('ms:window:dragStart', (event) => {
    if (sender(event) === sessionWindow()) sessionDragStart()
  })
  ipcMain.on('ms:window:dragMove', (event) => {
    if (sender(event) === sessionWindow()) sessionDragMove()
  })
  ipcMain.on('ms:window:dragEnd', () => sessionDragEnd())
  // The session toolbar's switch. Remembered, so it is still on in the next session.
  handle('ms:window:setHiddenFromSharing', (hidden: boolean) => {
    const value = Boolean(hidden)
    store.updateSettings({ hideFromSharing: value })
    setHiddenFromSharing(value)
    return value
  })
  ipcMain.on('ms:window:setCollapsed', (event, collapsed: unknown) => {
    if (sender(event) === sessionWindow()) setSessionCollapsed(Boolean(collapsed))
  })

  handle('ms:sessions:list', (cursor?: string | null) => {
    const query = new URLSearchParams({ limit: '50' })
    if (cursor) query.set('cursor', cursor)
    return api<SessionsPage>(`/v1/sessions?${query.toString()}`)
  })

  handle('ms:sessions:delete', (id: string) =>
    api<void>(`/v1/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  )

  handle('ms:sessions:get', (id: string) =>
    api<SessionDetail>(`/v1/sessions/${encodeURIComponent(id)}`),
  )

  handle('ms:sessions:transcript', (id: string, after?: number | null) => {
    const query = new URLSearchParams({ limit: '500' })
    if (after != null) query.set('after_turn_no', String(after))
    return api<TranscriptPage>(`/v1/sessions/${encodeURIComponent(id)}/transcript?${query.toString()}`)
  })

  handle('ms:sessions:overview', (id: string) =>
    api<SessionOverview>(`/v1/sessions/${encodeURIComponent(id)}/overview`),
  )

  handle('ms:sessions:startOverview', (id: string, again?: boolean) =>
    api<SessionOverview>(`/v1/sessions/${encodeURIComponent(id)}/overview${again ? '?again=true' : ''}`, {
      method: 'POST',
    }),
  )

  // ---------------------------------------------------------------- profiles

  handle('ms:profiles:list', async () => (await api<{ profiles: Profile[] }>('/v1/profiles')).profiles)

  handle('ms:profiles:create', (input: ProfileInput) =>
    api<Profile>('/v1/profiles', { method: 'POST', body: input }),
  )

  handle('ms:profiles:update', (id: string, input: Partial<ProfileInput>) =>
    api<Profile>(`/v1/profiles/${encodeURIComponent(id)}`, { method: 'PATCH', body: input }),
  )

  handle('ms:profiles:delete', (id: string) =>
    api<void>(`/v1/profiles/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  )

  handle('ms:profiles:starter', () => store.starterPrompt())

  // ---------------------------------------------------------------- prompt sets (Pro and Max)

  handle(
    'ms:promptSets:list',
    async () => (await api<{ prompt_sets: PromptSet[] }>('/v1/prompt-sets')).prompt_sets,
  )

  handle('ms:promptSets:defaults', () =>
    api<Pick<PromptSet, 'answer_contract' | 'quick_contract'>>('/v1/prompt-sets/defaults'),
  )

  handle('ms:promptSets:create', (input: PromptSetInput) =>
    api<PromptSet>('/v1/prompt-sets', { method: 'POST', body: input }),
  )

  handle('ms:promptSets:update', (id: string, input: Partial<PromptSetInput>) =>
    api<PromptSet>(`/v1/prompt-sets/${encodeURIComponent(id)}`, { method: 'PATCH', body: input }),
  )

  handle('ms:promptSets:delete', (id: string) =>
    api<void>(`/v1/prompt-sets/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  )

  handle(
    'ms:promptSets:versions',
    async (id: string) =>
      (await api<{ versions: PromptSetVersion[] }>(`/v1/prompt-sets/${encodeURIComponent(id)}/versions`))
        .versions,
  )

  handle('ms:promptSets:restore', (id: string, versionId: string) =>
    api<PromptSet>(
      `/v1/prompt-sets/${encodeURIComponent(id)}/versions/${encodeURIComponent(versionId)}/restore`,
      { method: 'POST' },
    ),
  )

  // ---------------------------------------------------------------- the Interview Coach (Max)

  handle('ms:coach:list', async () => (await api<{ runs: CoachRunSummary[] }>('/v1/coach/runs')).runs)

  handle('ms:coach:get', (id: string) => api<CoachRun>(`/v1/coach/runs/${encodeURIComponent(id)}`))

  handle('ms:coach:create', (input: CoachRunInput) =>
    api<CoachRun>('/v1/coach/runs', { method: 'POST', body: input }),
  )

  handle('ms:coach:delete', (id: string) =>
    api<void>(`/v1/coach/runs/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  )

  handle('ms:coach:resume', (id: string) =>
    api<CoachRun>(`/v1/coach/runs/${encodeURIComponent(id)}/resume`, { method: 'POST' }),
  )

  handle('ms:coach:command', (id: string, command: CoachCommand) =>
    api<void>(`/v1/coach/runs/${encodeURIComponent(id)}/commands`, { method: 'POST', body: command }),
  )

  // The renderer opens the run's socket itself, like the session's: the URL and token come from
  // here, where the origin and the stored sign-in are.
  handle('ms:coach:streamConfig', (): CoachStreamConfig => ({
    url: streamUrlFor(getOrigin(), '/v1/coach/stream'),
    token: store.session()?.token ?? null,
  }))

  handle('ms:coach:importFile', (title: string) => pickAndRead(String(title || 'Import a file')))

  handle('ms:session:start', (options: StartSessionOptions) => {
    if (typeof options?.systemPrompt !== 'string' || !options.systemPrompt.trim()) {
      throw new ApiError(400, 'no_profile', 'pick a profile with a prompt before starting a session')
    }
    const promptSetId = typeof options.promptSetId === 'string' && options.promptSetId ? options.promptSetId : null
    const settings = store.updateSettings({ profileId: options.profileId, promptSetId: promptSetId ?? '' })
    // Minted once per session and re-sent on every reconnect, which is what lets the server
    // treat a dropped socket as the same meeting and keep the transcript behind it.
    current = {
      role: 'host',
      sessionId: randomUUID(),
      systemPrompt: options.systemPrompt,
      profileId: options.profileId,
      promptSetId,
      hostName: null,
    }
    captions.clear()
    chat.clear()
    toSession()
    registerHotkeys(settings.hotkeys)
  })

  // Join somebody else's session by the id their window copies. Looked up first, so a mistyped
  // or finished one is said on the dashboard rather than in an overlay opened for nothing.
  handle('ms:session:join', async (raw: string) => {
    const sessionId = normaliseSessionId(String(raw ?? ''))
    if (!looksLikeSessionId(sessionId)) {
      throw new ApiError(400, 'bad_session_id', 'that is not a session id: paste the one the host copied')
    }
    const room = await api<RoomInfo>(`/v1/rooms/${encodeURIComponent(sessionId)}`)
    current = {
      role: 'guest',
      sessionId,
      systemPrompt: '',
      profileId: null,
      promptSetId: null,
      hostName: room.host.name,
    }
    captions.clear()
    chat.clear()
    toSession()
    registerHotkeys(store.settings().hotkeys)
  })

  handle('ms:session:end', () => {
    // A guest's session is not in this account's list, so there is nothing to wait for.
    justEnded = current?.role === 'host' ? current.sessionId : null
    current = null
    globalShortcut.unregisterAll()
    toMain()
  })

  handle('ms:session:justEnded', () => {
    const sessionId = justEnded
    justEnded = null
    return sessionId
  })

  handle('ms:session:config', (): SessionConfig => {
    const settings = store.settings()
    const signedIn = store.session()
    // A window reloaded mid-session still gets a usable config: the session id is the one thing
    // that must not be re-minted, so an absent `current` is a new session rather than a crash.
    current ??= {
      role: 'host',
      sessionId: randomUUID(),
      systemPrompt: store.starterPrompt(),
      profileId: null,
      promptSetId: null,
      hostName: null,
    }
    return {
      role: current.role,
      streamUrl: streamUrlFor(),
      joinUrl: joinUrlFor(),
      hostName: current.hostName,
      token: signedIn?.token ?? null,
      sessionId: current.sessionId,
      systemPrompt: current.systemPrompt,
      profileId: current.profileId,
      promptSetId: current.promptSetId,
      hotkeys: settings.hotkeys,
      // Pinned, not detected: `auto` costs an extra encoder pass per utterance and can flip
      // between them. The server's own default is the same.
      language: 'en',
      captureMic: settings.captureMic,
      captureSpeaker: settings.captureSpeaker,
      wavMic: settings.wavMic,
      wavSpeaker: settings.wavSpeaker,
      wavMicDelayS: settings.wavMicDelayS,
    }
  })

  // ---------------------------------------------------------------- the ask's screenshot
  //
  // Null rather than an error when it cannot be taken: the ask still goes ahead, and the
  // server is told there is no screenshot so it stops waiting for one.

  handle('ms:screen:capture', () => captureScreen().catch(() => null))

  // ---------------------------------------------------------------- dev: WAV replay
  //
  // The GUI equivalent of the CLI's `--wav-mic/--wav-speaker`, and the only way to exercise this
  // client on a machine with no microphone and no loopback -- which includes every CI box and
  // the headless Linux host this was written on. Reading the file is here because the renderer
  // has no filesystem.

  handle('ms:dev:readWav', async (path: string) => {
    const bytes = await readFile(path)
    // A copy into a plain ArrayBuffer: a Buffer is a view into a shared pool, and structured
    // clone would carry the whole pool across.
    return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)
  })

  handle('ms:dev:pickWav', async () => {
    const result = await dialog.showOpenDialog({
      title: 'Pick a 16-bit PCM WAV to replay',
      filters: [{ name: 'WAV', extensions: ['wav'] }],
      properties: ['openFile'],
    } as Electron.OpenDialogOptions)
    return result.canceled ? null : (result.filePaths[0] ?? null)
  })
}

// ---------------------------------------------------------------- the hotkeys

/**
 * The session's hotkeys (`shared/hotkeys.ts`), registered globally while it runs, each sent to
 * the session window as `ms:event:hotkey` with its action.
 *
 * Global because of where the user's attention is: during the interview the focused window is
 * Teams or Zoom, not this overlay, so a key handled by the renderer would never arrive. A
 * registration can fail -- another app may own the combination -- and that is reported rather
 * than thrown: the buttons still work, and losing the session over a hotkey would be absurd.
 */
function registerHotkeys(hotkeys: Hotkeys): void {
  globalShortcut.unregisterAll()
  const taken = new Set<string>()
  for (const { action } of HOTKEY_ACTIONS) {
    const accelerator = hotkeys[action]
    // A key set twice keeps its first meaning. The settings page refuses that anyway.
    if (!accelerator || taken.has(accelerator.toLowerCase())) continue
    taken.add(accelerator.toLowerCase())
    registerHotkey(accelerator, action)
  }
}

function registerHotkey(accelerator: string, action: HotkeyAction): void {
  let registered = false
  try {
    registered = globalShortcut.register(accelerator, () => {
      const window = sessionWindow()
      if (!window) return
      window.webContents.send('ms:event:hotkey', action)
    })
  } catch {
    registered = false
  }
  if (!registered) {
    broadcast('ms:event:shortcut', { accelerator, registered: false })
  }
}

/**
 * Whether an accelerator can be registered right now, for the settings page: `invalid` when
 * Electron cannot parse it, `taken` when another app holds it. Tried and released at once; it
 * is only asked between sessions, when none of ours are registered.
 */
function checkHotkey(accelerator: string): 'ok' | 'taken' | 'invalid' {
  if (!accelerator) return 'ok'
  if (current && globalShortcut.isRegistered(accelerator)) return 'ok'
  try {
    if (!globalShortcut.register(accelerator, () => undefined)) return 'taken'
  } catch {
    return 'invalid'
  }
  globalShortcut.unregister(accelerator)
  return 'ok'
}

// ---------------------------------------------------------------- capture permissions

/**
 * Hand the renderer the meeting audio when it asks for a display-media stream.
 *
 * `audio: 'loopback'` is what makes this client possible without a virtual audio device: it is
 * the system output, the same thing the CLI captures through WASAPI loopback. It is a **Windows**
 * capability; elsewhere the request still succeeds and simply carries no audio track, and the
 * renderer degrades to mic-only and says so in the status line.
 *
 * A video track is requested because `getDisplayMedia` requires one; the renderer stops it
 * immediately. Nothing here captures the screen -- `desktopCapturer` is the only way to name a
 * source for the audio to come from.
 */
function serveLoopbackAudio(): void {
  session.defaultSession.setDisplayMediaRequestHandler(
    (_request, callback) => {
      desktopCapturer
        .getSources({ types: ['screen'], fetchWindowIcons: false })
        .then((sources) => {
          const display = sources[0]
          if (!display) {
            // No screen to hang the request on (a headless box). An empty response is a clean
            // refusal, which the renderer reads as "no meeting audio here".
            callback({})
            return
          }
          callback({ video: display, audio: 'loopback' })
        })
        .catch(() => callback({}))
    },
    // The system picker would ask the user which window to share, which is the wrong question:
    // there is nothing to pick, the audio is the whole output.
    { useSystemPicker: false },
  )

  // The microphone, for this app's own windows only.
  session.defaultSession.setPermissionRequestHandler((_contents, permission, done) => {
    done(permission === 'media')
  })
}

// ---------------------------------------------------------------- lifecycle

app.whenReady().then(() => {
  store.load()
  setHiddenFromSharing(store.settings().hideFromSharing)
  setBearer(store.session()?.token ?? null)
  // Any 401 ends the session: the server revokes tokens on logout, on a password change, on a
  // demotion and when an account is deleted, so the request that discovers it has to act.
  setUnauthorizedHandler(() => {
    store.setSession(null)
    setBearer(null)
    broadcast('ms:event:signedOut')
  })

  // A sign-in an older build left on disk without "remember me": revoked, not just forgotten.
  const forgotten = store.takeForgottenToken()
  if (forgotten) void revoke(forgotten)

  register()
  serveLoopbackAudio()
  openMain()

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) openMain()
  })
})

app.on('window-all-closed', () => {
  // macOS keeps an app alive with no windows; everywhere else closing the last window is
  // quitting, and an invisible process holding a global hotkey is the worst of both.
  if (process.platform !== 'darwin') app.quit()
})

/**
 * Quitting signs out a sign-in that was not remembered: the token is revoked on the server, not
 * only dropped here, so it is dead rather than valid for the rest of its twelve hours. Held up
 * for at most REVOKE_ON_QUIT_MS -- an unreachable server must not stop the app closing.
 */
const REVOKE_ON_QUIT_MS = 1500
let signingOutToQuit = false

app.on('before-quit', (event) => {
  const stored = store.session()
  if (signingOutToQuit || !stored || stored.remember) return
  event.preventDefault()
  signingOutToQuit = true
  store.setSession(null)
  setBearer(null)
  void Promise.race([
    revoke(stored.token),
    new Promise((resolve) => setTimeout(resolve, REVOKE_ON_QUIT_MS)),
  ]).finally(() => app.quit())
})

/** Revoke a token on the server, best effort: a failure costs nothing but its expiry. */
async function revoke(token: string): Promise<void> {
  await api('/v1/auth/logout', { method: 'POST', token, anonymous: true }).catch(() => undefined)
}

app.on('will-quit', () => {
  globalShortcut.unregisterAll()
})
