/**
 * The bridge. Everything the renderer can do that a web page could not.
 *
 * A fixed list of functions rather than a generic `invoke(channel, ...)`: the point of context
 * isolation is that the web context cannot name a channel the main process did not mean to
 * expose, and a pass-through would hand that back.
 *
 * Errors cross as envelopes (see `handle` in `src/main/index.ts`) and are thrown here as
 * `ApiError`, so a page can branch on `error.code` -- `duplicate_email`, `signup_disabled`,
 * `unreachable` -- exactly as the dashboard's pages do on the same codes.
 */

import { contextBridge, ipcRenderer } from 'electron'

import type { HotkeyAction } from '@shared/hotkeys'
import type { ChatMessage, CoachCommand } from '@shared/protocol'
import type {
  Account,
  CaptionEvent,
  CaptionSnapshot,
  ChatContext,
  ChatSnapshot,
  ApiErrorShape,
  ClientSettings,
  CoachRun,
  CoachRunInput,
  CoachRunSummary,
  CoachStreamConfig,
  Health,
  ImportedFile,
  Profile,
  ProfileInput,
  PromptSet,
  PromptSetInput,
  PromptSetVersion,
  SessionConfig,
  SessionDetail,
  SessionOverview,
  SessionsPage,
  SignUpResult,
  StartSessionOptions,
  TranscriptPage,
} from '@shared/types'

export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly retryAfterS?: number

  constructor(shape: ApiErrorShape) {
    super(shape.message)
    this.name = 'ApiError'
    this.status = shape.status
    this.code = shape.code
    this.retryAfterS = shape.retryAfterS
  }
}

type Envelope<T> = { ok: true; value: T } | { ok: false; error: ApiErrorShape }

async function invoke<T>(channel: string, ...args: unknown[]): Promise<T> {
  const result = (await ipcRenderer.invoke(channel, ...args)) as Envelope<T>
  if (!result.ok) throw new ApiError(result.error)
  return result.value
}

/** `on(...)` returns its own unsubscribe, which is what a React effect needs back. */
function on(channel: string, listener: (payload?: unknown) => void): () => void {
  const wrapped = (_event: unknown, payload?: unknown) => listener(payload)
  ipcRenderer.on(channel, wrapped as never)
  return () => ipcRenderer.removeListener(channel, wrapped as never)
}

const bridge = {
  health: () => invoke<Health>('ms:health'),
  /** The fixed API origin, for display. */
  serverUrl: () => invoke<string>('ms:serverUrl'),
  /** Put text on the clipboard, focused or not. */
  copy: (text: string) => invoke<void>('ms:clipboard:write', text),

  /** For the renderer-drawn title bar: every window is frameless. */
  window: {
    minimize: () => ipcRenderer.send('ms:window:minimize'),
    toggleMaximize: () => ipcRenderer.send('ms:window:toggleMaximize'),
    close: () => ipcRenderer.send('ms:window:close'),
    /** Keep the session, caption and chat windows out of screen sharing and recordings, or not. Remembered. */
    setHiddenFromSharing: (hidden: boolean) => invoke<boolean>('ms:window:setHiddenFromSharing', hidden),
    /** The overlay only: shrink to the header, or open back up. */
    setCollapsed: (collapsed: boolean) => ipcRenderer.send('ms:window:setCollapsed', collapsed),
    /** The overlay only: move the window with the cursor, from a press anywhere on the page. */
    dragStart: () => ipcRenderer.send('ms:window:dragStart'),
    dragMove: () => ipcRenderer.send('ms:window:dragMove'),
    dragEnd: () => ipcRenderer.send('ms:window:dragEnd'),
    onMaximized: (listener: (maximized: boolean) => void) =>
      on('ms:event:maximized', (payload) => listener(Boolean(payload))),
  },

  auth: {
    /** `remember`: stay signed in across launches. Otherwise until the app quits. */
    signIn: (email: string, password: string, remember: boolean) =>
      invoke<Account>('ms:auth:signIn', email, password, remember),
    /** Signed in, or `approvalRequired` with no session when an admin has to approve it first. */
    signUp: (email: string, name: string, password: string, remember: boolean) =>
      invoke<SignUpResult>('ms:auth:signUp', email, name, password, remember),
    signOut: () => invoke<void>('ms:auth:signOut'),
    /** Whoever this install is signed in as, from the stored (unexpired) token. */
    current: () => invoke<Account | null>('ms:auth:session'),
    /** The signed-in account as the server has it now, its plan included. */
    refresh: () => invoke<Account>('ms:auth:refresh'),
    /** Rename the signed-in account. */
    updateName: (name: string) => invoke<Account>('ms:auth:updateName', name),
    /**
     * Change the password, given the current one (`wrong_password` when it is not). Signs the
     * account out everywhere else; this app stays signed in.
     */
    changePassword: (currentPassword: string, newPassword: string) =>
      invoke<Account>('ms:auth:changePassword', currentPassword, newPassword),
  },

  hotkeys: {
    /** Whether a hotkey can be registered: `taken` when another app holds it. */
    check: (accelerator: string) => invoke<'ok' | 'taken' | 'invalid'>('ms:hotkeys:check', accelerator),
  },

  settings: {
    get: () => invoke<ClientSettings>('ms:settings:get'),
    save: (patch: Partial<ClientSettings>) => invoke<ClientSettings>('ms:settings:save', patch),
  },

  sessions: {
    list: (cursor?: string | null) => invoke<SessionsPage>('ms:sessions:list', cursor ?? null),
    remove: (id: string) => invoke<void>('ms:sessions:delete', id),
    get: (id: string) => invoke<SessionDetail>('ms:sessions:get', id),
    transcript: (id: string, after?: number | null) =>
      invoke<TranscriptPage>('ms:sessions:transcript', id, after ?? null),
    /** The session's overview, as far as it has got. */
    overview: (id: string) => invoke<SessionOverview>('ms:sessions:overview', id),
    /**
     * Have the server write the overview of an ended session, unless it has one or is writing
     * it; `again` writes a new one over a finished one.
     */
    startOverview: (id: string, again = false) =>
      invoke<SessionOverview>('ms:sessions:startOverview', id, again),
  },

  /** Your saved role prompts; a session starts with one of them. */
  profiles: {
    list: () => invoke<Profile[]>('ms:profiles:list'),
    create: (input: ProfileInput) => invoke<Profile>('ms:profiles:create', input),
    update: (id: string, input: Partial<ProfileInput>) => invoke<Profile>('ms:profiles:update', id, input),
    remove: (id: string) => invoke<void>('ms:profiles:delete', id),
    /** The text a first profile starts from. */
    starter: () => invoke<string>('ms:profiles:starter'),
  },

  /** Your own answer prompts, under tag names. Pro and Max plans only (`plan_required` else). */
  promptSets: {
    list: () => invoke<PromptSet[]>('ms:promptSets:list'),
    /** The server's two prompts as they are now: what a new set starts from. */
    defaults: () =>
      invoke<Pick<PromptSet, 'answer_contract' | 'quick_contract'>>('ms:promptSets:defaults'),
    create: (input: PromptSetInput) => invoke<PromptSet>('ms:promptSets:create', input),
    update: (id: string, input: Partial<PromptSetInput>) =>
      invoke<PromptSet>('ms:promptSets:update', id, input),
    remove: (id: string) => invoke<void>('ms:promptSets:delete', id),
    /** Every saved state of a set, newest first. Empty until it is first changed. */
    versions: (id: string) => invoke<PromptSetVersion[]>('ms:promptSets:versions', id),
    /** Put a set back as a version had it. The restore is itself a version. */
    restore: (id: string, versionId: string) => invoke<PromptSet>('ms:promptSets:restore', id, versionId),
  },

  /**
   * The Interview Coach (Max only; `plan_required` else): grades an interview, replays it
   * through a prompt set and offers a verified rewrite of the set.
   */
  coach: {
    list: () => invoke<CoachRunSummary[]>('ms:coach:list'),
    get: (id: string) => invoke<CoachRun>('ms:coach:get', id),
    /** `run_active`, `daily_limit`, `coach_unavailable`, `bad_transcript` are the codes to expect. */
    create: (input: CoachRunInput) => invoke<CoachRun>('ms:coach:create', input),
    remove: (id: string) => invoke<void>('ms:coach:delete', id),
    /** Carry on an interrupted or failed run from where it stopped. */
    resume: (id: string) => invoke<CoachRun>('ms:coach:resume', id),
    /** Tell a running run something; `not_running` or `bad_command` when it cannot take it. */
    command: (id: string, command: CoachCommand) => invoke<void>('ms:coach:command', id, command),
    /** Where the run's event socket is, and the token its hello carries. */
    streamConfig: () => invoke<CoachStreamConfig>('ms:coach:streamConfig'),
    /** Pick a text, Word or PDF file and read it as text; null when cancelled. */
    importFile: (title: string) => invoke<ImportedFile | null>('ms:coach:importFile', title),
  },

  session: {
    start: (options: StartSessionOptions) => invoke<void>('ms:session:start', options),
    /**
     * Join somebody else's session by its id: see what they see, and have their window do what
     * you press. `unknown_session` when there is no live one with that id.
     */
    join: (sessionId: string) => invoke<void>('ms:session:join', sessionId),
    end: () => invoke<void>('ms:session:end'),
    config: () => invoke<SessionConfig>('ms:session:config'),
    /** The `session_id` of the session that just ended, once, so the main window can wait for it. */
    justEnded: () => invoke<string | null>('ms:session:justEnded'),
  },

  /** The live transcript, shown in its own window. */
  captions: {
    /** From the session window: one transcript line as it arrives. */
    push: (line: CaptionEvent) => ipcRenderer.send('ms:captions:push', line),
    /** Open the caption window, or close it. */
    toggle: () => ipcRenderer.send('ms:captions:toggle'),
    snapshot: () => invoke<CaptionSnapshot>('ms:captions:snapshot'),
    isOpen: () => invoke<boolean>('ms:captions:isOpen'),
    onLine: (listener: (line: CaptionEvent) => void) =>
      on('ms:event:caption', (payload) => listener(payload as CaptionEvent)),
    onOpen: (listener: (open: boolean) => void) =>
      on('ms:event:captionsOpen', (payload) => listener(Boolean(payload))),
  },

  /** A shared session's chat, shown in its own window. */
  chat: {
    /** From the session window: messages it was sent, live or a history to merge. */
    push: (messages: ChatMessage[]) => ipcRenderer.send('ms:chat:push', messages),
    /** From the session window: who is chatting, and whether a message can be sent now. */
    setContext: (context: ChatContext) => ipcRenderer.send('ms:chat:context', context),
    /** From the chat window: a message to send. The session window sends it. */
    send: (text: string) => ipcRenderer.send('ms:chat:send', text),
    /** In the session window: a message typed in the chat window, to send. */
    onSend: (listener: (text: string) => void) => on('ms:event:chatSend', (payload) => listener(String(payload))),
    /** Open the chat window, or close it. */
    toggle: () => ipcRenderer.send('ms:chat:toggle'),
    snapshot: () => invoke<ChatSnapshot>('ms:chat:snapshot'),
    isOpen: () => invoke<boolean>('ms:chat:isOpen'),
    onChange: (listener: (snapshot: ChatSnapshot) => void) =>
      on('ms:event:chat', (payload) => listener(payload as ChatSnapshot)),
    onOpen: (listener: (open: boolean) => void) => on('ms:event:chatOpen', (payload) => listener(Boolean(payload))),
  },

  /** The screen under the cursor, for the ask it is sent with. Null when it cannot be taken. */
  screen: {
    capture: () => invoke<string | null>('ms:screen:capture'),
  },

  dev: {
    readWav: (path: string) => invoke<ArrayBuffer>('ms:dev:readWav', path),
    pickWav: () => invoke<string | null>('ms:dev:pickWav'),
  },

  /** A session hotkey fired (see `shared/hotkeys.ts`), with its action. */
  onHotkey: (listener: (action: HotkeyAction) => void) =>
    on('ms:event:hotkey', (payload) => listener(payload as HotkeyAction)),
  /** A 401 anywhere: the stored session is already gone by the time this arrives. */
  onSignedOut: (listener: () => void) => on('ms:event:signedOut', listener),
  /** `{accelerator, registered}` -- sent only when the registration failed. */
  onShortcut: (listener: (payload: { accelerator: string; registered: boolean }) => void) =>
    on('ms:event:shortcut', (payload) => listener(payload as { accelerator: string; registered: boolean })),
}

export type MsBridge = typeof bridge

contextBridge.exposeInMainWorld('ms', bridge)
