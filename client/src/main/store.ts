/**
 * What this install remembers between launches: the settings, and the signed-in session.
 *
 * One JSON file in `app.getPath('userData')`, written synchronously. There is no `electron-store`
 * dependency because there is nothing here that a read, a merge and a write do not cover, and a
 * settings file is the last thing that should have a migration story of its own.
 *
 * **The token is encrypted where the OS can do it.** `safeStorage` is backed by the Keychain on
 * macOS, DPAPI on Windows and the desktop keyring on Linux, so on a real user's machine the
 * token on disk is not readable by another account. Where it is unavailable -- a Linux box with
 * no keyring, which is exactly where this gets developed -- it falls back to plaintext and says
 * so once, rather than refusing to stay signed in. The token is a 12-hour bearer credential for
 * a transcript store, which is worth protecting and is not worth losing a working client over.
 *
 * **Only a remembered sign-in reaches the disk.** "Remember me" on the sign-in page decides it:
 * unticked, which is the default, the token is held in memory alone and revoked when the app
 * quits, so the next launch starts at the sign-in page. A file from an older build, which saved
 * every sign-in, has no `remember` on it and is treated the same way.
 *
 * `expiresAt` is stored with it and checked on load, so a token the server would reject is never
 * presented: the client knows it is signed out before it asks. The server still decides, every
 * request -- this is what stops the first launch of the morning being four 401s.
 */

import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

import { app, safeStorage } from 'electron'

import { DEFAULT_HOTKEYS, withDefaults, type Hotkeys } from '@shared/hotkeys'
import { DEFAULT_SYSTEM_PROMPT } from '@shared/prompt'
import type { Account, ClientSettings } from '@shared/types'

export interface StoredSession {
  token: string
  expiresAt: string
  user: Account
  /** "Remember me": kept on disk across launches. Otherwise memory only, and revoked on quit. */
  remember: boolean
}

interface Persisted {
  settings: ClientSettings
  session: {
    /** Base64 of the `safeStorage` ciphertext, or the bare token when it is unavailable. */
    token: string
    encrypted: boolean
    expiresAt: string
    user: Account
    remember?: boolean
  } | null
}

/** The default an older build saved into every settings file; moved to the new one on load. */
const OLD_ASK_SHORTCUT = 'CommandOrControl+Shift+Space'

/** Where older builds kept three of the hotkeys, before the table; read once and moved into it. */
interface LegacyShortcuts {
  askShortcut?: string
  screenAskShortcut?: string
  screenCaptureShortcut?: string
}

export const DEFAULT_SETTINGS: ClientSettings = {
  profileId: '',
  promptSetId: '',
  // Registered globally while a session runs; see `shared/hotkeys.ts` for the defaults.
  hotkeys: { ...DEFAULT_HOTKEYS },
  captureMic: true,
  captureSpeaker: true,
  wavMic: '',
  wavSpeaker: '',
  wavMicDelayS: 2,
  hideFromSharing: false,
}

let file = ''
let state: Persisted = { settings: { ...DEFAULT_SETTINGS }, session: null }
let warnedAboutPlaintext = false
/** A sign-in found on disk that was not remembered, for the main process to revoke. */
let forgotten: string | null = null
/** The text a new profile starts from. */
export function starterPrompt(): string {
  return DEFAULT_SYSTEM_PROMPT
}

export function load(): void {
  file = join(app.getPath('userData'), 'client.json')
  if (!existsSync(file)) return
  try {
    const parsed = JSON.parse(readFileSync(file, 'utf8')) as Partial<Persisted>
    // Merged over the defaults, so a settings file written by an older build is missing keys
    // rather than broken by them.
    // `serverUrl` is dropped: older builds stored one, and the server is now fixed.
    // `systemPrompt` is dropped too: older builds kept one prompt here, which profiles have
    // replaced. It used to seed the first profile, but it carried the answering rules the
    // server now owns, so a new profile starts from the default instead.
    const {
      serverUrl: _dropped,
      systemPrompt: _legacyPrompt,
      askShortcut,
      screenAskShortcut,
      screenCaptureShortcut,
      ...stored
    } = (parsed.settings ?? {}) as Partial<ClientSettings> &
      LegacyShortcuts & {
        serverUrl?: string
        systemPrompt?: string
      }
    // The table wins; a file from before it had the three keys as fields of their own. The
    // whole settings object was saved, so an old default sits in every such file -- not a
    // choice anyone made, so it follows the new default.
    const legacy: Partial<Hotkeys> = {}
    if (typeof askShortcut === 'string' && askShortcut !== OLD_ASK_SHORTCUT) legacy.ask = askShortcut
    if (typeof screenAskShortcut === 'string') legacy.askScreen = screenAskShortcut
    if (typeof screenCaptureShortcut === 'string') legacy.capture = screenCaptureShortcut
    const onDisk = parsed.session ?? null
    state = {
      settings: {
        ...DEFAULT_SETTINGS,
        ...stored,
        hotkeys: withDefaults({ ...legacy, ...(stored.hotkeys ?? {}) }),
      },
      session: onDisk?.remember === true ? onDisk : null,
    }
    if (onDisk && onDisk.remember !== true) {
      // Saved by an older build, which kept every sign-in: this launch starts signed out, and
      // the token is handed over to be revoked rather than left valid until it expires.
      forgotten = decryptToken(onDisk)
      save()
    }
  } catch {
    // Unparseable, half-written, or from a future build. Defaults and signed out is the safe
    // read; the file is overwritten on the next save.
    state = { settings: { ...DEFAULT_SETTINGS }, session: null }
  }
}

function save(): void {
  const temp = `${file}.tmp`
  mkdirSync(dirname(file), { recursive: true })
  // A sign-in that is not remembered stays in memory.
  const onDisk: Persisted = { ...state, session: state.session?.remember ? state.session : null }
  writeFileSync(temp, JSON.stringify(onDisk, null, 2), { mode: 0o600 })
  // Rename, so a crash mid-write cannot leave a truncated file that logs somebody out.
  renameSync(temp, file)
}

export function settings(): ClientSettings {
  return { ...state.settings, hotkeys: { ...state.settings.hotkeys } }
}

export function updateSettings(patch: Partial<ClientSettings>): ClientSettings {
  state.settings = { ...state.settings, ...patch }
  // Never partial: the renderer may send a table missing an action it does not know about.
  if (patch.hotkeys) state.settings.hotkeys = withDefaults(patch.hotkeys)
  save()
  return settings()
}

/** The signed-in account changed (its name), keeping the token it is signed in with. */
export function updateUser(user: Account): void {
  const stored = session()
  if (stored) setSession({ ...stored, user })
}

export function session(): StoredSession | null {
  const stored = state.session
  if (!stored) return null
  // An expired token authenticates nobody; presenting it would just be a 401.
  if (new Date(stored.expiresAt).getTime() <= Date.now()) return null
  const token = decryptToken(stored)
  return token
    ? { token, expiresAt: stored.expiresAt, user: stored.user, remember: stored.remember === true }
    : null
}

/** The token of a sign-in found on disk but not remembered, once, so it can be revoked. */
export function takeForgottenToken(): string | null {
  const token = forgotten
  forgotten = null
  return token
}

export function setSession(next: StoredSession | null): void {
  if (next === null) {
    state.session = null
  } else {
    state.session = {
      ...encryptToken(next.token, next.remember),
      expiresAt: next.expiresAt,
      user: next.user,
      remember: next.remember,
    }
  }
  save()
}

function encryptToken(token: string, toDisk: boolean): { token: string; encrypted: boolean } {
  if (safeStorage.isEncryptionAvailable()) {
    return { token: safeStorage.encryptString(token).toString('base64'), encrypted: true }
  }
  if (toDisk && !warnedAboutPlaintext) {
    warnedAboutPlaintext = true
    console.warn(
      'no OS keyring is available, so the bearer token is stored in plaintext in ' +
        `${file}. It expires on its own; sign out to revoke it now.`,
    )
  }
  return { token, encrypted: false }
}

function decryptToken(stored: NonNullable<Persisted['session']>): string | null {
  if (!stored.encrypted) return stored.token
  try {
    return safeStorage.decryptString(Buffer.from(stored.token, 'base64'))
  } catch {
    // A keyring that has gone away, or a file copied to another machine. Signed out, which is
    // recoverable with a password, rather than an unhandled throw at startup.
    return null
  }
}
