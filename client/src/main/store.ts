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
 * `expiresAt` is stored with it and checked on load, so a token the server would reject is never
 * presented: the client knows it is signed out before it asks. The server still decides, every
 * request -- this is what stops the first launch of the morning being four 401s.
 */

import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

import { app, safeStorage } from 'electron'

import { DEFAULT_SYSTEM_PROMPT } from '@shared/prompt'
import type { Account, ClientSettings } from '@shared/types'

export interface StoredSession {
  token: string
  expiresAt: string
  user: Account
}

interface Persisted {
  settings: ClientSettings
  session: {
    /** Base64 of the `safeStorage` ciphertext, or the bare token when it is unavailable. */
    token: string
    encrypted: boolean
    expiresAt: string
    user: Account
  } | null
}

/** The default an older build saved into every settings file; moved to the new one on load. */
const OLD_ASK_SHORTCUT = 'CommandOrControl+Shift+Space'

export const DEFAULT_SETTINGS: ClientSettings = {
  profileId: '',
  // Not a bare key: the window is not focused during a meeting -- the meeting app is -- so this
  // is registered globally, and a global binding has to be one nothing else wants.
  askShortcut: 'Control+Space',
  // The ask key plus Shift: answer from what is on screen (a coding problem, code, a slide).
  screenAskShortcut: 'Control+Shift+Space',
  // The ask key plus Alt: add the screen to the queue the next screen ask sends, without asking.
  screenCaptureShortcut: 'Control+Alt+Space',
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
      ...stored
    } = (parsed.settings ?? {}) as Partial<ClientSettings> & {
      serverUrl?: string
      systemPrompt?: string
    }
    // The whole settings object is saved, so the old default hotkey sits in every existing
    // file. It is not a choice anyone made, so it follows the new default.
    if (stored.askShortcut === OLD_ASK_SHORTCUT) delete stored.askShortcut
    state = {
      settings: { ...DEFAULT_SETTINGS, ...stored },
      session: parsed.session ?? null,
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
  writeFileSync(temp, JSON.stringify(state, null, 2), { mode: 0o600 })
  // Rename, so a crash mid-write cannot leave a truncated file that logs somebody out.
  renameSync(temp, file)
}

export function settings(): ClientSettings {
  return { ...state.settings }
}

export function updateSettings(patch: Partial<ClientSettings>): ClientSettings {
  state.settings = { ...state.settings, ...patch }
  save()
  return settings()
}

export function session(): StoredSession | null {
  const stored = state.session
  if (!stored) return null
  // An expired token authenticates nobody; presenting it would just be a 401.
  if (new Date(stored.expiresAt).getTime() <= Date.now()) return null
  const token = decryptToken(stored)
  return token ? { token, expiresAt: stored.expiresAt, user: stored.user } : null
}

export function setSession(next: StoredSession | null): void {
  if (next === null) {
    state.session = null
  } else {
    state.session = { ...encryptToken(next.token), expiresAt: next.expiresAt, user: next.user }
  }
  save()
}

function encryptToken(token: string): { token: string; encrypted: boolean } {
  if (safeStorage.isEncryptionAvailable()) {
    return { token: safeStorage.encryptString(token).toString('base64'), encrypted: true }
  }
  if (!warnedAboutPlaintext) {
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
