/**
 * The dashboard: your past sessions, the system prompt, and the button that starts a meeting.
 *
 * Three things on one screen because they are the three things you do before an interview, in
 * order: check the server recorded the last one, write who you are and what you are going for,
 * and press start.
 *
 * The system prompt is the interesting one. In `client_cli` it is a constant in `config.py` --
 * the part only the candidate knows, edited by hand before the interview. Here it is a field,
 * saved per install, and sent with every ask of the session that follows.
 */

import { useCallback, useEffect, useState } from 'react'

import { DEFAULT_SYSTEM_PROMPT } from '@shared/prompt'
import type { Account, ClientSettings, SessionRow } from '@shared/types'

import { Banner, Button, Field, Spinner, inputStyles, messageOf } from '../ui'

/** Development affordances are offered only where there is nothing to capture; see below. */
const DEV = import.meta.env.DEV

export function Dashboard({ user, onSignOut }: { user: Account; onSignOut: () => void }) {
  const [settings, setSettings] = useState<ClientSettings | null>(null)
  const [prompt, setPrompt] = useState('')
  const [sessions, setSessions] = useState<SessionRow[] | null>(null)
  const [cursor, setCursor] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [listError, setListError] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)

  useEffect(() => {
    void window.ms.settings.get().then((stored) => {
      setSettings(stored)
      setPrompt(stored.systemPrompt)
    })
  }, [])

  const loadSessions = useCallback(async (after: string | null = null) => {
    try {
      const page = await window.ms.sessions.list(after)
      setSessions((previous) => (after && previous ? [...previous, ...page.sessions] : page.sessions))
      setCursor(page.next_cursor)
      setListError(null)
    } catch (cause) {
      // A server with no Postgres answers 503 here and says so, which is a fact about the
      // server rather than a failure of this screen -- so it is shown beside the list and the
      // rest of the page keeps working. You can still run a session; it just is not recorded.
      setListError(messageOf(cause))
    }
  }, [])

  useEffect(() => {
    void loadSessions()
  }, [loadSessions])

  const start = async () => {
    setStarting(true)
    setError(null)
    try {
      await window.ms.session.start({ systemPrompt: prompt })
      // No navigation here: the main process opens the overlay and closes this window.
    } catch (cause) {
      setError(messageOf(cause))
      setStarting(false)
    }
  }

  const remove = async (id: string) => {
    try {
      await window.ms.sessions.remove(id)
      setSessions((previous) => previous?.filter((row) => row.id !== id) ?? null)
    } catch (cause) {
      setListError(messageOf(cause))
    }
  }

  const signOut = async () => {
    await window.ms.auth.signOut()
    onSignOut()
  }

  if (!settings) {
    return (
      <div className="flex h-full items-center justify-center">
        <Spinner label="loading your settings" />
      </div>
    )
  }

  return (
    <div className="flex h-full flex-col">
      <header className="flex items-center justify-between border-b border-slate-800 px-6 py-3">
        <div>
          <h1 className="text-sm font-semibold">meeting-support</h1>
          <p className="font-mono text-xs text-slate-500">
            {user.email} · {settings.serverUrl}
          </p>
        </div>
        <Button onClick={signOut}>Sign out</Button>
      </header>

      <div className="grid min-h-0 flex-1 grid-cols-5 gap-6 p-6">
        <section className="col-span-3 flex min-h-0 flex-col">
          <div className="mb-2 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-300">Your sessions</h2>
            <Button onClick={() => void loadSessions()}>Refresh</Button>
          </div>

          {listError ? <Banner kind="warning">{listError}</Banner> : null}

          <div className="mt-2 min-h-0 flex-1 overflow-y-auto rounded border border-slate-800">
            {sessions === null ? (
              <p className="p-4">
                <Spinner label="loading your sessions" />
              </p>
            ) : sessions.length === 0 ? (
              <p className="p-4 text-sm text-slate-500">
                Nothing recorded yet. A session shows up here once it has started -- and it is
                recorded only if the server has a database.
              </p>
            ) : (
              <ul className="divide-y divide-slate-800">
                {sessions.map((row) => (
                  <li key={row.id} className="flex items-center justify-between gap-3 px-4 py-3">
                    <div className="min-w-0">
                      <p className="truncate text-sm">
                        {new Date(row.started_at).toLocaleString()}
                        {row.live ? (
                          <span className="ml-2 rounded bg-emerald-900/70 px-1.5 py-0.5 text-xs text-emerald-300">
                            live
                          </span>
                        ) : null}
                      </p>
                      <p className="font-mono text-xs text-slate-500">
                        {row.turn_count} turns · {row.asks} asks · {row.connections} connections
                      </p>
                    </div>
                    <Button variant="danger" onClick={() => void remove(row.id)}>
                      Delete
                    </Button>
                  </li>
                ))}
              </ul>
            )}
          </div>

          {cursor ? (
            <div className="mt-2">
              <Button onClick={() => void loadSessions(cursor)}>Load older</Button>
            </div>
          ) : null}
        </section>

        <section className="col-span-2 flex min-h-0 flex-col gap-4">
          <div className="flex min-h-0 flex-1 flex-col">
            <Field
              label="System prompt"
              hint="Who you are and what role you are going for. Sent with every ask; the server appends its own formatting contract after it."
            >
              <textarea
                className={`${inputStyles} min-h-[220px] flex-1 resize-none font-mono text-xs leading-relaxed`}
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                spellCheck={false}
              />
            </Field>
            <button
              type="button"
              className="mt-1 self-start text-xs text-slate-500 underline hover:text-slate-300"
              onClick={() => setPrompt(DEFAULT_SYSTEM_PROMPT)}
            >
              Reset to the default prompt
            </button>
          </div>

          {DEV ? <DevPanel settings={settings} onChange={setSettings} /> : null}

          {error ? <Banner kind="error">{error}</Banner> : null}

          <Button variant="primary" className="py-2.5" onClick={() => void start()} disabled={starting}>
            {starting ? 'Starting…' : 'Start session'}
          </Button>
          <p className="text-xs text-slate-500">
            Starting closes this window and leaves the answer panel on top of your meeting. Press{' '}
            <span className="font-mono text-slate-400">{settings.askShortcut}</span> to ask what to
            say.
          </p>
        </section>
      </div>
    </div>
  )
}

/**
 * WAV replay, in development only.
 *
 * The CLI has `--wav-mic/--wav-speaker` for the same reason: on a machine with no microphone and
 * no loopback -- a CI box, a headless Linux host -- this is the only way to exercise the real
 * pipeline rather than a mock of it. It is hidden from a packaged build because a "pretend to be
 * a microphone" control is confusing to anybody who did not come here looking for it.
 */
function DevPanel({
  settings,
  onChange,
}: {
  settings: ClientSettings
  onChange: (next: ClientSettings) => void
}) {
  const pick = async (key: 'wavMic' | 'wavSpeaker') => {
    const path = await window.ms.dev.pickWav()
    if (path) onChange(await window.ms.settings.save({ [key]: path }))
  }
  const clear = async () => onChange(await window.ms.settings.save({ wavMic: '', wavSpeaker: '' }))

  return (
    <div className="space-y-2 rounded border border-dashed border-slate-700 p-3">
      <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
        Development: replay WAV files
      </p>
      {(
        [
          ['wavSpeaker', 'They (meeting audio)'],
          ['wavMic', 'You (microphone)'],
        ] as const
      ).map(([key, label]) => (
        <div key={key} className="flex items-center gap-2">
          <Button onClick={() => void pick(key)}>{label}</Button>
          <span className="truncate font-mono text-xs text-slate-500">
            {settings[key] || 'device'}
          </span>
        </div>
      ))}
      <Button onClick={() => void clear()}>Use real devices</Button>
    </div>
  )
}
