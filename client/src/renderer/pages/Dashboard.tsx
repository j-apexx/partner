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

import { Banner, Button, Card, Dot, Spinner, TitleBar, inputStyles, messageOf } from '../ui'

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
      <div className="flex h-full flex-col">
        <TitleBar />
        <div className="flex flex-1 items-center justify-center">
          <Spinner label="Loading" />
        </div>
      </div>
    )
  }

  return (
    <div className="flex h-full flex-col">
      <TitleBar>
        <span className="flex items-center gap-2 rounded-full bg-white/[0.04] py-1 pl-1 pr-3 text-xs text-zinc-300 ring-1 ring-inset ring-white/[0.06]">
          <span className="flex h-5 w-5 items-center justify-center rounded-full bg-accent-500/20 text-[10px] font-semibold uppercase text-accent-300">
            {(user.name || user.email).slice(0, 1)}
          </span>
          {user.email}
        </span>
        <Button variant="subtle" size="sm" onClick={() => void signOut()}>
          Sign out
        </Button>
      </TitleBar>

      <div className="grid min-h-0 flex-1 grid-cols-5 gap-5 p-5">
        <section className="col-span-3 flex min-h-0 flex-col">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h2 className="text-[15px] font-semibold tracking-tight">Sessions</h2>
              <p className="text-xs text-zinc-500">Your recorded meetings</p>
            </div>
            <Button variant="subtle" size="sm" onClick={() => void loadSessions()}>
              <RefreshIcon />
              Refresh
            </Button>
          </div>

          {listError ? (
            <div className="mb-3">
              <Banner kind="warning">{listError}</Banner>
            </div>
          ) : null}

          <Card className="min-h-0 flex-1 overflow-y-auto">
            {sessions === null ? (
              <div className="p-5">
                <Spinner label="Loading sessions" />
              </div>
            ) : sessions.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center p-8 text-center">
                <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-full bg-white/[0.04] text-zinc-500">
                  <svg viewBox="0 0 16 16" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round">
                    <path d="M3 7v2M6 4.5v7M9 6v4M12 3.5v9" />
                  </svg>
                </div>
                <p className="text-sm font-medium text-zinc-300">No sessions yet</p>
                <p className="mt-1 max-w-xs text-xs text-zinc-500">
                  Start a session and it will show up here.
                </p>
              </div>
            ) : (
              <ul className="divide-y divide-white/[0.04] p-1.5">
                {sessions.map((row) => (
                  <li
                    key={row.id}
                    className="group flex items-center justify-between gap-3 rounded-lg px-3 py-2.5 transition-colors hover:bg-white/[0.03]"
                  >
                    <div className="min-w-0">
                      <p className="flex items-center gap-2 truncate text-sm font-medium text-zinc-200">
                        {new Date(row.started_at).toLocaleString(undefined, {
                          dateStyle: 'medium',
                          timeStyle: 'short',
                        })}
                        {row.live ? (
                          <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-400">
                            <Dot tone="ok" />
                            Live
                          </span>
                        ) : null}
                      </p>
                      <p className="mt-0.5 text-xs text-zinc-500">
                        {row.turn_count} turns · {row.asks} asks
                      </p>
                    </div>
                    <Button
                      variant="danger"
                      size="sm"
                      className="opacity-0 group-hover:opacity-100"
                      onClick={() => void remove(row.id)}
                    >
                      Delete
                    </Button>
                  </li>
                ))}
              </ul>
            )}
          </Card>

          {cursor ? (
            <div className="mt-3 flex justify-center">
              <Button variant="subtle" size="sm" onClick={() => void loadSessions(cursor)}>
                Load older
              </Button>
            </div>
          ) : null}
        </section>

        <section className="col-span-2 flex min-h-0 flex-col gap-4">
          <Card className="flex min-h-0 flex-1 flex-col p-4">
            <div className="mb-3 flex items-start justify-between gap-2">
              <div>
                <h2 className="text-[15px] font-semibold tracking-tight">System prompt</h2>
                <p className="text-xs text-zinc-500">Who you are and the role you are going for</p>
              </div>
              <Button variant="subtle" size="sm" onClick={() => setPrompt(DEFAULT_SYSTEM_PROMPT)}>
                Reset
              </Button>
            </div>
            <textarea
              className={`${inputStyles} min-h-[180px] flex-1 resize-none text-[13px] leading-relaxed`}
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              spellCheck={false}
            />
          </Card>

          {DEV ? <DevPanel settings={settings} onChange={setSettings} /> : null}

          {error ? <Banner kind="error">{error}</Banner> : null}

          <div>
            <Button variant="primary" size="lg" className="w-full" onClick={() => void start()} disabled={starting}>
              {starting ? 'Starting…' : 'Start session'}
            </Button>
            <p className="mt-2 text-center text-xs text-zinc-500">
              Press{' '}
              <kbd className="rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 font-mono text-[11px] text-zinc-300">
                {settings.askShortcut}
              </kbd>{' '}
              during the meeting to ask what to say
            </p>
          </div>
        </section>
      </div>
    </div>
  )
}

function RefreshIcon() {
  return (
    <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
      <path d="M13 8a5 5 0 1 1-1.46-3.54M13 3v2.5h-2.5" />
    </svg>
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
    <div className="space-y-2 rounded-xl border border-dashed border-white/10 p-3">
      <p className="text-xs font-medium text-zinc-500">
        Development: replay WAV files
      </p>
      {(
        [
          ['wavSpeaker', 'They (meeting audio)'],
          ['wavMic', 'You (microphone)'],
        ] as const
      ).map(([key, label]) => (
        <div key={key} className="flex items-center gap-2">
          <Button size="sm" onClick={() => void pick(key)}>{label}</Button>
          <span className="truncate font-mono text-xs text-zinc-500">
            {settings[key] || 'device'}
          </span>
        </div>
      ))}
      <Button size="sm" variant="subtle" onClick={() => void clear()}>Use real devices</Button>
    </div>
  )
}
