/**
 * The dashboard: your past sessions on the left, your profiles and the Start button on the
 * right.
 *
 * Those are the things you do before an interview, in order: check the last one was recorded,
 * pick who you are for this one, and press start. A profile replaces the single prompt box this
 * screen used to have -- the same prompt, but saved on the server, several of them, and recorded
 * against each session so you can see later which one it was run with.
 *
 * On the Pro and Max plans the right column also has a prompt set picker above the profiles:
 * your own answer prompts, under tag names, or the server's (see `PromptSets.tsx`). On Free it
 * is not shown, and sessions are answered under the server's prompts. The account is read again
 * when this screen opens, so a plan an administrator just changed takes effect here.
 *
 * Clicking a session opens it in place of the list (`SessionView`), with its profile and its
 * transcript as two tabs. The right column stays put, so you can start the next session from
 * there without going back.
 *
 * The title bar holds your name, which opens Settings on its Profile tab, the gear, which opens
 * or closes Settings, and sign out. Settings (`Settings.tsx`) replaces both columns while open.
 */

import { useCallback, useEffect, useRef, useState } from 'react'

import { looksLikeSessionId } from '@shared/share'
import { hasCoach, hasPromptSets, type Account, type ClientSettings, type Profile, type PromptSet, type SessionRow } from '@shared/types'

import { Banner, Button, Card, Field, RowDelete, Spinner, TitleBar, inputStyles, messageOf } from '../ui'
import { ProfileEditor, ProfileList } from './Profiles'
import { PromptSetEditor, PromptSetPicker } from './PromptSets'
import { Settings, type SettingsTab } from './Settings'
import { Coach, type CoachScreen } from './Coach'
import { SessionView, formatDate } from './SessionView'

/** Development affordances are offered only where there is nothing to capture; see below. */
const DEV = import.meta.env.DEV

/**
 * Gaps between the re-reads after a session ends. The server usually finishes it within five
 * seconds; the tail covers a long last utterance still being transcribed.
 */
const SETTLE_POLL_MS = [1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000]
/** And no longer than this: a session the server never finished (it was restarted) stays live. */
const SETTLE_POLL_LIMIT_MS = 30_000
/** How often the first load is tried again while the server cannot be reached. */
const UNREACHABLE_RETRY_MS = 3000

/** What the profile editor is open on: a profile, a new one, or nothing. */
type Editing = { profile: Profile | null } | null

/** What the prompt set editor is open on, with the text a new one starts from. */
type EditingSet = {
  set: PromptSet | null
  starter: Pick<PromptSet, 'answer_contract' | 'quick_contract'>
} | null

export function Dashboard({
  user,
  onSignOut,
  onUser,
}: {
  user: Account
  onSignOut: () => void
  onUser: (user: Account) => void
}) {
  const [settings, setSettings] = useState<ClientSettings | null>(null)
  const [sessions, setSessions] = useState<SessionRow[] | null>(null)
  const [cursor, setCursor] = useState<string | null>(null)
  const [openSession, setOpenSession] = useState<string | null>(null)
  const [profiles, setProfiles] = useState<Profile[] | null>(null)
  const [selectedId, setSelectedId] = useState('')
  const [editing, setEditing] = useState<Editing>(null)
  const [starter, setStarter] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [listError, setListError] = useState<string | null>(null)
  const [profileError, setProfileError] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)
  // Settings, open on a tab, or closed. The tab is kept when it closes, so the gear reopens it.
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [settingsTab, setSettingsTab] = useState<SettingsTab>('profile')
  // The Interview Coach (Max), in place of both columns like Settings.
  const [coach, setCoach] = useState<CoachScreen | null>(null)
  // The dialog that asks for a session ID to join.
  const [joinOpen, setJoinOpen] = useState(false)
  // Prompt sets, on Pro and Max only. `null` while loading, and on Free.
  const paid = hasPromptSets(user)
  const [promptSets, setPromptSets] = useState<PromptSet[] | null>(null)
  const [promptSetError, setPromptSetError] = useState<string | null>(null)
  const [selectedSetId, setSelectedSetId] = useState('')
  const [editingSet, setEditingSet] = useState<EditingSet>(null)

  useEffect(() => {
    void window.ms.settings.get().then(setSettings)
    // The plan as it is now. A failure leaves the stored account, which is fine to start with.
    void window.ms.auth.refresh().then(onUser, () => undefined)
  }, []) // Once, when the screen opens.

  // Bumped when the coach closes, since an applied run rewrote one of the sets.
  const [setsRevision, setSetsRevision] = useState(0)

  useEffect(() => {
    if (!paid) {
      setPromptSets(null)
      setSelectedSetId('')
      return
    }
    let stopped = false
    window.ms.promptSets.list().then(
      (rows) => {
        if (stopped) return
        setPromptSets(rows)
        setPromptSetError(null)
      },
      (cause) => {
        if (stopped) return
        setPromptSets([])
        setPromptSetError(messageOf(cause) || 'The server could not be reached.')
      },
    )
    return () => {
      stopped = true
    }
  }, [paid, setsRevision])

  // Keep a valid selection: the set used last time if it still exists, else the server's.
  useEffect(() => {
    if (!promptSets || !settings) return
    setSelectedSetId((current) => {
      if (promptSets.some((set) => set.id === current)) return current
      if (promptSets.some((set) => set.id === settings.promptSetId)) return settings.promptSetId
      return ''
    })
  }, [promptSets, settings])

  // Both loaders return false only when the server could not be reached at all, which is the
  // one failure worth trying again by themselves (see the effect below).
  const loadSessions = useCallback(async (after: string | null = null): Promise<boolean> => {
    try {
      const page = await window.ms.sessions.list(after)
      setSessions((previous) => (after && previous ? [...previous, ...page.sessions] : page.sessions))
      setCursor(page.next_cursor)
      setListError(null)
      return true
    } catch (cause) {
      // A server with no Postgres answers 503 here and says so, which is a fact about the
      // server rather than a failure of this screen -- so it is shown beside the list and the
      // rest of the page keeps working.
      const message = messageOf(cause)
      setListError(message)
      return Boolean(message)
    }
  }, [])

  const loadProfiles = useCallback(async (): Promise<boolean> => {
    try {
      setProfiles(await window.ms.profiles.list())
      setProfileError(null)
      return true
    } catch (cause) {
      const message = messageOf(cause)
      // Unreachable: still loading, not "no profiles yet". The effect below tries again.
      if (!message) return false
      setProfiles([])
      setProfileError(message)
      return true
    }
  }, [])

  // The first load, retried while the server cannot be reached -- it may be restarting, or
  // still loading its models -- so the page fills in by itself once it answers instead of
  // sitting on an empty profile list that looks like you have none.
  useEffect(() => {
    let stopped = false
    let timer: ReturnType<typeof setTimeout> | undefined
    const pending = { sessions: true, profiles: true }
    const attempt = async () => {
      const [sessionsDone, profilesDone] = await Promise.all([
        pending.sessions ? loadSessions() : true,
        pending.profiles ? loadProfiles() : true,
      ])
      pending.sessions = !sessionsDone
      pending.profiles = !profilesDone
      if (!stopped && (pending.sessions || pending.profiles)) {
        timer = setTimeout(() => void attempt(), UNREACHABLE_RETRY_MS)
      }
    }
    void attempt()
    return () => {
      stopped = true
      clearTimeout(timer)
    }
  }, [loadSessions, loadProfiles])

  // Bumped when the session that just ended has been finished by the server, so an open
  // `SessionView` reads it again.
  const [revision, setRevision] = useState(0)
  // The session that just ended, which opens on its Overview tab.
  const [endedId, setEndedId] = useState<string | null>(null)

  // Back from a session: the server is still finishing it for a few seconds -- transcribing the
  // last words, saving the transcript, recording the end -- and the list read above caught it
  // halfway. So read the first page again until that session shows as ended, then once more
  // for anything open. Merged in, so pages loaded with "Load more" are kept.
  //
  // The session opens on its Overview tab as soon as it is in the list, and once it has ended
  // the server is asked to write the overview, which the tab then waits for.
  useEffect(() => {
    let stopped = false
    void (async () => {
      const sessionId = await window.ms.session.justEnded().catch(() => null)
      if (!sessionId) return
      const started = Date.now()
      let opened = false
      let ended: SessionRow | null = null
      for (const wait of SETTLE_POLL_MS) {
        await new Promise((resolve) => setTimeout(resolve, wait))
        if (stopped) return
        const page = await window.ms.sessions.list(null).catch(() => null)
        if (stopped) return
        if (!page) continue
        setSessions((previous) => {
          const fresh = new Set(page.sessions.map((row) => row.id))
          return [...page.sessions, ...(previous ?? []).filter((row) => !fresh.has(row.id))]
        })
        const row = page.sessions.find((candidate) => candidate.client_session_id === sessionId)
        if (row && !opened) {
          opened = true
          setEndedId(row.id)
          setOpenSession(row.id)
        }
        if (row && !row.live) {
          ended = row
          break
        }
        if (Date.now() - started > SETTLE_POLL_LIMIT_MS) break
      }
      // A refusal (nothing was said, no model on the server) is shown by the tab itself.
      if (ended && ended.turn_count > 0) await window.ms.sessions.startOverview(ended.id).catch(() => null)
      if (!stopped) setRevision((value) => value + 1)
    })()
    return () => {
      stopped = true
    }
  }, [])

  // Asked for when the editor opens, so a new profile always starts from the current default.
  const newProfile = useCallback(async () => {
    setStarter(await window.ms.profiles.starter().catch(() => ''))
    setEditing({ profile: null })
  }, [])

  // Keep a valid selection: the profile used last time if it still exists, else the first.
  useEffect(() => {
    if (!profiles || !settings) return
    setSelectedId((current) => {
      if (profiles.some((profile) => profile.id === current)) return current
      if (profiles.some((profile) => profile.id === settings.profileId)) return settings.profileId
      return profiles[0]?.id ?? ''
    })
  }, [profiles, settings])

  const selected = profiles?.find((profile) => profile.id === selectedId) ?? null

  const start = async () => {
    if (!selected) return
    setStarting(true)
    setError(null)
    try {
      await window.ms.session.start({
        profileId: selected.id,
        systemPrompt: selected.content,
        promptSetId: paid && selectedSetId ? selectedSetId : null,
      })
      // No navigation here: the main process opens the overlay and closes this window.
    } catch (cause) {
      setError(messageOf(cause))
      setStarting(false)
    }
  }

  // Deleting a session only hides it from this account: the server keeps it for an admin.
  const removeSession = async (id: string) => {
    try {
      await window.ms.sessions.remove(id)
      setSessions((previous) => previous?.filter((row) => row.id !== id) ?? null)
      if (openSession === id) setOpenSession(null)
      setListError(null)
    } catch (cause) {
      setListError(messageOf(cause))
    }
  }

  const removeProfile = async (id: string) => {
    try {
      await window.ms.profiles.remove(id)
      setProfiles((previous) => previous?.filter((row) => row.id !== id) ?? null)
      if (editing?.profile?.id === id) setEditing(null)
      setProfileError(null)
    } catch (cause) {
      setProfileError(messageOf(cause))
    }
  }

  const saved = (profile: Profile) => {
    setProfiles((previous) => [profile, ...(previous ?? []).filter((row) => row.id !== profile.id)])
    setSelectedId(profile.id)
    setEditing(null)
  }

  const deleted = (id: string) => {
    setProfiles((previous) => previous?.filter((row) => row.id !== id) ?? null)
    setEditing(null)
  }

  const newPromptSet = async () => {
    try {
      const starter = await window.ms.promptSets.defaults()
      setPromptSetError(null)
      setEditingSet({ set: null, starter })
    } catch (cause) {
      setPromptSetError(messageOf(cause) || 'The server could not be reached.')
    }
  }

  const savedSet = (set: PromptSet) => {
    setPromptSets((previous) => [set, ...(previous ?? []).filter((row) => row.id !== set.id)])
    setSelectedSetId(set.id)
    setEditingSet(null)
  }

  const deletedSet = (id: string) => {
    setPromptSets((previous) => previous?.filter((row) => row.id !== id) ?? null)
    setSelectedSetId((current) => (current === id ? '' : current))
    setEditingSet(null)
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
        <button
          type="button"
          onClick={() => {
            setSettingsTab('profile')
            setSettingsOpen(true)
          }}
          onDoubleClick={(event) => event.stopPropagation()}
          title="Your profile"
          className="flex items-center gap-2 rounded-full bg-white/[0.04] py-1 pl-1 pr-3 text-xs text-zinc-300 ring-1 ring-inset ring-white/[0.06] transition-colors hover:bg-white/[0.08] hover:text-zinc-100"
        >
          <span className="flex h-5 w-5 items-center justify-center rounded-full bg-accent-500/20 text-[10px] font-semibold uppercase text-accent-300">
            {(user.name || user.email).slice(0, 1)}
          </span>
          {user.name || user.email}
        </button>
        <TitleBarIcon
          label={settingsOpen ? 'Close settings' : 'Settings'}
          pressed={settingsOpen}
          onClick={() => setSettingsOpen((open) => !open)}
        >
          {/* A gear, drawn on a 24-unit grid and scaled to this one. */}
          <g transform="scale(0.6667)" strokeWidth="1.95">
            <path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z" />
            <circle cx="12" cy="12" r="3" />
          </g>
        </TitleBarIcon>
        <TitleBarIcon label="Sign out" onClick={() => void signOut()}>
          {/* A door, with an arrow leaving through it. */}
          <path d="M6.5 2.75H4c-.69 0-1.25.56-1.25 1.25v8c0 .69.56 1.25 1.25 1.25h2.5M10.5 5l3 3-3 3M13.25 8H6.75" />
        </TitleBarIcon>
      </TitleBar>

      {coach && !settingsOpen ? (
        <Coach
          start={coach}
          onClose={() => {
            setCoach(null)
            setSetsRevision((n) => n + 1)
          }}
        />
      ) : settingsOpen ? (
        <Settings
          user={user}
          tab={settingsTab}
          onTab={setSettingsTab}
          onClose={() => setSettingsOpen(false)}
          onUser={onUser}
        />
      ) : (
        <div className="grid min-h-0 flex-1 grid-cols-5 gap-5 p-5">
          <section className="col-span-3 flex min-h-0 flex-col gap-4">
            {hasCoach(user) ? <CoachCard onOpen={() => setCoach({ kind: 'home' })} /> : null}
            {openSession ? (
              <SessionView
                key={openSession}
                id={openSession}
                revision={revision}
                initialTab={openSession === endedId ? 'overview' : undefined}
                onBack={() => setOpenSession(null)}
                onDelete={(id) => void removeSession(id)}
                coach={
                  hasCoach(user)
                    ? {
                        start: (sessionId) => setCoach({ kind: 'new', sessionId }),
                        open: (id) => setCoach({ kind: 'run', id }),
                      }
                    : undefined
                }
              />
            ) : (
              <SessionList
                sessions={sessions}
                cursor={cursor}
                error={listError}
                onOpen={setOpenSession}
                onDelete={removeSession}
                onRefresh={() => void loadSessions()}
                onMore={() => void loadSessions(cursor)}
              />
            )}
          </section>

          <section className="col-span-2 flex min-h-0 flex-col gap-4">
            {paid ? (
              <PromptSetPicker
                sets={promptSets}
                error={promptSetError}
                selectedId={selectedSetId}
                onSelect={setSelectedSetId}
                onNew={() => void newPromptSet()}
                onEdit={(set) =>
                  setEditingSet({ set, starter: { answer_contract: '', quick_contract: '' } })
                }
              />
            ) : null}
            <ProfileList
              profiles={profiles}
              error={profileError}
              selectedId={selectedId}
              onSelect={setSelectedId}
              onNew={() => void newProfile()}
              onEdit={(profile) => setEditing({ profile })}
              onDelete={removeProfile}
            />

            {DEV ? <DevPanel settings={settings} onChange={setSettings} /> : null}

            {error ? <Banner kind="error">{error}</Banner> : null}

            <div>
              <div className="flex gap-2">
                <Button
                  variant="primary"
                  size="lg"
                  className="flex-1"
                  onClick={() => void start()}
                  disabled={starting || !selected}
                  title={selected ? undefined : 'Create or pick a profile first'}
                >
                  {starting ? 'Starting…' : 'Start session'}
                </Button>
                <Button size="lg" className="flex-1" onClick={() => setJoinOpen(true)}>
                  Join session
                </Button>
              </div>
              {selected ? null : (
                <p className="mt-2 text-center text-xs text-zinc-500">Pick a profile to start a session</p>
              )}
            </div>
          </section>
        </div>
      )}

      {editing ? (
        <ProfileEditor
          profile={editing.profile}
          starter={starter}
          onSaved={saved}
          onDeleted={deleted}
          onClose={() => setEditing(null)}
        />
      ) : null}

      {editingSet ? (
        <PromptSetEditor
          set={editingSet.set}
          starter={editingSet.starter}
          onSaved={savedSet}
          onDeleted={deletedSet}
          onClose={() => setEditingSet(null)}
        />
      ) : null}

      {joinOpen ? <JoinSessionDialog onClose={() => setJoinOpen(false)} /> : null}
    </div>
  )
}

/** The way into the Interview Coach, on Max. */
function CoachCard({ onOpen }: { onOpen: () => void }) {
  return (
    <Card className="max-sheen flex items-center gap-3 !border-accent-500/25 px-4 py-3.5">
      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent-500/15 text-accent-300">
        <svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M2.5 13.5h11M4 11V7.5M7 11V4.5M10 11V6M13 11V2.5" />
        </svg>
      </span>
      <div className="min-w-0 flex-1">
        <h2 className="flex items-center gap-2 text-[15px] font-semibold tracking-tight">
          Interview Coach
          <span className="rounded-full bg-accent-500/15 px-1.5 py-px text-[10px] font-semibold uppercase tracking-wider text-accent-300 ring-1 ring-inset ring-accent-400/25">
            Max
          </span>
        </h2>
        <p className="text-xs text-zinc-500">Grade an interview and tune your prompt set from it</p>
      </div>
      <Button size="sm" onClick={onOpen}>
        Open
      </Button>
    </Card>
  )
}

function SessionList({
  sessions,
  cursor,
  error,
  onOpen,
  onDelete,
  onRefresh,
  onMore,
}: {
  sessions: SessionRow[] | null
  cursor: string | null
  error: string | null
  onOpen: (id: string) => void
  onDelete: (id: string) => Promise<void>
  onRefresh: () => void
  onMore: () => void
}) {
  return (
    <>
      <div className="mb-3 flex items-center justify-between">
        <div>
          <h2 className="text-[15px] font-semibold tracking-tight">Sessions</h2>
          <p className="text-xs text-zinc-500">Your recorded meetings. Open one to see its profile and transcript.</p>
        </div>
        <Button variant="subtle" size="sm" onClick={onRefresh}>
          <RefreshIcon />
          Refresh
        </Button>
      </div>

      {error ? (
        <div className="mb-3">
          <Banner kind="warning">{error}</Banner>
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
            <p className="mt-1 max-w-xs text-xs text-zinc-500">Start a session and it will show up here.</p>
          </div>
        ) : (
          <ul className="divide-y divide-white/[0.04] p-1.5">
            {sessions.map((row) => (
              <li key={row.id} className="relative">
                <button
                  type="button"
                  onClick={() => onOpen(row.id)}
                  className="group flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2.5 text-left transition-colors hover:bg-white/[0.03]"
                >
                  <div className="min-w-0 pr-8">
                    <p className="flex items-center gap-2 truncate text-sm font-medium text-zinc-200">
                      {formatDate(row.started_at)}
                    </p>
                    <p className="mt-0.5 truncate text-xs text-zinc-500">
                      {row.profile ? (
                        <span className="text-zinc-400">{row.profile.title} · </span>
                      ) : null}
                      {row.turn_count} turns · {row.asks} asks
                    </p>
                  </div>
                  <svg
                    viewBox="0 0 16 16"
                    width="14"
                    height="14"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    className="shrink-0 text-zinc-600 transition-colors group-hover:text-zinc-300"
                  >
                    <path d="M6 3l5 5-5 5" />
                  </svg>
                </button>
                <RowDelete
                  label="Delete session"
                  prompt="Delete this session?"
                  onConfirm={() => onDelete(row.id)}
                  className="right-8 top-1/2 -translate-y-1/2"
                />
              </li>
            ))}
          </ul>
        )}
      </Card>

      {cursor ? (
        <div className="mt-3 flex justify-center">
          <Button variant="subtle" size="sm" onClick={onMore}>
            Load older
          </Button>
        </div>
      ) : null}
    </>
  )
}

/**
 * Join somebody else's session by the id their session window copies: see their captions and
 * answers, and ask from yours. Opens the session window in place of this one, like Start does.
 * A modal, opened by the Join session button under Start.
 */
function JoinSessionDialog({ onClose }: { onClose: () => void }) {
  const [id, setId] = useState('')
  const [joining, setJoining] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const input = useRef<HTMLInputElement | null>(null)

  useEffect(() => input.current?.focus(), [])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !joining) onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [joining, onClose])

  const join = async (event: React.FormEvent) => {
    event.preventDefault()
    if (joining) return
    if (!looksLikeSessionId(id)) {
      setError('That is not a session ID: paste the one the host copied from their session window.')
      return
    }
    setJoining(true)
    setError(null)
    try {
      await window.ms.session.join(id)
      // No navigation here either: the main process opens the session window and closes this one.
    } catch (cause) {
      setError(messageOf(cause) || 'The server could not be reached.')
      setJoining(false)
    }
  }

  return (
    <div
      className="fixed inset-x-0 bottom-0 top-10 z-20 flex items-center justify-center bg-black/60 p-6"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !joining) onClose()
      }}
    >
      <form
        role="dialog"
        aria-modal="true"
        aria-label="Join session"
        onSubmit={(event) => void join(event)}
        className="flex w-full max-w-md flex-col rounded-xl border border-white/[0.08] bg-zinc-900 shadow-2xl shadow-black/50"
      >
        <div className="border-b border-white/[0.06] px-5 py-3.5">
          <h2 className="text-[15px] font-semibold tracking-tight">Join session</h2>
          <p className="text-xs text-zinc-500">
            See someone else's session live and ask from it. They copy its ID with the link button in
            their session window.
          </p>
        </div>

        <div className="flex flex-col gap-3 px-5 py-4">
          <Field label="Session ID">
            <input
              ref={input}
              value={id}
              onChange={(event) => {
                setId(event.target.value)
                setError(null)
              }}
              placeholder="Paste the session ID"
              spellCheck={false}
              className={`${inputStyles} font-mono text-[13px] placeholder:font-sans`}
            />
          </Field>
          {error ? <Banner kind="error">{error}</Banner> : null}
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-white/[0.06] px-5 py-3">
          <Button type="button" variant="subtle" onClick={onClose} disabled={joining}>
            Cancel
          </Button>
          <Button type="submit" variant="primary" disabled={joining || !id.trim()}>
            {joining ? 'Joining…' : 'Join'}
          </Button>
        </div>
      </form>
    </div>
  )
}

/** An icon button in the title bar, the size of the chip beside it. */
function TitleBarIcon({
  label,
  onClick,
  pressed,
  children,
}: {
  label: string
  onClick: () => void
  pressed?: boolean
  children: React.ReactNode
}) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      aria-pressed={pressed}
      onClick={onClick}
      onDoubleClick={(event) => event.stopPropagation()}
      className={`flex h-7 w-7 items-center justify-center rounded-md transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500/60 ${
        pressed
          ? 'bg-accent-500/20 text-accent-300 hover:bg-accent-500/30'
          : 'text-zinc-400 hover:bg-white/[0.08] hover:text-zinc-100'
      }`}
    >
      <svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        {children}
      </svg>
    </button>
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
