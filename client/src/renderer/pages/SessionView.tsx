/**
 * One past session: the profile it was started with, what was said, and how it went, as three
 * tabs.
 *
 * Opens in place of the sessions list, with a Back button, so the dashboard keeps one layout:
 * history on the left, profiles and Start on the right.
 *
 * The Profile tab shows the meeting's own copy of the profile, as it was when the session
 * started -- not the profile as it is now, which may have been edited or deleted since. The
 * Transcript tab shows the stored finals in the order they were heard; whatever was still being
 * spoken when the session ended existed only as a caption and is not there. The Overview tab is
 * the Interview Coach's read of the whole interview -- its overall score, a summary, what went
 * well and badly -- which the server writes once the session has ended. The dashboard asks for
 * it, and opens the session on this tab, when you end a session.
 *
 * On the Max plan (`coach`), a finished session can be handed to the Interview Coach from here,
 * and the coach runs already made from it are a click away.
 */

import { useCallback, useEffect, useState } from 'react'

import { SOURCE_MIC } from '@shared/protocol'
import type { CoachRunSummary, SessionDetail, SessionOverview, TranscriptTurn } from '@shared/types'

import { Banner, Button, Card, Dot, Spinner, messageOf } from '../ui'
import { OverviewBody, Score, Stat } from './Coach/parts'

type Tab = 'profile' | 'transcript' | 'overview'

/** How often the Overview tab looks again while the server is writing it. */
const OVERVIEW_POLL_MS = 2000

export function SessionView({
  id,
  onBack,
  onDelete,
  revision = 0,
  initialTab = 'profile',
  coach,
}: {
  id: string
  onBack: () => void
  onDelete: (id: string) => void
  /** Changes when this session may have changed on the server, to read it again. */
  revision?: number
  /** The tab it opens on: the Overview, for the session that just ended. */
  initialTab?: Tab
  /** The Interview Coach, for an account that has it: start a run on this session, or open one. */
  coach?: { start: (sessionId: string) => void; open: (runId: string) => void }
}) {
  const [detail, setDetail] = useState<SessionDetail | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [tab, setTab] = useState<Tab>(initialTab)
  const [confirmDelete, setConfirmDelete] = useState(false)

  const load = useCallback(async () => {
    try {
      setDetail(await window.ms.sessions.get(id))
      setError(null)
    } catch (cause) {
      setError(messageOf(cause))
    }
  }, [id])

  useEffect(() => {
    void load()
  }, [load, revision])

  // The coach runs made from this session, newest first.
  const [coachRuns, setCoachRuns] = useState<CoachRunSummary[]>([])
  useEffect(() => {
    if (!coach) return
    let stopped = false
    window.ms.coach
      .list()
      .then((runs) => !stopped && setCoachRuns(runs.filter((run) => run.session_id === id)))
      .catch(() => undefined)
    return () => {
      stopped = true
    }
  }, [coach !== undefined, id]) // eslint-disable-line react-hooks/exhaustive-deps

  // Back on Escape, the way the editor closes.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !document.querySelector('[role="dialog"]')) onBack()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onBack])

  const session = detail?.session

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="mb-3 flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2">
          <button
            type="button"
            title="Back to sessions"
            aria-label="Back to sessions"
            onClick={onBack}
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-zinc-400 transition-colors hover:bg-white/[0.06] hover:text-zinc-100"
          >
            <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
              <path d="M10 3L5 8l5 5" />
            </svg>
          </button>
          <div className="min-w-0">
            <h2 className="flex items-center gap-2 truncate text-[15px] font-semibold tracking-tight">
              {session ? formatDate(session.started_at) : 'Session'}
              {session?.live ? (
                <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-400">
                  <Dot tone="ok" />
                  Live
                </span>
              ) : null}
            </h2>
            <p className="truncate text-xs text-zinc-500">
              {session
                ? `${session.turn_count} turns · ${session.asks} asks${duration(session.started_at, session.ended_at)}`
                : ' '}
            </p>
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {coach && session && !confirmDelete ? (
            <>
              {coachRuns[0] ? (
                <Button
                  variant="subtle"
                  size="sm"
                  title={coachRuns.length > 1 ? `${coachRuns.length} coach runs from this session` : undefined}
                  onClick={() => coach.open(coachRuns[0]!.id)}
                >
                  {coachRuns.length > 1 ? 'Last coach run' : 'Coach run'}
                </Button>
              ) : null}
              <Button
                size="sm"
                disabled={session.live || session.turn_count === 0}
                title={
                  session.live
                    ? 'The session is still going; coach it once it ends'
                    : session.turn_count === 0
                      ? 'Nothing was said in this session'
                      : 'Grade this interview and tune a prompt set from it'
                }
                onClick={() => coach.start(id)}
              >
                Coach this interview
              </Button>
            </>
          ) : null}
          {confirmDelete ? (
            <span className="flex shrink-0 items-center gap-2 text-xs text-zinc-400">
              Delete this session?
              <Button variant="danger" size="sm" onClick={() => onDelete(id)}>
                Delete
              </Button>
              <Button variant="subtle" size="sm" onClick={() => setConfirmDelete(false)}>
                Keep
              </Button>
            </span>
          ) : (
            <Button variant="danger" size="sm" onClick={() => setConfirmDelete(true)}>
              Delete
            </Button>
          )}
        </div>
      </div>

      <div className="mb-3 flex gap-1 rounded-lg bg-white/[0.03] p-1 ring-1 ring-inset ring-white/[0.06]" role="tablist">
        {(
          [
            ['profile', 'Profile'],
            ['transcript', 'Transcript'],
            ['overview', 'Overview'],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            role="tab"
            aria-selected={tab === key}
            onClick={() => setTab(key)}
            className={`flex-1 rounded-md px-3 py-1.5 text-[13px] font-medium transition-colors ${
              tab === key ? 'bg-white/[0.08] text-zinc-100 shadow-sm' : 'text-zinc-500 hover:text-zinc-200'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {error ? (
        <div className="mb-3">
          <Banner kind="error">{error}</Banner>
        </div>
      ) : null}

      <Card className="min-h-0 flex-1 overflow-y-auto">
        {detail === null ? (
          error ? null : (
            <div className="p-5">
              <Spinner label="Loading session" />
            </div>
          )
        ) : tab === 'profile' ? (
          <ProfileTab profile={detail.session.profile} />
        ) : tab === 'transcript' ? (
          <TranscriptTab id={id} live={detail.session.live} revision={revision} />
        ) : (
          <OverviewTab id={id} session={detail.session} revision={revision} />
        )}
      </Card>
    </div>
  )
}

function ProfileTab({ profile }: { profile: SessionDetail['session']['profile'] }) {
  if (!profile) {
    return (
      <Empty title="No profile">
        This session was started without one, by an older version of the app or from the
        command-line client.
      </Empty>
    )
  }
  return (
    <div className="p-5">
      <h3 className="text-base font-semibold tracking-tight text-zinc-100">{profile.title}</h3>
      <p className="mt-1 text-xs text-zinc-500">
        {profile.id
          ? 'As it was when this session started.'
          : 'As it was when this session started. The profile has since been deleted.'}
      </p>
      <p className="selectable mt-4 whitespace-pre-wrap text-[13px] leading-relaxed text-zinc-300">
        {profile.content}
      </p>
    </div>
  )
}

/** Consecutive lines from one speaker, shown as one block. */
interface Block {
  source: number
  speaker: string
  at: string
  lines: string[]
}

function blocksOf(turns: TranscriptTurn[]): Block[] {
  const blocks: Block[] = []
  for (const turn of turns) {
    const last = blocks[blocks.length - 1]
    if (last && last.source === turn.source) last.lines.push(turn.text)
    else blocks.push({ source: turn.source, speaker: turn.speaker, at: turn.at, lines: [turn.text] })
  }
  return blocks
}

function TranscriptTab({ id, live, revision }: { id: string; live: boolean; revision: number }) {
  const [turns, setTurns] = useState<TranscriptTurn[] | null>(null)
  const [next, setNext] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loadingMore, setLoadingMore] = useState(false)

  const load = useCallback(
    async (after: number | null) => {
      try {
        const page = await window.ms.sessions.transcript(id, after)
        setTurns((previous) => (after !== null && previous ? [...previous, ...page.turns] : page.turns))
        setNext(page.next_after_turn_no)
        setError(null)
      } catch (cause) {
        setError(messageOf(cause))
      }
    },
    [id],
  )

  useEffect(() => {
    void load(null)
  }, [load, revision])

  if (error) {
    return (
      <div className="p-4">
        <Banner kind="error">{error}</Banner>
      </div>
    )
  }
  if (turns === null) {
    return (
      <div className="p-5">
        <Spinner label="Loading transcript" />
      </div>
    )
  }
  if (turns.length === 0) {
    return (
      <Empty title="Nothing transcribed">
        {live
          ? 'This session is still running. Lines are saved as they are finished; check back shortly.'
          : 'No speech was recorded in this session.'}
      </Empty>
    )
  }

  return (
    <div className="selectable space-y-4 p-5">
      {blocksOf(turns).map((block, index) => (
        <div key={index} className="flex gap-3">
          <div className="w-12 shrink-0 pt-0.5">
            <p
              className={`text-[11px] font-semibold uppercase tracking-wider ${
                block.source === SOURCE_MIC ? 'text-accent-400' : 'text-amber-300'
              }`}
            >
              {block.speaker}
            </p>
            <p className="mt-0.5 font-mono text-[10px] text-zinc-600">
              {new Date(block.at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
            </p>
          </div>
          <p className="min-w-0 flex-1 text-[13px] leading-relaxed text-zinc-200">{block.lines.join(' ')}</p>
        </div>
      ))}
      {next !== null ? (
        <div className="flex justify-center pt-2">
          <Button
            variant="subtle"
            size="sm"
            disabled={loadingMore}
            onClick={async () => {
              setLoadingMore(true)
              await load(next)
              setLoadingMore(false)
            }}
          >
            {loadingMore ? 'Loading…' : 'Load more'}
          </Button>
        </div>
      ) : null}
    </div>
  )
}

function OverviewTab({
  id,
  session,
  revision,
}: {
  id: string
  session: SessionDetail['session']
  revision: number
}) {
  const [state, setState] = useState<SessionOverview | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [asking, setAsking] = useState(false)

  const load = useCallback(async () => {
    try {
      setState(await window.ms.sessions.overview(id))
      setError(null)
    } catch (cause) {
      setError(messageOf(cause))
    }
  }, [id])

  useEffect(() => {
    void load()
  }, [load, revision])

  // Look again while it is being written.
  const running = state?.status === 'running'
  useEffect(() => {
    if (!running) return
    const timer = setInterval(() => void load(), OVERVIEW_POLL_MS)
    return () => clearInterval(timer)
  }, [running, load])

  const write = async (again: boolean) => {
    setAsking(true)
    try {
      setState(await window.ms.sessions.startOverview(id, again))
      setError(null)
    } catch (cause) {
      setError(messageOf(cause))
      // A refusal can leave a stored failure behind (no model on the server): show it.
      void load()
    } finally {
      setAsking(false)
    }
  }

  const banner = error ? (
    <div className="mb-3">
      <Banner kind="error">{error}</Banner>
    </div>
  ) : null

  if (state === null) {
    return error ? (
      <div className="p-4">{banner}</div>
    ) : (
      <div className="p-5">
        <Spinner label="Loading overview" />
      </div>
    )
  }

  if (state.status === 'running') {
    return (
      <div className="p-5">
        <Spinner label="Reading the interview…" />
        <p className="mt-2 text-xs text-zinc-500">This usually takes under a minute. You can leave this page; it is saved.</p>
      </div>
    )
  }

  if (state.status === 'done' && state.overview) {
    return (
      <div className="space-y-3 p-5">
        {banner}
        <div className="flex items-start justify-between gap-3">
          <div className="grid flex-1 grid-cols-1 gap-2 sm:grid-cols-3">
            <Stat label="The interview overall" value={<Score value={state.overview.overall} />} />
          </div>
          <Button variant="subtle" size="sm" disabled={asking} onClick={() => void write(true)}>
            {asking ? 'Starting…' : 'Write again'}
          </Button>
        </div>
        <OverviewBody overview={state.overview} />
      </div>
    )
  }

  if (session.live) {
    return (
      <Empty title="Not ended yet">
        The overview is written once the session has ended and its transcript is saved.
      </Empty>
    )
  }
  if (session.turn_count === 0) {
    return <Empty title="Nothing to read">No speech was recorded in this session.</Empty>
  }

  // Never asked for, failed, or cut off by a server restart.
  const failed = state.status === 'failed' || state.status === 'interrupted'
  return (
    <div className="p-5">
      {banner}
      {failed && !error ? (
        <div className="mb-3">
          <Banner kind="error">
            {state.status === 'interrupted'
              ? 'The overview was cut off before it was finished.'
              : `The overview could not be written: ${state.error ?? 'unknown error'}`}
          </Banner>
        </div>
      ) : null}
      <div className="flex flex-col items-center justify-center p-6 text-center">
        <p className="text-sm font-medium text-zinc-300">{failed ? 'No overview' : 'No overview yet'}</p>
        <p className="mt-1 max-w-xs text-xs text-zinc-500">
          The coach reads the whole interview and says how it went: an overall score, what went well and what
          went badly.
        </p>
        <Button className="mt-3" size="sm" disabled={asking} onClick={() => void write(false)}>
          {asking ? 'Starting…' : failed ? 'Try again' : 'Write the overview'}
        </Button>
      </div>
    </div>
  )
}

function Empty({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="flex h-full flex-col items-center justify-center p-8 text-center">
      <p className="text-sm font-medium text-zinc-300">{title}</p>
      <p className="mt-1 max-w-xs text-xs text-zinc-500">{children}</p>
    </div>
  )
}

export function formatDate(iso: string): string {
  return new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

function duration(start: string, end: string | null): string {
  if (!end) return ''
  const minutes = Math.round((new Date(end).getTime() - new Date(start).getTime()) / 60000)
  return minutes > 0 ? ` · ${minutes} min` : ''
}
