import { useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'

import { useDeleteSession, useSession, useTranscript } from '../api/hooks'
import type { Ask, Connection, Session, Stage } from '../api/types'
import {
  Badge,
  Confirm,
  Empty,
  ErrorNote,
  HiddenBadge,
  PageHeader,
  Spinner,
  Time,
  duration,
} from '../components/ui'

/**
 * One meeting, read-only: what was said, and what was suggested while it was being said.
 *
 * Nothing here can be edited. Meetings are written by the audio path, and an admin API that
 * could rewrite a transcript would make the record worth less than no record at all.
 */
export default function SessionDetailPage() {
  const { id = '' } = useParams()
  const navigate = useNavigate()
  const detail = useSession(id)
  const transcript = useTranscript(id)
  const [deleting, setDeleting] = useState(false)
  const remove = useDeleteSession()

  if (detail.isLoading) return <Spinner label="Loading session" />
  if (detail.error) return <ErrorNote error={detail.error} />
  if (!detail.data) return null

  const { session, connections, asks } = detail.data
  const turns = transcript.data?.pages.flatMap((page) => page.turns) ?? []

  return (
    <div className="space-y-6">
      <PageHeader
        title="Session"
        description={
          <span className="font-mono text-xs">{session.client_session_id}</span>
        }
      >
        <Link to="/sessions" className="btn-ghost">
          All sessions
        </Link>
        <button type="button" className="btn-danger" onClick={() => setDeleting(true)}>
          Delete
        </button>
      </PageHeader>

      <dl className="panel grid grid-cols-2 gap-x-6 gap-y-4 p-5 text-sm sm:grid-cols-4">
        <Stat label="Started">
          <Time at={session.started_at} />
        </Stat>
        <Stat label="Duration">{duration(session.started_at, session.ended_at)}</Stat>
        <Stat label="Turns">{session.turn_count}</Stat>
        <Stat label="State">
          <span className="flex flex-wrap items-center gap-1.5">
            {session.live ? <Badge tone="warn">live</Badge> : <Badge tone="neutral">ended</Badge>}
            {session.hidden_at ? <HiddenBadge at={session.hidden_at} /> : null}
          </span>
        </Stat>
        <Stat label="Owner">{session.user?.email ?? '—'}</Stat>
        <Stat label="Asks">{session.asks}</Stat>
        <Stat label="Connections">{session.connections}</Stat>
        <Stat label="Meeting id">
          <span className="font-mono text-xs">{session.id}</span>
        </Stat>
      </dl>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-400">Profile</h2>
        <ProfilePanel profile={session.profile} />
      </section>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-400">
          Connections
        </h2>
        <div className="panel overflow-hidden">
          <table className="w-full border-collapse">
            <thead className="border-b border-zinc-800 bg-zinc-900">
              <tr>
                <th className="th">#</th>
                <th className="th">Started</th>
                <th className="th">Duration</th>
                <th className="th">Client</th>
                <th className="th">Transcriber</th>
                <th className="th">Closed</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/70">
              {connections.map((connection) => (
                <ConnectionRow key={connection.id} connection={connection} />
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-400">Transcript</h2>
        <div className="panel divide-y divide-zinc-800/60">
          {turns.map((turn) => (
            <div key={turn.turn_no} className="flex gap-4 px-4 py-2.5 text-sm">
              <span className="w-10 shrink-0 text-right font-mono text-xs text-zinc-600">
                {turn.turn_no}
              </span>
              <span
                className={`w-12 shrink-0 font-medium ${
                  turn.speaker === 'You' ? 'text-indigo-300' : 'text-emerald-300'
                }`}
              >
                {turn.speaker}
              </span>
              <span className="flex-1 text-zinc-200">{turn.text}</span>
            </div>
          ))}
          {transcript.isLoading ? (
            <div className="px-4 py-6">
              <Spinner label="Loading transcript" />
            </div>
          ) : null}
          {!transcript.isLoading && turns.length === 0 ? (
            <Empty>
              No stored turns. Only completed utterances are kept, so a session that was cut
              short — or one recorded with no database behind it — has none.
            </Empty>
          ) : null}
        </div>
        {transcript.hasNextPage ? (
          <button
            type="button"
            className="btn-ghost"
            onClick={() => void transcript.fetchNextPage()}
            disabled={transcript.isFetchingNextPage}
          >
            {transcript.isFetchingNextPage ? 'Loading…' : 'Load more turns'}
          </button>
        ) : null}
        <ErrorNote error={transcript.error} />
      </section>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-400">Asks</h2>
        {asks.length === 0 ? (
          <div className="panel">
            <Empty>Nobody pressed the ask key in this session.</Empty>
          </div>
        ) : (
          <div className="space-y-4">
            {asks.map((ask) => (
              <AskCard key={ask.id} ask={ask} />
            ))}
          </div>
        )}
      </section>

      {deleting ? (
        <Confirm
          title="Delete session"
          confirmLabel="Delete session"
          pending={remove.isPending}
          error={remove.error}
          onConfirm={() =>
            remove.mutate(session.id, { onSuccess: () => navigate('/sessions', { replace: true }) })
          }
          onClose={() => setDeleting(false)}
        >
          <p>
            The transcript, every ask and all the stages of each will be deleted. This cannot
            be undone.
          </p>
        </Confirm>
      ) : null}
    </div>
  )
}

function Stat({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <dt className="label">{label}</dt>
      <dd className="mt-1 text-zinc-200">{children}</dd>
    </div>
  )
}

function ConnectionRow({ connection }: { connection: Connection }) {
  const transcriber = [
    connection.whisper_model,
    connection.whisper_device,
    connection.whisper_compute_type,
  ]
    .filter(Boolean)
    .join(' / ')
  return (
    <tr>
      <td className="td tabular-nums">{connection.seq}</td>
      <td className="td">
        <Time at={connection.started_at} />
      </td>
      <td className="td text-zinc-400">
        {duration(connection.started_at, connection.ended_at)}
      </td>
      <td className="td font-mono text-xs text-zinc-400">
        {connection.client ?? '—'}
        {connection.language ? ` · ${connection.language}` : ''}
      </td>
      <td className="td font-mono text-xs text-zinc-400">{transcriber || '—'}</td>
      <td className="td">
        <div className="flex flex-wrap gap-1">
          {connection.close_reason ? (
            <Badge tone={connection.close_reason === 'bye' ? 'neutral' : 'warn'}>
              {connection.close_reason}
            </Badge>
          ) : (
            <Badge tone="warn">open</Badge>
          )}
          <AudioBadges audio={connection.audio} />
        </div>
      </td>
    </tr>
  )
}

/** Below this share of real time, a source lost enough audio to cost words. */
const AUDIO_SLOW_RATIO = 0.9

/** One badge per source that delivered noticeably less audio than time passed. */
function AudioBadges({ audio }: { audio: Connection['audio'] }) {
  if (!audio) return null
  return (
    <>
      {Object.entries(audio).map(([source, health]) =>
        health.received_ratio !== null && health.received_ratio < AUDIO_SLOW_RATIO ? (
          <Badge
            key={source}
            tone="bad"
            title={
              `${health.received_s}s of audio over ${health.wall_s}s; ` +
              (health.gaps > 0
                ? `${health.gaps} gaps (${health.gap_s}s) -- frames dropped on the way`
                : "no gaps -- the client's audio clock ran slow")
            }
          >
            {source} audio {Math.round(health.received_ratio * 100)}%
          </Badge>
        ) : null,
      )}
    </>
  )
}

/**
 * One keypress: the question as it stood at the time, and the two answers.
 *
 * The transcript shown is the one the answer was built from, stored verbatim, which is not the
 * same as the turns above: at ask time the question usually exists only as a live caption, and
 * captions never become turns. That is the point of recording it.
 */
function AskCard({ ask }: { ask: Ask }) {
  const quick = ask.stages.find((stage) => stage.stage === 'quick')
  const primary = ask.stages.find((stage) => stage.stage === 'primary')
  const screen = ask.stages.find((stage) => stage.stage === 'screen')
  const fallback = ask.stages.find((stage) => stage.stage === 'fallback')
  return (
    <article className="panel space-y-4 p-5">
      <header className="flex flex-wrap items-center gap-3 text-sm">
        <Time at={ask.started_at} />
        <Badge tone={ask.end_reason === 'stop' ? 'good' : 'warn'}>{ask.end_reason}</Badge>
        {ask.quick_only ? (
          <Badge tone="info" title="the pre-answer was judged to be the whole answer">
            pre-answer only
          </Badge>
        ) : null}
        <span className="text-zinc-500">
          {duration(ask.started_at, ask.ended_at)} · {ask.transcript_turns} turn
          {ask.transcript_turns === 1 ? '' : 's'} of context from the{' '}
          {ask.transcript_source} transcript
          {ask.transcript_omitted ? ', trimmed' : ''}
        </span>
      </header>

      <details className="group">
        <summary className="cursor-pointer text-xs font-medium uppercase tracking-wide text-zinc-400 hover:text-zinc-200">
          Transcript as sent
        </summary>
        <pre className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap rounded-md border border-zinc-800 bg-zinc-950 p-3 font-mono text-xs text-zinc-300">
          {ask.transcript || '(empty)'}
        </pre>
      </details>

      {screen ? <StageCard title="Screen" stage={screen} /> : null}

      <div className="grid gap-4 lg:grid-cols-2">
        <StageCard title="Pre-answer" stage={quick} />
        <StageCard title="Answer" stage={primary} replaced={fallback?.shown} />
        {fallback ? <StageCard title="Fallback answer" stage={fallback} /> : null}
      </div>
    </article>
  )
}

/** Why a screen analysis did not reach the answer, in words. */
const SCREEN_REASONS: Record<string, string> = {
  nothing: 'nothing about the interview on screen',
  no_image: 'no screenshot arrived',
  timeout: 'timed out',
  error: 'failed',
  superseded: 'the ask ended first',
}

/** Why the fallback answer was started, in words. */
const FALLBACK_WHY: Record<string, string> = {
  slow: 'the answer was slow to start',
  error: 'the answer failed',
  empty: 'the answer said nothing',
}

function StageCard({
  title,
  stage,
  replaced = false,
}: {
  title: string
  stage: Stage | undefined
  /** The answer proper, when the fallback's text was shown in its place. */
  replaced?: boolean
}) {
  if (!stage) {
    return (
      <div className="rounded-md border border-dashed border-zinc-800 p-3 text-sm text-zinc-500">
        {title}: not run.
      </div>
    )
  }
  const latency = stage.first_token_at ? duration(stage.started_at, stage.first_token_at) : null
  return (
    <div className="space-y-2 rounded-md border border-zinc-800 bg-zinc-950/60 p-3">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="font-semibold uppercase tracking-wide text-zinc-300">{title}</span>
        {stage.fallback_why ? (
          <Badge tone="info">started: {FALLBACK_WHY[stage.fallback_why] ?? stage.fallback_why}</Badge>
        ) : null}
        {stage.shown ? null : stage.stage === 'screen' ? (
          <Badge tone="warn" title="the answer was written without what was on screen">
            not used{stage.reason ? `: ${SCREEN_REASONS[stage.reason] ?? stage.reason}` : ''}
          </Badge>
        ) : replaced ? (
          <Badge tone="warn" title="the fallback answer was shown instead">
            replaced{stage.reason ? `: ${stage.reason}` : ''}
          </Badge>
        ) : stage.stage === 'fallback' ? (
          <Badge tone="neutral">not used{stage.reason ? `: ${stage.reason}` : ''}</Badge>
        ) : (
          <Badge tone="warn" title="generated and billed for, but never shown — the pre-answer finished the job">
            discarded
          </Badge>
        )}
        {stage.verdict === true ? <Badge tone="info">said COMPLETE</Badge> : null}
        {stage.error_code ? <Badge tone="bad">{stage.error_code}</Badge> : null}
      </div>
      {stage.error_message ? (
        <p className="font-mono text-xs text-red-300">{stage.error_message}</p>
      ) : null}
      <p className="whitespace-pre-wrap text-sm text-zinc-200">{stage.text || '(nothing)'}</p>
      <p className="font-mono text-[11px] text-zinc-500">
        {[
          stage.provider,
          stage.model,
          stage.key_fingerprint,
          latency ? `first token ${latency}` : null,
          `${stage.produced_chars} chars`,
          stage.finish_reason,
        ]
          .filter(Boolean)
          .join(' · ')}
      </p>
    </div>
  )
}

/**
 * The profile the session was started with: the role prompt every ask carried. A copy taken
 * when the session started, so it reads the same however the profile was edited since.
 */
function ProfilePanel({ profile }: { profile: Session['profile'] }) {
  if (!profile) {
    return (
      <div className="panel">
        <Empty>
          Started without a profile — by the command-line client, or by a desktop client from
          before profiles existed.
        </Empty>
      </div>
    )
  }
  return (
    <div className="panel p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-base font-semibold text-zinc-100">{profile.title}</h3>
        <span className="text-xs text-zinc-500">
          {profile.id ? 'as it was when the session started' : 'since deleted; this is the copy kept with the session'}
        </span>
      </div>
      {profile.content ? (
        <details className="group mt-3">
          <summary className="cursor-pointer select-none text-xs font-medium text-zinc-400 hover:text-zinc-200">
            <span className="group-open:hidden">Show prompt</span>
            <span className="hidden group-open:inline">Hide prompt</span>
            <span className="ml-2 font-mono text-zinc-600">{profile.content.length.toLocaleString()} chars</span>
          </summary>
          <p className="mt-3 max-h-96 overflow-y-auto whitespace-pre-wrap rounded-md bg-zinc-950/60 p-4 text-[13px] leading-relaxed text-zinc-300 ring-1 ring-inset ring-zinc-800">
            {profile.content}
          </p>
        </details>
      ) : null}
    </div>
  )
}
