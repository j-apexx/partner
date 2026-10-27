/**
 * One coach run, live: where it is, what it has found, and what it is waiting for you to do.
 *
 * The transcript sits on the left with the grader's highlights in it; the tabs on the right hold
 * the overview, the questions one by one, the prompt changes with their verification, and the
 * run's activity -- where you can also steer it with a note. Everything arrives over the run's
 * socket as it happens (`useCoachRun`).
 */

import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'

import { CHECKPOINT_TEXT, bestRound, shownStatus, type CoachView } from '@shared/coach'
import type { CoachCommand } from '@shared/protocol'
import type { CoachExchange } from '@shared/types'

import { Banner, Button, Card, Spinner, inputStyles } from '../../ui'
import { useCoachRun } from '../../coach/useCoachRun'
import { ChangesTab } from './ChangesTab'
import { ConfirmQuestions, QuestionsTab } from './QuestionsTab'
import { TranscriptPanel } from './TranscriptPanel'
import { BackButton, Label, Score, StatusBadge, Stepper, Tabs, signed, type QuestionPick } from './parts'

type Tab = 'overview' | 'questions' | 'changes' | 'activity'

const NO_EXCHANGES: CoachExchange[] = []

export function RunView({ runId, onBack }: { runId: string; onBack: () => void }) {
  const { view, error, connection, send, resume } = useCoachRun(runId)
  const [tab, setTab] = useState<Tab>('questions')
  const [selected, setSelected] = useState<number | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [confirmCancel, setConfirmCancel] = useState(false)

  const status = view ? shownStatus(view) : null
  const run = view?.run
  const waitingAt = status === 'waiting' ? run?.phase : null

  // The questions the next round learns from, ticked in the Questions tab and started from the
  // banner above it. Every one is picked to begin with, and again once a round starts.
  // `picking` is "+ New round" pressed between rounds; before the first round the run is
  // picking as soon as it waits for it.
  const exchangeIds = (run?.state.exchanges ?? NO_EXCHANGES).map((e) => e.idx).join(',')
  const roundCount = run?.state.rounds?.length ?? 0
  const [picked, setPicked] = useState<ReadonlySet<number>>(() => new Set())
  const [picking, setPicking] = useState(false)
  const pickedFor = useRef<string | null>(null)
  useEffect(() => {
    const key = `${exchangeIds}|${roundCount}`
    if (key === pickedFor.current) return
    pickedFor.current = key
    setPicked(new Set(exchangeIds ? exchangeIds.split(',').map(Number) : []))
    setPicking(false)
  }, [exchangeIds, roundCount])
  const pick = useMemo<QuestionPick>(
    () => ({
      picked,
      round: roundCount + 1,
      toggle: (idx) =>
        setPicked((now) => {
          const next = new Set(now)
          if (next.has(idx)) next.delete(idx)
          else next.add(idx)
          return next
        }),
      setAll: (on) => setPicked(new Set(on && exchangeIds ? exchangeIds.split(',').map(Number) : [])),
    }),
    [picked, roundCount, exchangeIds],
  )
  // Picking: before the first round, or once "+ New round" is opened after one.
  const isPicking = !run?.state.decision && (waitingAt === 'replayed' || (waitingAt === 'rounds' && picking))
  const openQuestion = (idx: number) => {
    setSelected(idx)
    setTab('questions')
  }

  // Show the rewrites as they are written and verified, from the moment the run gets there.
  const phase = run?.phase
  const lastPhase = useRef<string | undefined>(undefined)
  useEffect(() => {
    if (phase === lastPhase.current) return
    lastPhase.current = phase
    if (phase === 'improve') setTab('changes')
  }, [phase])

  // Go where the run needs you: the questions to pick the first round's, the prompt changes
  // after a round.
  const lastWait = useRef<string | null | undefined>(undefined)
  useEffect(() => {
    if (waitingAt === lastWait.current) return
    lastWait.current = waitingAt
    if (waitingAt === 'rounds') setTab('changes')
    if (waitingAt === 'exchanges' || waitingAt === 'review' || waitingAt === 'replayed') setTab('questions')
  }, [waitingAt])

  const act = async (command: CoachCommand) => {
    setBusy(true)
    setActionError(null)
    const problem = await send(command)
    setBusy(false)
    if (problem) setActionError(problem)
    return problem
  }

  if (error && !view) {
    return (
      <Frame onBack={onBack}>
        <div className="p-6">
          <Banner kind="error">{error}</Banner>
        </div>
      </Frame>
    )
  }
  if (!view || !run || !status) {
    return (
      <Frame onBack={onBack}>
        <div className="flex flex-1 items-center justify-center">
          <Spinner label="Loading the run" />
        </div>
      </Frame>
    )
  }

  const exchanges = run.state.exchanges ?? NO_EXCHANGES
  const working = view.active
  // Spinners mean "the coach is doing this now": not while it is paused or waiting for you.
  const running = working && status === 'running'
  const grading = working && ['intake', 'exchanges', 'overview', 'grading', 'review', 'replay', 'scoring'].includes(run.phase)
  const best = bestRound(run.state.rounds)

  const pickedCount = exchanges.filter((e) => picked.has(e.idx)).length
  const newRound = () => {
    setPicking(true)
    setTab('questions')
  }
  // Started: back to the prompt changes, to watch the round being written and verified.
  const startRound = async () => {
    const selected = exchanges.map((e) => e.idx).filter((idx) => picked.has(idx))
    if (!(await act({ type: 'new_round', selected }))) setTab('changes')
  }

  return (
    <Frame onBack={onBack}>
      <div className="shrink-0 space-y-2.5 border-b border-white/[0.06] px-5 py-3">
        <div className="flex items-center justify-between gap-3">
          <div className="flex min-w-0 items-center gap-2">
            <BackButton label="Back to runs" onClick={onBack} />
            <div className="min-w-0">
              <h2 className="truncate text-[15px] font-semibold tracking-tight">
                {run.prompt_set_tag}
                <span className="font-normal text-zinc-500"> · {run.profile_title}</span>
              </h2>
            </div>
            <StatusBadge status={status} />
            {working && connection !== 'open' ? <span className="text-[11px] text-amber-300">reconnecting…</span> : null}
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            {working && status === 'paused' ? (
              <Button size="sm" disabled={busy} onClick={() => void act({ type: 'resume' })}>
                Resume
              </Button>
            ) : working ? (
              <Button size="sm" variant="subtle" disabled={busy} onClick={() => void act({ type: 'pause' })}>
                Pause
              </Button>
            ) : null}
            {working ? (
              confirmCancel ? (
                <span className="flex items-center gap-1 text-xs text-zinc-400">
                  Stop this run?
                  <Button
                    size="sm"
                    variant="danger"
                    disabled={busy}
                    onClick={() => void act({ type: 'cancel' }).then(() => setConfirmCancel(false))}
                  >
                    Stop
                  </Button>
                  <Button size="sm" variant="subtle" onClick={() => setConfirmCancel(false)}>
                    Keep going
                  </Button>
                </span>
              ) : (
                <Button size="sm" variant="danger" onClick={() => setConfirmCancel(true)}>
                  Cancel
                </Button>
              )
            ) : null}
            {!working && (status === 'interrupted' || status === 'failed') ? (
              <Button
                size="sm"
                variant="primary"
                disabled={busy}
                onClick={async () => {
                  setBusy(true)
                  setActionError(await resume())
                  setBusy(false)
                }}
              >
                Resume run
              </Button>
            ) : null}
          </div>
        </div>
        <Stepper phase={run.phase} status={status} />
        {running ? <NowLine view={view} /> : null}
      </div>

      <div className="shrink-0 space-y-2 px-5 pt-3 empty:hidden">
        {error ? <Banner kind="warning">{error}</Banner> : null}
        {status === 'failed' && run.error ? (
          <Banner kind="error">
            The run stopped: {run.error.replace(/\.+$/, '')}.
            {/resume/i.test(run.error) ? null : ' Resume it to try the failed steps again; finished work is kept.'}
          </Banner>
        ) : null}
        {status === 'interrupted' ? (
          <Banner kind="warning">The run was interrupted (the server restarted). Resume it to carry on from where it stopped.</Banner>
        ) : null}
        {waitingAt === 'review' ? (
          <Banner kind="warning">
            {CHECKPOINT_TEXT.review} Correct any grade, or add what the coach could not know; your notes go to the rewrite.
            <Button size="sm" variant="primary" className="ml-2" disabled={busy} onClick={() => void act({ type: 'review_done' })}>
              Continue
            </Button>
          </Banner>
        ) : null}
        {isPicking && tab === 'questions' ? (
          <Banner kind="warning">
            <p>
              Tick the questions round {pick.round} learns from. The ones you leave out are held out, to check the rewrite works
              on questions it was not written from.
            </p>
            <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
              <span className="mr-auto text-xs text-amber-200/80">
                {pickedCount} of {exchanges.length} picked
                {exchanges.length - pickedCount
                  ? ` · ${exchanges.length - pickedCount} held out`
                  : ' · none held out, so there is no held-out check'}
              </span>
              <Button size="sm" variant="subtle" disabled={busy} onClick={() => pick.setAll(pickedCount !== exchanges.length)}>
                {pickedCount === exchanges.length ? 'Clear all' : 'Pick all'}
              </Button>
              {waitingAt === 'rounds' ? (
                <Button
                  size="sm"
                  variant="subtle"
                  disabled={busy}
                  onClick={() => {
                    setPicking(false)
                    setTab('changes')
                  }}
                >
                  Cancel
                </Button>
              ) : null}
              <Button size="sm" variant="primary" disabled={busy || pickedCount === 0} onClick={() => void startRound()}>
                {busy ? 'Starting…' : `Start round ${pick.round}`}
              </Button>
            </div>
          </Banner>
        ) : isPicking ? (
          <Banner kind="warning">
            {waitingAt === 'replayed' ? CHECKPOINT_TEXT.replayed : `Picking the questions round ${pick.round} learns from.`}
            <Button size="sm" className="ml-2" onClick={() => setTab('questions')}>
              Pick the questions
            </Button>
          </Banner>
        ) : waitingAt === 'rounds' && tab !== 'changes' ? (
          <Banner kind="warning">
            {CHECKPOINT_TEXT.rounds}
            <Button size="sm" className="ml-2" onClick={() => setTab('changes')}>
              See the rounds
            </Button>
          </Banner>
        ) : null}
        {actionError ? <Banner kind="error">{actionError}</Banner> : null}
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-5 gap-4 p-4">
        <Card className="col-span-2 flex min-h-0 flex-col overflow-hidden">
          <TranscriptPanel transcript={run.transcript} exchanges={exchanges} selected={selected} onSelect={(idx) => {
            setSelected(idx)
            if (tab !== 'questions' && waitingAt !== 'exchanges') setTab('questions')
          }} />
        </Card>
        <Card className="col-span-3 flex min-h-0 flex-col overflow-hidden">
          <Tabs<Tab>
            value={tab}
            onChange={setTab}
            tabs={[
              { key: 'overview', label: 'Overview' },
              { key: 'questions', label: 'Questions', badge: exchanges.length ? <Count n={exchanges.length} /> : undefined },
              {
                key: 'changes',
                label: 'Prompt changes',
                badge: best?.gate?.passed ? <span className="text-emerald-400">✓</span> : undefined,
              },
              { key: 'activity', label: 'Activity' },
            ]}
          />
          {/* Keyed by tab, so each tab opens at its top rather than at the last one's scroll. */}
          <div key={tab} className="min-h-0 flex-1 overflow-y-auto p-4">
            {tab === 'overview' ? (
              <OverviewTab view={view} running={running} />
            ) : tab === 'questions' ? (
              waitingAt === 'exchanges' ? (
                <ConfirmQuestions transcript={run.transcript} exchanges={exchanges} send={send} />
              ) : (
                <QuestionsTab
                  transcript={run.transcript}
                  exchanges={exchanges}
                  live={view.live}
                  selected={selected}
                  onSelect={setSelected}
                  canEdit={working}
                  grading={grading}
                  running={running}
                  send={send}
                  pick={isPicking ? pick : undefined}
                />
              )
            ) : tab === 'changes' ? (
              <ChangesTab
                run={run}
                waitingAt={waitingAt ?? null}
                working={working}
                conflict={view.conflict}
                send={send}
                onNewRound={newRound}
                onOpenQuestion={openQuestion}
              />
            ) : (
              <ActivityTab view={view} working={working} send={send} />
            )}
          </div>
        </Card>
      </div>
    </Frame>
  )
}

function Frame({ onBack, children }: { onBack: () => void; children: ReactNode }) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !(event.target instanceof HTMLTextAreaElement || event.target instanceof HTMLInputElement)) onBack()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onBack])
  return <div className="flex min-h-0 flex-1 flex-col">{children}</div>
}

function Count({ n }: { n: number }) {
  return <span className="rounded-full bg-white/[0.08] px-1.5 text-[10px] text-zinc-400">{n}</span>
}

/** What the coach is doing right now, under the steps: the reply being written, else the
 * run's latest log line ("Grading your 4 answers."). */
function NowLine({ view }: { view: CoachView }) {
  const latest = useMemo(() => [...view.activity].reverse().find((item) => item.kind === 'log')?.text, [view.activity])
  const label = view.progress
    ? `Writing: ${view.progress.label} · ${(view.progress.chars / 1000).toFixed(1)}k characters`
    : (latest ?? 'Working…')
  return <Spinner size="sm" label={label} className="text-[11px] text-zinc-400" />
}

function OverviewTab({ view, running }: { view: CoachView; running: boolean }) {
  const { run } = view
  const overview = run.state.overview
  const summary = run.state.summary
  const exchanges = run.state.exchanges ?? []
  const yours = exchanges.map((e) => e.override?.overall ?? e.human?.overall).filter((v): v is number => v !== undefined)
  const sessions = exchanges.map((e) => e.session?.overall).filter((v): v is number => v !== undefined)
  const mean = (values: number[]) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : null)

  if (!overview) {
    return running ? (
      <Spinner label="The coach is reading the interview…" />
    ) : (
      <p className="text-sm text-zinc-500">{view.active ? 'The coach is reading the interview.' : 'No overview yet.'}</p>
    )
  }
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-3 gap-2">
        <Stat label="The interview overall" value={<Score value={overview.overall} />} />
        <Stat label="Your answers" value={<Score value={mean(yours)} />} hint={yours.length ? `${yours.length} graded` : undefined} />
        <Stat
          label="The session’s answers"
          value={<Score value={mean(sessions)} />}
          hint={summary?.mean_gain !== undefined && summary?.passed ? `rewrite ${signed(summary.mean_gain, 1)}` : undefined}
        />
      </div>
      <Card className="space-y-2 px-4 py-3 text-[13px] leading-relaxed text-zinc-300">
        <p className="text-zinc-100">{overview.summary}</p>
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[12.5px]">
          <dt className="text-zinc-500">Role</dt>
          <dd>{overview.role}</dd>
          <dt className="text-zinc-500">Interview</dt>
          <dd>{overview.interview_type}</dd>
          <dt className="text-zinc-500">Interviewer</dt>
          <dd>{overview.interviewer_style}</dd>
          <dt className="text-zinc-500">How it went</dt>
          <dd>{overview.outcome_signals}</dd>
        </dl>
        {overview.topics.length ? (
          <div className="flex flex-wrap gap-1 pt-1">
            {overview.topics.map((topic) => (
              <span key={topic} className="rounded bg-white/[0.06] px-1.5 py-0.5 text-[11px] text-zinc-300">
                {topic}
              </span>
            ))}
          </div>
        ) : null}
      </Card>
      <div className="grid gap-3 md:grid-cols-2">
        <Card className="px-4 py-3">
          <Label>Went well</Label>
          <ul className="list-inside list-disc space-y-1 text-[12.5px] text-zinc-300 marker:text-emerald-400">
            {overview.went_well.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </Card>
        <Card className="px-4 py-3">
          <Label>Went badly</Label>
          <ul className="list-inside list-disc space-y-1 text-[12.5px] text-zinc-300 marker:text-amber-400">
            {overview.went_badly.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </Card>
      </div>
      {run.usage.calls ? (
        <p className="text-[11px] text-zinc-600">
          {run.usage.calls} coach model calls · {Math.round((run.usage.sent_chars ?? 0) / 1000)}k characters sent
        </p>
      ) : null}
    </div>
  )
}

function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="rounded-lg bg-white/[0.03] px-3 py-2 ring-1 ring-inset ring-white/[0.05]">
      <p className="text-[10.5px] uppercase tracking-wide text-zinc-500">{label}</p>
      <div className="mt-1 flex items-baseline gap-2">
        {value ?? <span className="text-zinc-600">–</span>}
        {hint ? <span className="text-[11px] text-zinc-500">{hint}</span> : null}
      </div>
    </div>
  )
}

function ActivityTab({
  view,
  working,
  send,
}: {
  view: CoachView
  working: boolean
  send: (command: CoachCommand) => Promise<string | null>
}) {
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const end = useRef<HTMLDivElement | null>(null)
  const streaming = useMemo(() => Object.values(view.live).filter((r) => !r.done).slice(-3), [view.live])

  useEffect(() => {
    end.current?.scrollIntoView({ block: 'end' })
  }, [view.activity.length])

  const sendNote = async () => {
    const text = note.trim()
    if (!text) return
    setBusy(true)
    setError(null)
    const problem = await send({ type: 'note', text })
    setBusy(false)
    if (problem) setError(problem)
    else setNote('')
  }

  const tone = { info: 'text-zinc-300', good: 'text-emerald-300', bad: 'text-red-300', warn: 'text-amber-300', you: 'text-accent-300' }

  return (
    <div className="flex min-h-full flex-col gap-3">
      {streaming.length ? (
        <div className="space-y-2">
          {streaming.map((r) => (
            <div key={`${r.key}/${r.variant}/${r.sample}`} className="rounded-md bg-white/[0.03] px-3 py-2">
              <p className="mb-1 font-mono text-[10.5px] text-zinc-500">
                {r.key.toUpperCase()} · {r.variant === 'baseline' ? 'your current prompts' : `rewrite ${r.variant.replace('round', 'round ')}`} · take{' '}
                {r.sample + 1}
              </p>
              <p className="line-clamp-3 text-[12px] leading-relaxed text-zinc-300">
                {(r.primary || r.quick).slice(-400)}
                <span className="ml-0.5 inline-block h-3 w-1.5 animate-pulse bg-accent-400 align-middle" />
              </p>
            </div>
          ))}
        </div>
      ) : null}

      <div className="flex-1 space-y-1">
        {view.activity.length === 0 ? <p className="text-sm text-zinc-500">Nothing yet.</p> : null}
        {view.activity.map((item, i) => (
          <div key={`${item.seq ?? 'live'}-${i}`} className="flex gap-3 text-[12.5px] leading-relaxed">
            <span className="w-[4.5rem] shrink-0 whitespace-nowrap pt-px font-mono text-[11px] text-zinc-600">
              {new Date(item.at).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
            </span>
            <span className={tone[item.tone]}>{item.text}</span>
          </div>
        ))}
        <div ref={end} />
      </div>

      {working ? (
        // Pinned to the bottom of the tab, over the feed as it scrolls.
        <div className="sticky -bottom-4 -mx-4 -mb-4 shrink-0 space-y-1.5 border-t border-white/[0.06] bg-zinc-900 px-4 pb-4 pt-3">
          <p className="text-xs text-zinc-500">
            Steer the coach: “focus on the system design answers”, “I prefer shorter answers”. It reads notes before
            rewriting the prompts.
          </p>
          <div className="flex gap-2">
            <textarea
              className={`${inputStyles} min-h-[40px] flex-1 resize-y py-1.5 text-[12.5px]`}
              value={note}
              maxLength={2000}
              placeholder="A note for the coach"
              onChange={(event) => setNote(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
                  event.preventDefault()
                  void sendNote()
                }
              }}
            />
            <Button variant="primary" disabled={busy || !note.trim()} onClick={() => void sendNote()}>
              Send
            </Button>
          </div>
          {error ? <p className="text-xs text-red-300">{error}</p> : null}
        </div>
      ) : null}
    </div>
  )
}
