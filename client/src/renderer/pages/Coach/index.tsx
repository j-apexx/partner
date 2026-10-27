/**
 * The Interview Coach (Max): give it an interview you had, and it grades your answers, replays the
 * interview through one of your prompt sets the way a live session would answer it, and rewrites
 * the set -- offering the rewrite only once it has beaten the current prompts on fresh replays,
 * judged blind. Nothing changes until you apply it, and every earlier version is kept.
 *
 * Three screens, in place of the dashboard's two columns as Settings is: the runs so far
 * (`CoachHome`), a new run (`NewRun`), and one run, live (`RunView`).
 *
 * A finished session's page opens it at a new run filled in from that session, or at one of the
 * session's runs (`start`). Opened that way, Back from the first screen returns to the session.
 */

import { useCallback, useEffect, useState } from 'react'

import type { CoachRunSummary } from '@shared/types'

import { Banner, Button, Card, RowDelete, Spinner, messageOf } from '../../ui'
import { formatDate } from '../SessionView'
import { NewRun } from './NewRun'
import { RunView } from './RunView'
import { BackButton, Score, StatusBadge, signed } from './parts'

export type CoachScreen = { kind: 'home' } | { kind: 'new'; sessionId?: string } | { kind: 'run'; id: string }

export function Coach({ onClose, start = { kind: 'home' } }: { onClose: () => void; start?: CoachScreen }) {
  const [screen, setScreen] = useState<CoachScreen>(start)
  // Opened from a session, the screen it opened on goes back to that session.
  const fromSession = start.kind !== 'home'
  const back = (from: CoachScreen) => (fromSession && from === start ? onClose() : setScreen({ kind: 'home' }))

  if (screen.kind === 'new') {
    return (
      <NewRun
        sessionId={screen.sessionId}
        backLabel={fromSession && screen === start ? 'Back to the session' : 'Back to runs'}
        onCancel={() => back(screen)}
        onStarted={(id) => setScreen({ kind: 'run', id })}
        onOpenRun={(id) => setScreen({ kind: 'run', id })}
      />
    )
  }
  if (screen.kind === 'run') {
    return <RunView key={screen.id} runId={screen.id} onBack={() => back(screen)} />
  }
  return (
    <CoachHome
      onClose={onClose}
      onNew={() => setScreen({ kind: 'new' })}
      onOpen={(id) => setScreen({ kind: 'run', id })}
    />
  )
}

function CoachHome({
  onClose,
  onNew,
  onOpen,
}: {
  onClose: () => void
  onNew: () => void
  onOpen: (id: string) => void
}) {
  const [runs, setRuns] = useState<CoachRunSummary[] | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    try {
      setRuns(await window.ms.coach.list())
      setError(null)
    } catch (cause) {
      setRuns([])
      setError(messageOf(cause) || 'The server could not be reached.')
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  const remove = async (id: string) => {
    try {
      await window.ms.coach.remove(id)
      setRuns((previous) => previous?.filter((run) => run.id !== id) ?? null)
    } catch (cause) {
      setError(messageOf(cause))
    }
  }

  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto w-full max-w-3xl px-6 py-5">
        <div className="mb-4 flex items-center justify-between gap-3">
          <div className="flex items-center gap-1.5">
            <BackButton label="Back to sessions" onClick={onClose} />
            <div>
              <h2 className="text-[15px] font-semibold tracking-tight">Interview Coach</h2>
              <p className="text-xs text-zinc-500">
                Grade an interview you had, and tune a prompt set so the next one goes better.
              </p>
            </div>
          </div>
          <Button variant="primary" onClick={onNew}>
            New run
          </Button>
        </div>

        <Card className="mb-4 px-4 py-3.5">
          <ol className="grid grid-cols-2 gap-x-6 gap-y-2 text-[12.5px] leading-relaxed text-zinc-400 md:grid-cols-4">
            <HowStep n={1} title="Grade">
              Every answer you gave is graded, reading the interviewer’s reaction to it.
            </HowStep>
            <HowStep n={2} title="Replay">
              The interview is replayed through your prompt set, the way a live session answers.
            </HowStep>
            <HowStep n={3} title="Rewrite & verify">
              A rewrite of the set has to beat it on fresh replays, judged blind, before it is offered.
            </HowStep>
            <HowStep n={4} title="Apply">
              You review the changes. Applying keeps the old version, so you can restore it.
            </HowStep>
          </ol>
        </Card>

        {error ? (
          <div className="mb-3">
            <Banner kind="error">{error}</Banner>
          </div>
        ) : null}

        {runs === null ? (
          <Spinner label="Loading runs" />
        ) : runs.length === 0 ? (
          <Card className="px-4 py-8 text-center text-sm text-zinc-500">
            No runs yet. Start one with an interview transcript and a prompt set.
          </Card>
        ) : (
          <Card className="divide-y divide-white/[0.04]">
            {runs.map((run) => (
              <div key={run.id} className="relative">
                <button
                  type="button"
                  onClick={() => onOpen(run.id)}
                  className="flex w-full items-center gap-3 px-4 py-3 pr-12 text-left transition-colors hover:bg-white/[0.03]"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="truncate text-sm font-medium text-zinc-100">{run.prompt_set_tag}</span>
                      <span className="truncate text-xs text-zinc-500">· {run.profile_title}</span>
                    </div>
                    <p className="mt-0.5 text-xs text-zinc-500">
                      {formatDate(run.created_at)}
                      {run.session_id ? ' · from a recorded session' : ''}
                      {run.summary?.questions ? ` · ${run.summary.questions} questions` : ''}
                      {run.summary?.decision === 'applied'
                        ? ' · applied'
                        : run.summary?.decision === 'rejected'
                          ? ' · rejected'
                          : run.status === 'completed' && run.summary && !run.summary.passed
                            ? ' · no verified improvement'
                            : ''}
                    </p>
                  </div>
                  <div className="flex shrink-0 items-center gap-1.5">
                    <Score value={run.summary?.candidate_mean} label="you" title="Your answers, on average" />
                    <Score value={run.summary?.session_mean} label="session" title="The session’s answers, on average" />
                    {run.summary?.passed ? (
                      <span
                        title="Mean score gain of the verified rewrite"
                        className="rounded-md bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[11px] text-emerald-300"
                      >
                        {signed(run.summary.mean_gain, 1)}
                      </span>
                    ) : null}
                    <StatusBadge status={run.status} />
                  </div>
                </button>
                <RowDelete
                  label="Delete run"
                  prompt="Delete this run and its history? Your prompt set is not changed."
                  onConfirm={() => remove(run.id)}
                  className="right-3 top-1/2 -translate-y-1/2"
                />
              </div>
            ))}
          </Card>
        )}
      </div>
    </div>
  )
}

function HowStep({ n, title, children }: { n: number; title: string; children: string }) {
  return (
    <li>
      <p className="mb-0.5 flex items-center gap-1.5 text-[12px] font-semibold text-zinc-200">
        <span className="flex h-4 w-4 items-center justify-center rounded-full bg-accent-500/20 text-[10px] text-accent-300">
          {n}
        </span>
        {title}
      </p>
      {children}
    </li>
  )
}
