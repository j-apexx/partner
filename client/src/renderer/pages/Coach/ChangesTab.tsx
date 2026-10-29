/**
 * Rewrite & verify, one round at a time. Each round learns from the questions you pick for it
 * in the Questions tab (the rest are held out, to check it did not just fit those), rewrites
 * both prompts, and is
 * verified against your current ones on fresh replays judged blind. After a round the run waits:
 * start a new round, edit a round (verified as a round of its own), approve one round to apply
 * its prompts and finish, or finish without changes.
 */

import { createContext, useContext, useEffect, useMemo, useState } from 'react'

import {
  CONTRACT,
  PARTS,
  PART_LABEL,
  bestRoundFor,
  changedPart,
  diffLines,
  diffWords,
  keptShare,
  partJudgment,
  roundGates,
} from '@shared/coach'
import type { CoachCommand } from '@shared/protocol'
import type { CoachGate, CoachPart, CoachRound, CoachRun } from '@shared/types'

import { Banner, Button, Card, inputStyles } from '../../ui'
import { Label, percent, signed } from './parts'

type Send = (command: CoachCommand) => Promise<string | null>

/** Opens a question's analysis in the Questions tab, by its index. */
const OpenQuestion = createContext<((idx: number) => void) | null>(null)

/** "Q3", as a link to that question's analysis in the Questions tab. */
function QuestionLink({ idx, className = '' }: { idx: number; className?: string }) {
  const open = useContext(OpenQuestion)
  if (!open) return <span className={className}>Q{idx + 1}</span>
  return (
    <button
      type="button"
      title={`Open Q${idx + 1}'s analysis in the Questions tab`}
      onClick={() => open(idx)}
      className={`text-accent-300 hover:underline ${className}`}
    >
      Q{idx + 1}
    </button>
  )
}

/** A comma-separated list of question links. */
function QuestionLinks({ ids }: { ids: number[] }) {
  return (
    <>
      {ids.map((idx, i) => (
        <span key={idx}>
          {i ? ', ' : ''}
          <QuestionLink idx={idx} />
        </span>
      ))}
    </>
  )
}

export function ChangesTab({
  run,
  waitingAt,
  working,
  conflict,
  send,
  onNewRound,
  onOpenQuestion,
}: {
  run: CoachRun
  /** The checkpoint the run is waiting at, if any. */
  waitingAt: string | null
  /** A task is working on the run now. */
  working: boolean
  conflict: string | null
  send: Send
  /** Pick the questions for a new round: in the Questions tab, where the round is started. */
  onNewRound: () => void
  /** Show a question's analysis in the Questions tab. */
  onOpenQuestion: (idx: number) => void
}) {
  const rounds = run.state.rounds ?? []
  const last = rounds[rounds.length - 1] ?? null
  // A new round joins the list only once its rewrite is written: until then it is shown as
  // being written, so starting a round shows it at once. (An edited round joins at once, and
  // is still verifying meanwhile, so it never shows here.)
  const writing =
    !run.state.decision &&
    working &&
    run.phase === 'improve' &&
    rounds.every((r) => r.status === 'verified' || r.status === 'failed' || r.status === 'lint_failed')
  const [chosen, setChosen] = useState<number | null>(null)
  const round = rounds.find((r) => r.n === chosen) ?? (writing ? null : last)
  // A round can be started, edited or approved only while the run waits after one.
  const betweenRounds = waitingAt === 'rounds'

  // Follow the newest round as the run produces it.
  const count = rounds.length
  useEffect(() => {
    setChosen(null)
  }, [count, writing])

  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const act = async (command: CoachCommand) => {
    setBusy(true)
    setError(null)
    const problem = await send(command)
    setBusy(false)
    if (problem) setError(problem)
    return problem
  }

  const decision = run.state.decision
  const applied = run.state.applied_parts ?? {}
  const appliedText = PARTS.filter((part) => applied[part] !== undefined)
    .map((part) => `the ${PART_LABEL[part].toLowerCase()} from round ${applied[part]}`)
    .join(' and ')

  if (!rounds.length) {
    if (waitingAt === 'replayed') {
      return (
        <div className="space-y-3">
          <Banner kind="warning">
            The replays are graded. Pick the questions the first rewrite learns from, in the Questions tab; the ones you
            leave out are held out, to check the rewrite works on questions it was not written from.
            <Button size="sm" variant="primary" className="ml-2" disabled={busy} onClick={onNewRound}>
              Pick the questions
            </Button>
          </Banner>
          {error ? <Banner kind="error">{error}</Banner> : null}
          <div className="flex justify-end">
            <Button variant="subtle" size="sm" disabled={busy} onClick={() => void act({ type: 'reject' })}>
              Finish without rewriting
            </Button>
          </div>
        </div>
      )
    }
    return (
      <p className="text-sm text-zinc-500">
        {decision === 'rejected'
          ? 'Finished without rewriting your prompts.'
          : working && run.phase === 'improve'
            ? 'Writing the first rewrite of your prompts…'
            : 'The rewrite comes once the session’s answers are graded and you have picked the questions it learns from.'}
      </p>
    )
  }

  return (
    <div className="space-y-3">
      {appliedText ? (
        <Banner kind="info">
          Applied {appliedText} to “{run.prompt_set_tag}”. The previous version is kept: restore it from the prompt set’s
          history.
        </Banner>
      ) : decision === 'rejected' ? (
        <Banner kind="info">You finished without changes. Your prompt set is unchanged.</Banner>
      ) : betweenRounds ? (
        <Banner kind="warning">
          Round {last?.n} is done. Approve a round to apply its prompts and finish, or start a new round.
        </Banner>
      ) : null}

      <div className="flex flex-wrap items-center gap-1.5">
        {rounds.map((r) => (
          <button
            key={r.n}
            type="button"
            onClick={() => setChosen(r.n)}
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium ring-1 ring-inset transition-colors ${
              round?.n === r.n
                ? 'bg-white/[0.08] text-zinc-100 ring-white/[0.12]'
                : 'text-zinc-400 ring-white/[0.06] hover:text-zinc-200'
            }`}
          >
            Round {r.n}
            {r.source === 'user' ? ' (your edit)' : ''}
            <RoundMark run={run} round={r} />
          </button>
        ))}
        {writing ? (
          <button
            type="button"
            onClick={() => setChosen(null)}
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium ring-1 ring-inset transition-colors ${
              round === null
                ? 'bg-white/[0.08] text-zinc-100 ring-white/[0.12]'
                : 'text-zinc-400 ring-white/[0.06] hover:text-zinc-200'
            }`}
          >
            Round {count + 1}
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-accent-400" />
          </button>
        ) : null}
        {!decision ? (
          <button
            type="button"
            disabled={!betweenRounds || busy}
            title={betweenRounds ? 'Pick the questions for another round, in the Questions tab' : 'Once the last round is done'}
            onClick={onNewRound}
            className="flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium text-accent-300 ring-1 ring-inset ring-accent-500/25 transition-colors hover:bg-accent-500/10 disabled:pointer-events-none disabled:opacity-40"
          >
            + New round
          </button>
        ) : null}
      </div>

      {round ? (
        <OpenQuestion.Provider value={onOpenQuestion}>
          <RoundDetail
            key={round.n}
            run={run}
            round={round}
            canAct={betweenRounds && !decision}
            conflict={conflict}
            send={send}
            onPick={setChosen}
          />
        </OpenQuestion.Provider>
      ) : writing ? (
        <p className="text-sm text-zinc-500">Writing round {count + 1}’s rewrite of your prompts…</p>
      ) : null}

      {betweenRounds && !decision ? (
        <div className="flex justify-end border-t border-white/[0.06] pt-3">
          <Button variant="subtle" size="sm" disabled={busy} onClick={() => void act({ type: 'reject' })}>
            Finish without changes
          </Button>
        </div>
      ) : null}
    </div>
  )
}

function RoundMark({ run, round }: { run: CoachRun; round: CoachRound }) {
  if (round.status === 'lint_failed') return <span className="text-red-400">✗</span>
  if (round.status === 'verifying') return <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-accent-400" />
  const all = Object.values(roundGates(round, run.baseline)).filter((g): g is CoachGate => Boolean(g))
  // A prompt its replays never got to is no verdict either way.
  const gates = all.filter((g) => !g.untested)
  const passed = gates.filter((g) => g.passed).length
  if (gates.length && passed === gates.length) return <span className="text-emerald-400">✓</span>
  if (passed) return <span className="text-amber-300" title="One prompt passed">½</span>
  if (!gates.length && all.length) return <span className="text-amber-300" title="Not tested">?</span>
  return <span className="text-red-400">✗</span>
}

function RoundDetail({
  run,
  round,
  canAct,
  conflict,
  send,
  onPick,
}: {
  run: CoachRun
  round: CoachRound
  /** The run is waiting between rounds, so this round can be edited or approved. */
  canAct: boolean
  conflict: string | null
  send: Send
  onPick: (round: number) => void
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // Approving a round with a prompt that did not pass asks first.
  const [confirming, setConfirming] = useState(false)
  // Set once an approve was sent, to repeat it over a conflict.
  const [approved, setApproved] = useState<{ unverified: boolean } | null>(null)

  const finished = round.status === 'verified' || round.status === 'failed'
  const gates = roundGates(round, run.baseline)
  const changed = PARTS.filter((part) => changedPart(round, run.baseline, part))
  const notPassed = changed.filter((part) => !gates[part]?.passed)
  const exchanges = run.state.exchanges ?? []
  // The picked questions no change addresses, with the rewriter's reason where it gave one.
  // Runs from before the rewriter was asked for reasons have no `left_alone` and show none.
  const untouched = (() => {
    if (!round.selected || !round.left_alone) return []
    const addressed = new Set(round.changelog.flatMap((c) => c.addresses.map((n) => n - 1)))
    const reasons = new Map(round.left_alone.map((l) => [l.exchange - 1, l.why]))
    return round.selected
      .filter((idx) => !addressed.has(idx))
      .map((idx) => ({ idx, why: reasons.get(idx) }))
  })()

  const perform = async (command: CoachCommand) => {
    setBusy(true)
    setError(null)
    const problem = await send(command)
    setBusy(false)
    if (problem) setError(problem)
    return problem
  }
  const approve = async (unverified: boolean, force = false) => {
    setApproved({ unverified })
    setConfirming(false)
    await perform({
      type: 'approve',
      round: round.n,
      ...(unverified ? { unverified: true } : {}),
      ...(force ? { force: true } : {}),
    })
  }

  return (
    <div className="space-y-3">
      {round.selected ? (
        <p className="text-xs text-zinc-500">
          Learned from {round.selected.length ? <QuestionLinks ids={round.selected} /> : 'no question'}
          {round.selected.length < exchanges.length ? (
            <>
              {' · held out '}
              <QuestionLinks ids={exchanges.filter((e) => !round.selected!.includes(e.idx)).map((e) => e.idx)} />
            </>
          ) : (
            ' · nothing held out'
          )}
        </p>
      ) : null}

      {PARTS.map((part) => (
        <PartCard
          key={part}
          run={run}
          round={round}
          part={part}
          canEdit={canAct && round.status !== 'verifying'}
          busy={busy}
          onVerifyEdit={(text) => perform({ type: 'edit_round', round: round.n, [CONTRACT[part]]: text })}
          onPick={onPick}
        />
      ))}

      {round.changelog.length || untouched.length ? (
        <Card className="px-4 py-3">
          <Label>What changed</Label>
          {round.changelog.length ? (
            <ul className="space-y-1.5 text-[12.5px] leading-relaxed text-zinc-300">
              {round.changelog.map((c, i) => (
                <li key={i}>
                  <span className="text-zinc-100">{c.change}</span>
                  <span className="text-zinc-400"> — {c.why}</span>
                  {c.addresses.length ? (
                    <span className="ml-1 font-mono text-[11px] text-zinc-500">
                      (<QuestionLinks ids={c.addresses.map((n) => n - 1).filter((i) => i >= 0 && i < exchanges.length)} />)
                    </span>
                  ) : null}
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-[12.5px] text-zinc-400">No changes proposed.</p>
          )}
          {untouched.length ? (
            <>
              <p className="mb-1 mt-3 text-[12px] font-medium text-zinc-400">Left alone</p>
              <ul className="space-y-1 text-[12.5px] leading-relaxed text-zinc-400">
                {untouched.map(({ idx, why }) => (
                  <li key={idx}>
                    <span className="font-mono text-[11px] text-zinc-500">
                      <QuestionLinks ids={[idx]} />
                    </span>
                    <span> — {why ?? 'no reason given'}</span>
                  </li>
                ))}
              </ul>
            </>
          ) : null}
        </Card>
      ) : null}

      {round.profile_suggestions.length ? (
        <Card className="px-4 py-3">
          <Label>Add to your profile</Label>
          <p className="mb-1.5 text-xs text-zinc-500">
            Facts the session lacked. They belong in your profile, not in the prompts, so they are never applied for you.
          </p>
          <ul className="space-y-1.5 text-[12.5px] leading-relaxed text-zinc-300">
            {round.profile_suggestions.map((s, i) => (
              <li key={i}>
                <span className="text-zinc-100">{s.suggestion}</span>
                <span className="text-zinc-400"> — {s.why}</span>
              </li>
            ))}
          </ul>
        </Card>
      ) : null}

      {round.lint?.length && round.status === 'lint_failed' ? (
        <Banner kind="warning">Refused before testing: {round.lint.join('; ')}.</Banner>
      ) : null}
      {conflict && canAct && approved ? (
        <Banner kind="warning">
          Your prompt set was edited after this run started; applying replaces those edits.
          <Button size="sm" className="ml-2" disabled={busy} onClick={() => void approve(approved.unverified, true)}>
            Apply anyway
          </Button>
        </Banner>
      ) : null}
      {error ? <Banner kind="error">{error}</Banner> : null}

      {canAct && finished && changed.length ? (
        confirming ? (
          <Banner kind="warning">
            Round {round.n}’s {notPassed.map((part) => PART_LABEL[part].toLowerCase()).join(' and ')}{' '}
            did not pass verification. Apply this round anyway?
            <span className="ml-2 inline-flex gap-1.5">
              <Button size="sm" variant="primary" disabled={busy} onClick={() => void approve(true)}>
                Apply anyway
              </Button>
              <Button size="sm" variant="subtle" disabled={busy} onClick={() => setConfirming(false)}>
                Back
              </Button>
            </span>
          </Banner>
        ) : (
          <div className="flex items-center justify-end gap-2">
            <span className="mr-auto text-xs text-zinc-500">
              Applies this round’s {changed.map((part) => PART_LABEL[part].toLowerCase()).join(' and ')} and finishes the run.
            </span>
            <Button
              variant="primary"
              disabled={busy}
              onClick={() => (notPassed.length ? setConfirming(true) : void approve(false))}
            >
              {busy ? 'Working…' : `Approve round ${round.n}`}
            </Button>
          </div>
        )
      ) : null}
    </div>
  )
}

/** One prompt in one round: how its rewrite did, and what changed. */
function PartCard({
  run,
  round,
  part,
  canEdit,
  busy,
  onVerifyEdit,
  onPick,
}: {
  run: CoachRun
  round: CoachRound
  part: CoachPart
  canEdit: boolean
  busy: boolean
  onVerifyEdit: (text: string) => Promise<string | null>
  onPick: (round: number) => void
}) {
  const label = PART_LABEL[part]
  const proposed = round[CONTRACT[part]]
  const before = run.baseline[CONTRACT[part]]
  const [editing, setEditing] = useState(false)
  const [text, setText] = useState(proposed)
  const edited = text.trim() !== proposed.trim()
  const changed = changedPart(round, run.baseline, part)
  const gate = roundGates(round, run.baseline)[part]
  const appliedFrom = run.state.applied_parts?.[part]
  const kept = run.state.declined_parts?.includes(part)
  const elsewhere = bestRoundFor(run.state.rounds, run.baseline, part)

  return (
    <Card className="px-4 py-3">
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <span className="text-[13px] font-semibold text-zinc-100">{label}</span>
        <PartStatus round={round} changed={changed} gate={gate} />
        {appliedFrom !== undefined ? (
          <span className="rounded-full bg-sky-500/15 px-2 py-0.5 text-[11px] font-semibold text-sky-300">
            Applied from round {appliedFrom}
          </span>
        ) : kept ? (
          <span className="rounded-full bg-white/[0.06] px-2 py-0.5 text-[11px] font-semibold text-zinc-400">Kept yours</span>
        ) : null}
      </div>

      {!changed ? (
        <p className="text-[12.5px] text-zinc-400">
          This round left your {label.toLowerCase()} as it is.
          {elsewhere && elsewhere.n !== round.n ? (
            <>
              {' '}
              Round {elsewhere.n}’s version passed:{' '}
              <button type="button" className="text-accent-300 hover:underline" onClick={() => onPick(elsewhere.n)}>
                see round {elsewhere.n}
              </button>
              .
            </>
          ) : null}
        </p>
      ) : (
        <>
          <Verification round={round} part={part} gate={gate} />
          <div className="mt-3">
            <div className="mb-1 flex items-center justify-between gap-2">
              <span className="text-[12px] font-medium text-zinc-300">Against what you have now</span>
              {canEdit ? (
                <Button size="sm" variant="subtle" onClick={() => setEditing((on) => !on)}>
                  {editing ? 'Show the changes' : 'Edit'}
                </Button>
              ) : null}
            </div>
            {editing ? (
              <>
                <ContractEditor value={text} onChange={setText} />
                <div className="mt-2 flex items-center justify-end gap-2">
                  <span className="mr-auto text-xs text-zinc-500">
                    Your edit is replayed and judged as a new round, which you can then approve.
                  </span>
                  <Button
                    size="sm"
                    variant="primary"
                    disabled={busy || !edited}
                    onClick={() =>
                      void onVerifyEdit(text).then((problem) => {
                        if (!problem) setEditing(false)
                      })
                    }
                  >
                    Verify my edit
                  </Button>
                </div>
              </>
            ) : (
              <Diff before={before} after={text} />
            )}
          </div>
        </>
      )}
    </Card>
  )
}

function PartStatus({ round, changed, gate }: { round: CoachRound; changed: boolean; gate: CoachGate | null }) {
  if (!changed) return <span className="text-[11px] text-zinc-500">Unchanged in this round</span>
  if (round.status === 'lint_failed') {
    return <span className="rounded-full bg-red-500/15 px-2 py-0.5 text-[11px] font-semibold text-red-300">Refused</span>
  }
  if (!gate) {
    return <span className="rounded-full bg-accent-500/15 px-2 py-0.5 text-[11px] font-semibold text-accent-300">Verifying…</span>
  }
  if (gate.untested) {
    return <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] font-semibold text-amber-300">Not tested</span>
  }
  return (
    <span
      className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
        gate.passed ? 'bg-emerald-500/15 text-emerald-300' : 'bg-red-500/15 text-red-300'
      }`}
    >
      {gate.passed ? 'Verified' : 'Did not pass'}
    </span>
  )
}

function Verification({ round, part, gate }: { round: CoachRound; part: CoachPart; gate: CoachGate | null }) {
  const perQuestion = useMemo(() => {
    return Object.entries(round.judgments ?? {})
      .map(([key, pairs]) => {
        const valid = pairs.map((p) => partJudgment(p, part)).filter((p): p is NonNullable<typeof p> => Boolean(p))
        const wins = valid.filter((p) => p.winner === 'candidate').length
        const losses = valid.filter((p) => p.winner === 'baseline').length
        const mean = (values: number[]) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : null)
        return {
          key,
          compared: valid.length,
          wins,
          losses,
          candidate: mean(valid.map((p) => p.candidate_score)),
          baseline: mean(valid.map((p) => p.baseline_score)),
          reason: valid[valid.length - 1]?.reason ?? '',
        }
      })
      .filter((q) => q.compared)
  }, [round.judgments, part])

  if (!gate) {
    return (
      <p className="text-[12.5px] text-zinc-400">
        {round.status === 'lint_failed'
          ? 'This rewrite was refused before it was tested.'
          : `Verifying: replaying every question under the old and the new prompts and comparing the ${
              part === 'quick' ? 'pre-answers' : 'answers'
            } blind. ${perQuestion.length ? `${perQuestion.length} questions compared so far.` : ''}`}
      </p>
    )
  }
  if (gate.untested) {
    // Its numbers are of comparisons that never happened.
    return (
      <p className="text-[12.5px] text-amber-300/90">
        This rewrite was {gate.reasons[0] ?? 'not tested'}. It is neither better nor worse than yours as far as
        anyone knows, so it is not offered.
      </p>
    )
  }
  const m = gate.metrics
  const right = m.verdict_right_rate as { baseline: number | null; candidate: number | null } | undefined
  return (
    <div>
      <p className="mb-2 text-xs text-zinc-500">
        {part === 'quick' ? 'Its pre-answers' : 'Its full answers'} against your current prompt’s, on fresh replays judged blind
      </p>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Metric label="Comparisons won" value={m.decided ? `${m.wins}/${m.decided}` : '–'} hint={percent(m.win_rate)} />
        <Metric label="Mean score" value={signed(m.mean_gain)} />
        <Metric label="Held-out questions" value={signed(m.holdout_gain)} />
        {part === 'quick' && right && right.candidate != null ? (
          <Metric
            label="Verdict right"
            value={percent(right.candidate) ?? '–'}
            hint={right.baseline != null ? `was ${percent(right.baseline)}` : undefined}
          />
        ) : (
          <Metric label="Earlier runs" value={signed(m.regression_gain)} />
        )}
      </div>
      {m.register ? <RegisterRow register={m.register} /> : null}
      {gate.reasons.length ? (
        <ul className="mt-2 list-inside list-disc text-[12px] text-red-300/90">
          {gate.reasons.map((reason) => (
            <li key={reason}>{reason}</li>
          ))}
        </ul>
      ) : null}
      {perQuestion.length ? (
        <details className="mt-2">
          <summary className="cursor-pointer text-xs text-zinc-400">Question by question</summary>
          <table className="mt-1.5 w-full text-left text-[12px]">
            <thead className="text-[10.5px] uppercase tracking-wide text-zinc-500">
              <tr>
                <th className="py-1 font-medium">Question</th>
                <th className="py-1 font-medium">New won</th>
                <th className="py-1 font-medium">Old → new</th>
                <th className="py-1 font-medium">Judge</th>
              </tr>
            </thead>
            <tbody className="text-zinc-300">
              {perQuestion.map((q) => (
                <tr key={q.key} className="border-t border-white/[0.04] align-top">
                  <td className="py-1 pr-2 font-mono text-[11px]">
                    {/^q\d+$/.test(q.key) ? <QuestionLink idx={Number(q.key.slice(1)) - 1} /> : q.key.toUpperCase()}
                  </td>
                  <td className="py-1 pr-2">
                    {q.wins} of {q.wins + q.losses}
                  </td>
                  <td className="whitespace-nowrap py-1 pr-2 font-mono text-[11px]">
                    {q.baseline?.toFixed(1) ?? '–'} → {q.candidate?.toFixed(1) ?? '–'}
                  </td>
                  <td className="py-1 text-zinc-400">{q.reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      ) : null}
    </div>
  )
}

/** What the gate measured on the answers themselves, the rewrite's against the current prompt's. */
const REGISTER: { key: string; label: string; fmt: (v: number) => string }[] = [
  { key: 'words', label: 'Words', fmt: (v) => v.toFixed(0) },
  { key: 'numbers_per_100', label: 'Numbers /100 words', fmt: (v) => v.toFixed(1) },
  { key: 'names_per_100', label: 'Names /100 words', fmt: (v) => v.toFixed(1) },
  { key: 'decimals', label: 'Decimal %s', fmt: (v) => v.toFixed(1) },
  { key: 'versions', label: 'Version numbers', fmt: (v) => v.toFixed(1) },
  { key: 'long_sentence_rate', label: 'Long sentences', fmt: (v) => `${Math.round(v * 100)}%` },
]

function RegisterRow({ register }: { register: NonNullable<CoachGate['metrics']['register']> }) {
  const rows = REGISTER.flatMap(({ key, label, fmt }) => {
    const metric = register[key]
    return metric && metric.candidate != null
      ? [{ key, label, fmt, candidate: metric.candidate, baseline: metric.baseline, ceiling: metric.ceiling }]
      : []
  })
  if (!rows.length) return null
  return (
    <div className="mt-2">
      <p className="mb-1 text-[11px] text-zinc-500">
        How its answers sound, measured: no more than before, and never much. An answer full of exact
        figures and product names reads as recited.
      </p>
      <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
        {rows.map(({ key, label, fmt, candidate, baseline, ceiling }) => {
          const over = candidate > Math.max(baseline ?? 0, ceiling)
          return (
            <div key={key} className={`rounded-lg px-2.5 py-2 ${over ? 'bg-red-400/10' : 'bg-white/[0.03]'}`}>
              <p className="text-[10.5px] uppercase tracking-wide text-zinc-500">{label}</p>
              <p className={`font-mono text-[13px] ${over ? 'text-red-300' : 'text-zinc-100'}`}>
                {fmt(candidate)}
                <span className="ml-1.5 text-[10.5px] text-zinc-500">
                  {baseline != null ? `was ${fmt(baseline)} · ` : ''}max {fmt(ceiling)}
                </span>
              </p>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function Metric({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-lg bg-white/[0.03] px-2.5 py-2">
      <p className="text-[10.5px] uppercase tracking-wide text-zinc-500">{label}</p>
      <p className="font-mono text-[15px] text-zinc-100">
        {value}
        {hint ? <span className="ml-1.5 text-[11px] text-zinc-500">{hint}</span> : null}
      </p>
    </div>
  )
}

type DiffItem =
  | { kind: 'same'; text: string }
  | { kind: 'change'; before: string; after: string }
  | { kind: 'fold'; count: number }

/** Unchanged lines, and blocks of changed ones (what went, what came). */
function diffItems(before: string, after: string): DiffItem[] {
  const items: DiffItem[] = []
  let dels: string[] = []
  let adds: string[] = []
  const flush = () => {
    if (dels.length || adds.length) items.push({ kind: 'change', before: dels.join('\n'), after: adds.join('\n') })
    dels = []
    adds = []
  }
  for (const line of diffLines(before, after)) {
    if (line.op === 'same') {
      flush()
      items.push({ kind: 'same', text: line.text })
    } else if (line.op === 'del') {
      dels.push(line.text)
    } else {
      adds.push(line.text)
    }
  }
  flush()
  return items
}

/** Unchanged lines more than two from a change fold into one line. */
function fold(items: DiffItem[]): DiffItem[] {
  const CONTEXT = 2
  const near = items.map((_, i) => items.slice(Math.max(0, i - CONTEXT), i + CONTEXT + 1).some((it) => it.kind === 'change'))
  const out: DiffItem[] = []
  let run = 0
  items.forEach((item, i) => {
    if (near[i]) {
      if (run) out.push({ kind: 'fold', count: run })
      run = 0
      out.push(item)
    } else {
      run += 1
    }
  })
  if (run) out.push({ kind: 'fold', count: run })
  return out
}

function Diff({ before, after }: { before: string; after: string }) {
  const items = useMemo(() => diffItems(before, after), [before, after])
  const changed = items.some((item) => item.kind === 'change')
  const [all, setAll] = useState(false)
  const shown = all ? items : fold(items)
  return (
    <div>
      <div className="mb-1 flex items-center justify-end">
        {changed ? (
          <button type="button" className="text-[11px] text-zinc-500 hover:text-zinc-300" onClick={() => setAll((on) => !on)}>
            {all ? 'Only the changes' : 'Whole prompt'}
          </button>
        ) : (
          <span className="text-[11px] text-zinc-500">Unchanged</span>
        )}
      </div>
      {changed ? (
        <div className="selectable max-h-96 overflow-auto rounded-md bg-black/20 py-1.5 font-mono text-[11.5px] leading-relaxed">
          {shown.map((item, i) =>
            item.kind === 'fold' ? (
              <div key={i} className="px-2.5 text-zinc-600">
                ⋯ {item.count} unchanged line{item.count === 1 ? '' : 's'}
              </div>
            ) : item.kind === 'same' ? (
              <div key={i} className="whitespace-pre-wrap px-2.5 text-zinc-500">
                {item.text || ' '}
              </div>
            ) : (
              <ChangeBlock key={i} before={item.before} after={item.after} />
            ),
          )}
        </div>
      ) : null}
    </div>
  )
}

/**
 * A changed block, word by word: removed words struck out in red, new ones in green. A block that
 * was mostly rewritten shows the old text and the new one whole instead.
 */
function ChangeBlock({ before, after }: { before: string; after: string }) {
  const words = useMemo(() => {
    if (!before || !after) return null
    const diff = diffWords(before, after)
    return keptShare(diff) < 0.5 ? null : diff
  }, [before, after])
  if (!words) {
    return (
      <>
        {before ? <WholeBlock text={before} removed /> : null}
        {after ? <WholeBlock text={after} /> : null}
      </>
    )
  }
  return (
    <div className="whitespace-pre-wrap border-l-2 border-accent-400/50 bg-white/[0.02] px-2.5 text-zinc-300">
      {words.map((word, i) =>
        word.op === 'same' ? (
          <span key={i}>{word.text}</span>
        ) : word.op === 'add' ? (
          <span key={i} className="rounded-sm bg-emerald-500/15 text-emerald-200">
            {word.text}
          </span>
        ) : (
          <span key={i} className="rounded-sm bg-red-500/10 text-red-300/80 line-through decoration-red-400/50">
            {word.text}
          </span>
        ),
      )}
    </div>
  )
}

function WholeBlock({ text, removed = false }: { text: string; removed?: boolean }) {
  return (
    <div
      className={`whitespace-pre-wrap border-l-2 px-2.5 ${
        removed
          ? 'border-red-500/60 bg-red-500/[0.06] text-red-300/80 line-through decoration-red-400/40'
          : 'border-emerald-500/60 bg-emerald-500/[0.06] text-emerald-200'
      }`}
    >
      {text}
    </div>
  )
}

function ContractEditor({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  return (
    <label className="block">
      <span className="mb-1 flex justify-end text-[12px] font-medium text-zinc-300">
        <span className="font-mono text-[11px] font-normal text-zinc-600">{value.length.toLocaleString()} / 20,000</span>
      </span>
      <textarea
        className={`${inputStyles} min-h-[180px] resize-y font-mono text-[11.5px] leading-relaxed`}
        value={value}
        maxLength={20000}
        spellCheck={false}
        onChange={(event) => onChange(event.target.value)}
      />
    </label>
  )
}
