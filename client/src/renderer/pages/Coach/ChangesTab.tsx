/**
 * The rewrites of the prompt set, and the evidence for each: what changed and why, and how it did
 * against the current prompts on fresh replays judged blind. Only a rewrite that passed can be
 * applied; one you edit is verified again first.
 */

import { useEffect, useMemo, useState } from 'react'

import { bestRound, diffLines, diffWords, keptShare } from '@shared/coach'
import type { CoachCommand } from '@shared/protocol'
import type { CoachRound, CoachRun } from '@shared/types'

import { Banner, Button, Card, inputStyles } from '../../ui'
import { Label, percent, signed } from './parts'

export function ChangesTab({
  run,
  waiting,
  working,
  conflict,
  send,
}: {
  run: CoachRun
  /** The run is waiting at the approve checkpoint. */
  waiting: boolean
  /** A task is working on the run now. */
  working: boolean
  conflict: string | null
  send: (command: CoachCommand) => Promise<string | null>
}) {
  const rounds = run.state.rounds ?? []
  const best = bestRound(rounds)
  const [chosen, setChosen] = useState<number | null>(null)
  const round = rounds.find((r) => r.n === chosen) ?? best ?? rounds[rounds.length - 1] ?? null

  // Follow the newest round while the run is producing them, until one is picked.
  useEffect(() => {
    if (chosen !== null && !rounds.some((r) => r.n === chosen)) setChosen(null)
  }, [rounds, chosen])

  const decision = run.state.decision
  if (!rounds.length) {
    return (
      <p className="text-sm text-zinc-500">
        {run.state.improve_done
          ? 'No rewrite was produced.'
          : working && run.phase === 'improve'
            ? 'Writing the first rewrite of your prompts…'
            : 'The rewrite comes once the session’s answers are graded.'}
      </p>
    )
  }

  return (
    <div className="space-y-3">
      {decision === 'applied' ? (
        <Banner kind="info">
          Round {run.state.applied_round} was applied to “{run.prompt_set_tag}”. The previous version is kept: restore it from
          the prompt set’s history.
        </Banner>
      ) : decision === 'rejected' ? (
        <Banner kind="info">You rejected the rewrite. Your prompt set is unchanged.</Banner>
      ) : run.state.improve_done && !best?.gate?.passed ? (
        <Banner kind="warning">
          No rewrite beat your current prompts on the replays, so nothing will change. The failed rounds and why they failed
          are below.
        </Banner>
      ) : null}

      <div className="flex flex-wrap gap-1.5">
        {rounds.map((r) => (
          <button
            key={r.n}
            type="button"
            onClick={() => setChosen(r.n)}
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium ring-1 ring-inset transition-colors ${
              round?.n === r.n ? 'bg-white/[0.08] text-zinc-100 ring-white/[0.12]' : 'text-zinc-400 ring-white/[0.06] hover:text-zinc-200'
            }`}
          >
            Round {r.n}
            {r.source === 'user' ? ' (your edit)' : ''}
            <RoundMark round={r} />
          </button>
        ))}
      </div>

      {round ? (
        <RoundDetail
          key={round.n}
          run={run}
          round={round}
          canApply={waiting && !decision}
          conflict={conflict}
          send={send}
        />
      ) : null}
    </div>
  )
}

function RoundMark({ round }: { round: CoachRound }) {
  if (round.status === 'verified') return <span className="text-emerald-400">✓</span>
  if (round.status === 'failed' || round.status === 'lint_failed') return <span className="text-red-400">✗</span>
  return <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-accent-400" />
}

function RoundDetail({
  run,
  round,
  canApply,
  conflict,
  send,
}: {
  run: CoachRun
  round: CoachRound
  canApply: boolean
  conflict: string | null
  send: (command: CoachCommand) => Promise<string | null>
}) {
  const [editing, setEditing] = useState(false)
  const [answer, setAnswer] = useState(round.answer_contract)
  const [quick, setQuick] = useState(round.quick_contract)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const edited = answer.trim() !== round.answer_contract.trim() || quick.trim() !== round.quick_contract.trim()
  const passed = Boolean(round.gate?.passed)

  const approve = async (force = false) => {
    setBusy(true)
    setError(null)
    const problem = await send({
      type: 'approve',
      round: round.n,
      ...(edited ? { answer_contract: answer, quick_contract: quick } : {}),
      ...(force ? { force: true } : {}),
    })
    setBusy(false)
    if (problem) setError(problem)
    else if (edited) setEditing(false)
  }

  const reject = async () => {
    setBusy(true)
    setError(null)
    const problem = await send({ type: 'reject' })
    setBusy(false)
    if (problem) setError(problem)
  }

  return (
    <div className="space-y-3">
      <Verification round={round} />

      {round.changelog.length ? (
        <Card className="px-4 py-3">
          <Label>What changed</Label>
          <ul className="space-y-1.5 text-[12.5px] leading-relaxed text-zinc-300">
            {round.changelog.map((c, i) => (
              <li key={i}>
                <span className="text-zinc-100">{c.change}</span>
                <span className="text-zinc-400"> — {c.why}</span>
                {c.addresses.length ? (
                  <span className="ml-1 font-mono text-[11px] text-zinc-500">({c.addresses.map((n) => `Q${n}`).join(', ')})</span>
                ) : null}
              </li>
            ))}
          </ul>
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

      <Card className="px-4 py-3">
        <div className="mb-2 flex items-center justify-between gap-2">
          <Label>The prompts, against what you have now</Label>
          {canApply ? (
            <Button size="sm" variant="subtle" onClick={() => setEditing((on) => !on)}>
              {editing ? 'Show the changes' : 'Edit before applying'}
            </Button>
          ) : null}
        </div>
        {editing ? (
          <div className="space-y-3">
            <ContractEditor label="Answer prompt" value={answer} onChange={setAnswer} />
            <ContractEditor label="Quick answer prompt" value={quick} onChange={setQuick} />
            {edited ? (
              <p className="text-xs text-amber-300">Your edit will be replayed and judged again before it can be applied.</p>
            ) : null}
          </div>
        ) : (
          <div className="space-y-3">
            <Diff label="Answer prompt" before={run.baseline.answer_contract} after={answer} />
            <Diff label="Quick answer prompt" before={run.baseline.quick_contract} after={quick} />
          </div>
        )}
      </Card>

      {round.lint?.length && round.status === 'lint_failed' ? (
        <Banner kind="warning">Refused before testing: {round.lint.join('; ')}.</Banner>
      ) : null}
      {conflict && canApply ? (
        <Banner kind="warning">
          Your prompt set was edited after this run started; applying replaces those edits.
          <Button size="sm" className="ml-2" disabled={busy} onClick={() => void approve(true)}>
            Apply anyway
          </Button>
        </Banner>
      ) : null}
      {error ? <Banner kind="error">{error}</Banner> : null}

      {canApply ? (
        <div className="flex items-center justify-end gap-2">
          <Button variant="subtle" disabled={busy} onClick={() => void reject()}>
            Reject
          </Button>
          <Button variant="primary" disabled={busy || (!passed && !edited)} onClick={() => void approve()}>
            {busy ? 'Working…' : edited ? 'Verify and apply' : `Apply round ${round.n}`}
          </Button>
        </div>
      ) : null}
    </div>
  )
}

function Verification({ round }: { round: CoachRound }) {
  const gate = round.gate
  const perQuestion = useMemo(() => {
    return Object.entries(round.judgments ?? {}).map(([key, pairs]) => {
      const valid = pairs.filter((p) => p && !p.error)
      const wins = valid.filter((p) => p.winner === 'candidate').length
      const losses = valid.filter((p) => p.winner === 'baseline').length
      const mean = (values: number[]) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : null)
      return {
        key,
        wins,
        losses,
        candidate: mean(valid.map((p) => p.candidate_score)),
        baseline: mean(valid.map((p) => p.baseline_score)),
        reason: valid[valid.length - 1]?.reason ?? '',
      }
    })
  }, [round.judgments])

  if (!gate) {
    return (
      <Card className="px-4 py-3 text-[12.5px] text-zinc-400">
        {round.status === 'lint_failed'
          ? 'This rewrite was refused before it was tested.'
          : `Verifying: replaying every question under the old and the new prompts and comparing the answers blind. ${
              perQuestion.length ? `${perQuestion.length} questions compared so far.` : ''
            }`}
      </Card>
    )
  }
  const m = gate.metrics
  return (
    <Card className="px-4 py-3">
      <div className="mb-2 flex items-center gap-2">
        <span
          className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
            gate.passed ? 'bg-emerald-500/15 text-emerald-300' : 'bg-red-500/15 text-red-300'
          }`}
        >
          {gate.passed ? 'Verified' : 'Did not pass'}
        </span>
        <span className="text-xs text-zinc-500">Against your current prompts, on fresh replays judged blind</span>
      </div>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Metric label="Comparisons won" value={m.decided ? `${m.wins}/${m.decided}` : '–'} hint={percent(m.win_rate)} />
        <Metric label="Mean score" value={signed(m.mean_gain)} />
        <Metric label="Held-out questions" value={signed(m.holdout_gain)} />
        <Metric label="Earlier runs" value={signed(m.regression_gain)} />
      </div>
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
                  <td className="py-1 pr-2 font-mono text-[11px]">{q.key.toUpperCase()}</td>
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
    </Card>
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

function Diff({ label, before, after }: { label: string; before: string; after: string }) {
  const items = useMemo(() => diffItems(before, after), [before, after])
  const changed = items.some((item) => item.kind === 'change')
  const [all, setAll] = useState(false)
  const shown = all ? items : fold(items)
  return (
    <div>
      <div className="mb-1 flex items-center justify-between">
        <span className="text-[12px] font-medium text-zinc-300">{label}</span>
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

function ContractEditor({ label, value, onChange }: { label: string; value: string; onChange: (value: string) => void }) {
  return (
    <label className="block">
      <span className="mb-1 flex justify-between text-[12px] font-medium text-zinc-300">
        {label}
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
