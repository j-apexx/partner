/**
 * The interview question by question: how your answer did (and how the interviewer took it),
 * what the session would have said instead, streaming as it is replayed, and how that did.
 *
 * At the first checkpoint the same list is where the questions the coach found are checked:
 * merge a follow-up into the question it follows, or drop small talk.
 */

import { useEffect, useRef, useState } from 'react'

import { exchangeKey, liveKey, mergeWithNext, signalText, type ExchangeEdit, type LiveReplay } from '@shared/coach'
import type { CoachCommand } from '@shared/protocol'
import type { CoachExchange, CoachReplay } from '@shared/types'

import { Banner, Button, Card, Spinner, inputStyles } from '../../ui'
import { HIGHLIGHT_LABELS, HIGHLIGHT_STYLES, Label, Score, type QuestionPick } from './parts'

export const KIND_TEXT: Record<string, string> = {
  technical: 'Technical',
  system_design: 'System design',
  behavioral: 'Behavioural',
  experience: 'Experience',
  logistics: 'Logistics',
  other: 'Other',
}

const TAG_TEXT: Record<string, string> = {
  missed_the_question: 'Missed the question',
  too_long: 'Too long',
  too_short: 'Too short',
  generic: 'Generic',
  invented_facts: 'Invented facts',
  not_speakable: 'Hard to say aloud',
  weak_structure: 'Weak structure',
  no_tradeoffs: 'No trade-offs',
  no_ownership: 'No ownership',
  wrong_verdict: 'Wrong verdict',
  too_hedged: 'Too hedged',
  technically_wrong: 'Technically wrong',
  over_precise: 'Too precise',
  sounds_scripted: 'Sounds scripted',
  name_dropping: 'Name-dropping',
  overconfident: 'Overconfident',
}

function questionText(transcript: string, e: CoachExchange): string {
  return transcript
    .slice(e.question_span[0], e.question_span[1])
    .split('\n')
    .map((line) => line.replace(/^(They|You):\s*/, ''))
    .join(' ')
}

// ---------------------------------------------------------------- the checkpoint

export function ConfirmQuestions({
  transcript,
  exchanges,
  send,
}: {
  transcript: string
  exchanges: CoachExchange[]
  send: (command: CoachCommand) => Promise<string | null>
}) {
  const [draft, setDraft] = useState<ExchangeEdit[]>(() => exchanges.map(toEdit))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const changed = JSON.stringify(draft) !== JSON.stringify(exchanges.map(toEdit))

  useEffect(() => setDraft(exchanges.map(toEdit)), [exchanges])

  const confirm = async () => {
    setBusy(true)
    setError(null)
    const problem = await send(changed ? { type: 'confirm_exchanges', exchanges: draft } : { type: 'confirm_exchanges' })
    if (problem) {
      setError(problem)
      setBusy(false)
    }
  }

  return (
    <div className="space-y-3">
      <Banner kind="warning">
        The coach found these questions. Merge a follow-up into the question before it, or remove small talk, then
        confirm. Only these are graded and replayed.
      </Banner>
      {draft.map((e, i) => (
        <Card key={`${e.question_turns.join(',')}`} className="px-3.5 py-3">
          <div className="flex items-start gap-3">
            <span className="mt-0.5 rounded bg-white/[0.06] px-1.5 font-mono text-[11px] text-zinc-400">Q{i + 1}</span>
            <div className="min-w-0 flex-1">
              <p className="text-[13px] text-zinc-100">
                {e.question_turns
                  .map((t) => transcript.split('\n')[t]?.replace(/^They:\s*/, '') ?? '')
                  .join(' … ')}
              </p>
              <p className="mt-1 text-xs text-zinc-500">
                {KIND_TEXT[e.kind] ?? e.kind}
                {e.topic ? ` · ${e.topic}` : ''} · {e.answer_turns.length} answer turn{e.answer_turns.length === 1 ? '' : 's'}
              </p>
            </div>
            <div className="flex shrink-0 gap-1">
              <Button
                size="sm"
                variant="subtle"
                disabled={i === draft.length - 1}
                title="This and the next question are one: the next is a follow-up"
                onClick={() => setDraft(mergeWithNext(draft, i))}
              >
                Merge with next
              </Button>
              <Button
                size="sm"
                variant="danger"
                disabled={draft.length === 1}
                onClick={() => setDraft(draft.filter((_, j) => j !== i))}
              >
                Remove
              </Button>
            </div>
          </div>
        </Card>
      ))}
      {error ? <Banner kind="error">{error}</Banner> : null}
      <div className="flex justify-end gap-2">
        {changed ? (
          <Button variant="subtle" onClick={() => setDraft(exchanges.map(toEdit))}>
            Undo changes
          </Button>
        ) : null}
        <Button variant="primary" disabled={busy || !draft.length} onClick={() => void confirm()}>
          {busy ? 'Confirming…' : `Confirm ${draft.length} question${draft.length === 1 ? '' : 's'}`}
        </Button>
      </div>
    </div>
  )
}

function toEdit(e: CoachExchange): ExchangeEdit {
  return {
    question_turns: e.question_turns,
    answer_turns: e.answer_turns,
    reaction_turn: e.reaction_turn,
    kind: e.kind,
    topic: e.topic,
    question: e.question,
  }
}

// ---------------------------------------------------------------- the questions

export function QuestionsTab({
  transcript,
  exchanges,
  live,
  selected,
  onSelect,
  canEdit,
  grading,
  running,
  send,
  pick,
}: {
  transcript: string
  exchanges: CoachExchange[]
  live: Record<string, LiveReplay>
  selected: number | null
  onSelect: (idx: number) => void
  /** A task is working on the run, so a grade can be overridden. */
  canEdit: boolean
  /** Still grading or replaying, so a missing grade is coming rather than missing. */
  grading: boolean
  /** The coach is working now (not paused, not waiting for you), so "coming" can spin. */
  running: boolean
  send: (command: CoachCommand) => Promise<string | null>
  /** Set while the questions for a round are being picked: each card gets a checkbox. The
   *  count and the button that starts the round are in the run's banner above the tabs. */
  pick?: QuestionPick
}) {
  const refs = useRef(new Map<number, HTMLDivElement>())
  useEffect(() => {
    // To the top of the question, so its analysis reads from its start: it may have been
    // opened from the Prompt changes tab, with this tab freshly opened at its top.
    if (selected !== null) refs.current.get(selected)?.scrollIntoView({ block: 'start', behavior: 'smooth' })
  }, [selected])

  if (!exchanges.length) {
    return running ? (
      <Spinner label="The coach is reading the transcript for the questions…" />
    ) : (
      <p className="text-sm text-zinc-500">The coach is reading the transcript for the questions.</p>
    )
  }
  return (
    <div className="space-y-3">
      {exchanges.map((e) => (
        <div
          key={e.idx}
          className="scroll-mt-4"
          ref={(node) => {
            if (node) refs.current.set(e.idx, node)
            else refs.current.delete(e.idx)
          }}
        >
          <ExchangeCard
            exchange={e}
            question={questionText(transcript, e)}
            live={live[liveKey(exchangeKey(e.idx), 'baseline', 0)]}
            selected={selected === e.idx}
            onSelect={() => onSelect(e.idx)}
            canEdit={canEdit}
            grading={grading}
            running={running}
            send={send}
            pick={pick ? { checked: pick.picked.has(e.idx), onToggle: () => pick.toggle(e.idx) } : undefined}
          />
        </div>
      ))}
    </div>
  )
}

/** A grade that has not come yet: spinning while the coach works on it, said plainly otherwise. */
function Pending({ grading, running }: { grading: boolean; running: boolean }) {
  if (grading && running) return <Spinner size="sm" label="Grading…" />
  return <p className="text-xs text-zinc-500">{grading ? 'Not graded yet.' : 'Not graded.'}</p>
}

function ExchangeCard({
  exchange: e,
  question,
  live,
  selected,
  onSelect,
  canEdit,
  grading,
  running,
  send,
  pick,
}: {
  exchange: CoachExchange
  question: string
  live: LiveReplay | undefined
  selected: boolean
  onSelect: () => void
  canEdit: boolean
  grading: boolean
  running: boolean
  send: (command: CoachCommand) => Promise<string | null>
  /** Whether the round being picked learns from this question, while one is. */
  pick?: { checked: boolean; onToggle: () => void }
}) {
  const human = e.human
  const session = e.session
  const stored: CoachReplay | undefined = e.replays?.baseline?.[0]
  const replay = stored ?? (live ? { quick: live.quick, primary: live.primary, error: live.error, quick_only: false } : undefined)
  const streaming = Boolean(live && !live.done && !stored)
  const yourScore = e.override?.overall ?? human?.overall

  return (
    <Card className={`overflow-hidden ${selected ? 'ring-1 ring-accent-500/40' : ''}`}>
      <div className="flex items-start gap-3 px-4 pt-3.5">
        {pick ? (
          <input
            type="checkbox"
            aria-label={`Learn from Q${e.idx + 1}`}
            title={pick.checked ? 'The round learns from this question' : 'Held out: the round is checked on it'}
            className="mt-0.5 h-4 w-4 shrink-0 cursor-pointer accent-accent-500"
            checked={pick.checked}
            onChange={pick.onToggle}
          />
        ) : null}
        <button type="button" onClick={onSelect} className="flex min-w-0 flex-1 items-start gap-3 text-left">
          <span className="mt-0.5 rounded bg-white/[0.06] px-1.5 font-mono text-[11px] text-zinc-400">Q{e.idx + 1}</span>
          <div className="min-w-0 flex-1">
            <p className="text-[13px] font-medium leading-snug text-zinc-100">{question}</p>
            <p className="mt-1 flex flex-wrap items-center gap-x-2 text-[11px] text-zinc-500">
              <span>{KIND_TEXT[e.kind] ?? e.kind}</span>
              {e.topic ? <span>· {e.topic}</span> : null}
              {(pick ? !pick.checked : e.split === 'holdout') ? (
                <span
                  title={
                    pick
                      ? 'Left out of this round: it checks the rewrite on a question it was not written from'
                      : 'Never shown to the rewriter: it checks a rewrite works on questions it was not written from'
                  }
                  className="rounded bg-sky-500/10 px-1 text-sky-300"
                >
                  held out
                </span>
              ) : null}
            </p>
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            <Score value={yourScore} label="you" title={e.override?.overall !== undefined ? 'Your answer (your override)' : 'Your answer'} />
            <Score value={session?.overall} label="session" title="The session’s answer" />
          </div>
        </button>
      </div>

      <div className="grid gap-4 px-4 pb-4 pt-3 md:grid-cols-2">
        <section className="min-w-0">
          <Label>Your answer</Label>
          {human ? (
            <div className="space-y-2.5 text-[12.5px] leading-relaxed text-zinc-300">
              <p>{human.summary}</p>
              <p className="rounded-md bg-sky-500/[0.06] px-2.5 py-1.5 text-sky-100/90">
                <span className="font-medium text-sky-300">{capitalise(signalText(human.reaction.signal))}.</span>{' '}
                {human.reaction.reading}
                {human.reaction.evidence ? <span className="block text-xs italic text-sky-200/60">“{human.reaction.evidence}”</span> : null}
              </p>
              {human.highlights.length ? (
                <ul className="space-y-1.5">
                  {human.highlights.map((h, i) => (
                    <li key={i} className="flex gap-2">
                      <span className={`mt-0.5 h-fit shrink-0 rounded px-1 text-[10px] font-semibold uppercase ${HIGHLIGHT_STYLES[h.kind]}`}>
                        {HIGHLIGHT_LABELS[h.kind]}
                      </span>
                      <span>
                        <span className="italic text-zinc-400">“{h.quote}”</span> {h.comment}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : null}
              {human.better ? (
                <p>
                  <span className="font-medium text-zinc-200">Stronger: </span>
                  {human.better}
                </p>
              ) : null}
              <ScoreBars scores={human.scores} />
              {canEdit ? <Override exchange={e} send={send} /> : e.override?.note ? <p className="text-xs text-zinc-500">Your note: {e.override.note}</p> : null}
            </div>
          ) : (
            <Pending grading={grading} running={running} />
          )}
        </section>

        <section className="min-w-0">
          <Label>What the session would have said</Label>
          {replay ? (
            <div className="space-y-2.5 text-[12.5px] leading-relaxed">
              {replay.error && !replay.primary && !replay.quick ? (
                <p className="text-xs text-red-300">The replay failed: {replay.error}</p>
              ) : (
                <div className="rounded-md bg-white/[0.03] px-2.5 py-2 text-zinc-200">
                  {replay.quick ? <p className="text-zinc-400">{stripVerdict(replay.quick)}</p> : null}
                  {replay.primary ? <p className="mt-1.5 whitespace-pre-wrap">{replay.primary}</p> : null}
                  {replay.quick_only ? (
                    <p className="mt-1.5 text-[11px] text-zinc-500">
                      The pre-answer said this was the whole answer, so no full answer was written: this is all you would have
                      had to say.
                    </p>
                  ) : null}
                  {streaming ? <span className="ml-0.5 inline-block h-3 w-1.5 animate-pulse bg-accent-400 align-middle" /> : null}
                </div>
              )}
              {session ? (
                <div className="space-y-2 text-zinc-300">
                  <p>
                    <span className="font-medium text-zinc-200">
                      {session.versus_candidate === 'session'
                        ? 'Better than yours. '
                        : session.versus_candidate === 'candidate'
                          ? 'Yours was better. '
                          : 'About as good as yours. '}
                    </span>
                    {session.versus_reason}
                  </p>
                  {session.failure_tags.length ? (
                    <div className="flex flex-wrap gap-1">
                      {session.failure_tags.map((tag) => (
                        <span key={tag} className="rounded bg-amber-500/10 px-1.5 py-0.5 text-[10.5px] text-amber-200">
                          {TAG_TEXT[tag] ?? tag}
                        </span>
                      ))}
                    </div>
                  ) : null}
                  {session.invented_facts.length ? (
                    <p className="text-xs text-red-300">
                      Not in your profile: {session.invented_facts.join('; ')}
                    </p>
                  ) : null}
                  {session.notes ? <p className="text-xs text-zinc-400">{session.notes}</p> : null}
                  {session.senior_answer ? (
                    <details className="group rounded-md bg-emerald-500/[0.05] px-2.5 py-1.5">
                      <summary className="cursor-pointer text-xs font-medium text-emerald-300">
                        What a strong senior answer sounds like
                      </summary>
                      <p className="mt-1.5 whitespace-pre-wrap text-zinc-200">{session.senior_answer}</p>
                    </details>
                  ) : null}
                </div>
              ) : stored ? (
                <Pending grading={grading} running={running} />
              ) : null}
            </div>
          ) : (
            <p className="text-xs text-zinc-500">{grading ? 'Not replayed yet.' : 'Not replayed.'}</p>
          )}
        </section>
      </div>
    </Card>
  )
}

/** Correct a grade, or tell the coach something it could not know. Both reach the rewriter. */
function Override({
  exchange: e,
  send,
}: {
  exchange: CoachExchange
  send: (command: CoachCommand) => Promise<string | null>
}) {
  const [open, setOpen] = useState(false)
  const [score, setScore] = useState(String(e.override?.overall ?? e.human?.overall ?? ''))
  const [note, setNote] = useState(e.override?.note ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  if (!open) {
    return (
      <div className="flex items-center gap-2">
        <Button size="sm" variant="subtle" onClick={() => setOpen(true)}>
          {e.override ? 'Change your correction' : 'Correct this grade'}
        </Button>
        {e.override?.note ? <span className="truncate text-xs text-zinc-500">Your note: {e.override.note}</span> : null}
      </div>
    )
  }

  const save = async () => {
    setBusy(true)
    setError(null)
    const value = Number(score)
    const problem = await send({
      type: 'override',
      idx: e.idx,
      ...(score.trim() && Number.isFinite(value) ? { overall: value } : {}),
      note: note.trim(),
    })
    setBusy(false)
    if (problem) setError(problem)
    else setOpen(false)
  }

  return (
    <div className="space-y-2 rounded-md bg-white/[0.03] p-2.5">
      <div className="flex items-center gap-2">
        <span className="text-xs text-zinc-400">Score</span>
        <input
          type="number"
          min={1}
          max={10}
          step={0.5}
          className={`${inputStyles} w-20 py-1`}
          value={score}
          onChange={(event) => setScore(event.target.value)}
        />
      </div>
      <textarea
        className={`${inputStyles} min-h-[56px] resize-y py-1.5 text-[12.5px]`}
        placeholder="What the coach could not know, e.g. “they told me afterwards this answer landed well”."
        value={note}
        maxLength={2000}
        onChange={(event) => setNote(event.target.value)}
      />
      {error ? <p className="text-xs text-red-300">{error}</p> : null}
      <div className="flex justify-end gap-1.5">
        <Button size="sm" variant="subtle" onClick={() => setOpen(false)}>
          Cancel
        </Button>
        <Button size="sm" variant="primary" disabled={busy} onClick={() => void save()}>
          Save
        </Button>
      </div>
    </div>
  )
}

const DIMENSIONS: { key: keyof NonNullable<CoachExchange['human']>['scores']; label: string }[] = [
  { key: 'directness', label: 'Direct' },
  { key: 'depth', label: 'Depth' },
  { key: 'specificity', label: 'Specific' },
  { key: 'structure', label: 'Structure' },
  { key: 'seniority', label: 'Senior' },
  { key: 'credibility', label: 'Credible' },
]

function ScoreBars({ scores }: { scores: NonNullable<CoachExchange['human']>['scores'] }) {
  // A run graded before the rubric had a dimension has no bar for it.
  const dimensions = DIMENSIONS.filter(({ key }) => typeof scores[key] === 'number')
  return (
    <div className={`grid gap-1.5 pt-0.5 ${dimensions.length > 5 ? 'grid-cols-6' : 'grid-cols-5'}`}>
      {dimensions.map(({ key, label }) => (
        <div key={key} title={`${label}: ${scores[key]}/10`}>
          <div className="h-1 overflow-hidden rounded-full bg-white/[0.06]">
            <div
              className={`h-full rounded-full ${scores[key] >= 8 ? 'bg-emerald-400/70' : scores[key] >= 6 ? 'bg-zinc-400/70' : 'bg-amber-400/70'}`}
              style={{ width: `${scores[key] * 10}%` }}
            />
          </div>
          <p className="mt-0.5 text-[10px] text-zinc-500">{label}</p>
        </div>
      ))}
    </div>
  )
}

/** The pre-answer's first line is its verdict, for the session, not for the reader. */
function stripVerdict(quick: string): string {
  return quick.replace(/^\s*(COMPLETE|MORE)\s*\n/i, '')
}

function capitalise(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1)
}
