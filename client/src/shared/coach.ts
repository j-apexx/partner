/**
 * The Interview Coach, as the client sees it: getting a transcript into the They/You shape the
 * server takes, and folding a run's event stream into something to draw.
 *
 * Pure functions only, so all of it is tested without a window or a socket.
 */

import type { CoachEventFrame } from './protocol'
import type {
  CoachExchange,
  CoachGate,
  CoachHumanGrade,
  CoachJudgment,
  CoachOverview,
  CoachPart,
  CoachPartJudgment,
  CoachReplay,
  CoachRound,
  CoachRun,
  CoachSessionGrade,
  CoachStatus,
  CoachSummary,
} from './types'

// ---------------------------------------------------------------- speakers

/** What a speaker in an imported transcript is: the interviewer, you, or not a speaker at all. */
export type SpeakerRole = 'They' | 'You' | 'text'

export interface DetectedSpeaker {
  /** As first written. */
  name: string
  /** Lower-cased: "Sarah" and "sarah" are one speaker. */
  key: string
  lines: number
  /** A first guess at the role, for the mapping to start from. */
  guess: SpeakerRole
}

type Line =
  | { kind: 'turn'; key: string; name: string; text: string }
  | { kind: 'header'; key: string; name: string }
  | { kind: 'text'; text: string }
  | { kind: 'skip' }

const TIMESTAMP = String.raw`[\[(]?\d{1,2}(?::\d{2}){1,2}(?:[.,]\d+)?[\])]?`
const NAME = String.raw`[\p{L}][\p{L}\p{M}0-9 .'’\-]{0,38}?`
/** "Sarah: ...", "[00:12] Sarah: ...", "Sarah (Acme) [00:12]: ...". */
const LABELLED = new RegExp(
  String.raw`^\s*(?:${TIMESTAMP}\s*[-–]?\s*)?(?<name>${NAME})\s*(?:[(\[][^)\]]*[)\]]\s*)*:\s?(?<text>.*)$`,
  'u',
)
/** WebVTT voice spans: `<v Sarah>...</v>`. */
const VOICE = /^\s*<v(?:\.[^ >]*)?\s+(?<name>[^>]{1,40})>(?<text>.*?)(?:<\/v>)?\s*$/u
/** A speaker line with the words below it, as Otter and Teams export: "Sarah  0:03". */
const HEADER = new RegExp(String.raw`^\s*(?<name>${NAME})\s+${TIMESTAMP}\s*$`, 'u')
/** Subtitle scaffolding with no words in it. */
const SCAFFOLD = /^\s*(?:WEBVTT.*|\d+|\d{1,2}(?::\d{2}){1,2}[.,]\d+\s*-->.*|NOTE(?:\s.*)?)\s*$/

/** Words before a colon that are almost never a speaker: "Note: ...", "e.g.: ...". */
const NOT_NAMES = new Set(['note', 'notes', 'eg', 'e.g.', 'ie', 'i.e.', 'http', 'https', 'answer', 'question', 'q', 'a'])

function classify(line: string): Line {
  if (!line.trim() || SCAFFOLD.test(line)) return { kind: 'skip' }
  const voice = VOICE.exec(line)
  if (voice?.groups) {
    const name = (voice.groups.name ?? '').trim()
    return { kind: 'turn', key: name.toLowerCase(), name, text: stripTags(voice.groups.text ?? '') }
  }
  // Before the labelled form: "Sarah  0:03" would otherwise read as a speaker "Sarah 0".
  const header = HEADER.exec(line)
  if (header?.groups) {
    const name = (header.groups.name ?? '').trim()
    if (name.split(/\s+/).length <= 4) return { kind: 'header', key: name.toLowerCase(), name }
  }
  const labelled = LABELLED.exec(line)
  if (labelled?.groups) {
    const name = (labelled.groups.name ?? '').trim()
    const words = name.split(/\s+/).length
    if (words <= 4 && !NOT_NAMES.has(name.toLowerCase())) {
      return { kind: 'turn', key: name.toLowerCase(), name, text: stripTags(labelled.groups.text ?? '').trim() }
    }
  }
  return { kind: 'text', text: stripTags(line).trim() }
}

function stripTags(text: string): string {
  return text.replace(/<\/?[a-z][^>]*>/gi, '')
}

const INTERVIEWER = /^(they|interviewer|recruiter|hiring manager|panel|panelist|host)\b/
const CANDIDATE = /^(you|me|i|candidate|myself)$/

/** The speakers named in a transcript, in order of first appearance. */
export function detectSpeakers(raw: string): DetectedSpeaker[] {
  const found = new Map<string, DetectedSpeaker>()
  for (const line of raw.split(/\r?\n/)) {
    const parsed = classify(line)
    if (parsed.kind !== 'turn' && parsed.kind !== 'header') continue
    const existing = found.get(parsed.key)
    if (existing) existing.lines += 1
    else found.set(parsed.key, { name: parsed.name, key: parsed.key, lines: 1, guess: 'They' })
  }
  const speakers = [...found.values()]
  // A name used once is more likely "Note:" in the middle of an answer than a person, when the
  // others speak many times.
  const busiest = Math.max(0, ...speakers.map((s) => s.lines))
  let unnamed = 0
  for (const speaker of speakers) {
    if (INTERVIEWER.test(speaker.key)) speaker.guess = 'They'
    else if (CANDIDATE.test(speaker.key)) speaker.guess = 'You'
    else if (speaker.lines === 1 && busiest >= 4) speaker.guess = 'text'
    else {
      // The interviewer usually speaks first; the candidate is whoever speaks next.
      speaker.guess = unnamed === 1 ? 'You' : 'They'
      unnamed += 1
    }
  }
  // Two speakers called "They" and "You" already, or nothing that needs a guess.
  const you = speakers.find((s) => s.guess === 'You')
  if (!you) {
    const second = speakers.filter((s) => s.guess === 'They' && !INTERVIEWER.test(s.key))[1]
    if (second) second.guess = 'You'
  }
  return speakers
}

/** Whether a transcript is already in the They/You shape, so there is nothing to map. */
export function isLabelled(speakers: DetectedSpeaker[]): boolean {
  return speakers.length > 0 && speakers.every((s) => s.key === 'they' || s.key === 'you')
}

/**
 * The transcript with every speaker relabelled "They:" or "You:" as `roles` says. Lines before the
 * first speaker (a title, a date) are dropped; a speaker mapped to `text` keeps its whole line as
 * part of the turn before it.
 */
export function applySpeakers(raw: string, roles: Record<string, SpeakerRole>): string {
  const out: string[] = []
  let started = false
  for (const line of raw.split(/\r?\n/)) {
    const parsed = classify(line)
    if (parsed.kind === 'skip') continue
    if (parsed.kind === 'turn' || parsed.kind === 'header') {
      const role = roles[parsed.key] ?? 'text'
      if (role !== 'text') {
        started = true
        out.push(parsed.kind === 'turn' ? `${role}: ${parsed.text}` : `${role}:`)
        continue
      }
      if (started) out.push(line.trim())
      continue
    }
    if (started && parsed.text) out.push(parsed.text)
  }
  return out.join('\n')
}

/** A recorded session's transcript, in the coach's shape. Consecutive lines by one speaker join. */
export function transcriptFromTurns(turns: { speaker: string; text: string }[]): string {
  const out: { speaker: string; text: string }[] = []
  for (const turn of turns) {
    const speaker = turn.speaker.toLowerCase() === 'you' ? 'You' : 'They'
    const text = turn.text.trim()
    if (!text) continue
    const last = out[out.length - 1]
    if (last && last.speaker === speaker) last.text = `${last.text} ${text}`
    else out.push({ speaker, text })
  }
  return out.map((t) => `${t.speaker}: ${t.text}`).join('\n')
}

// ---------------------------------------------------------------- the canonical transcript

export interface TurnLine {
  idx: number
  speaker: 'They' | 'You'
  /** Offset of the line's first character ("T" of "They:"). */
  start: number
  /** Offset just past the line's last character. */
  end: number
}

/** The run's canonical transcript, one turn per line, with each line's offsets. */
export function turnLines(transcript: string): TurnLine[] {
  const lines: TurnLine[] = []
  let offset = 0
  transcript.split('\n').forEach((line, idx) => {
    lines.push({
      idx,
      speaker: line.startsWith('You:') ? 'You' : 'They',
      start: offset,
      end: offset + line.length,
    })
    offset += line.length + 1
  })
  return lines
}

export interface Mark {
  start: number
  end: number
  kind: string
  /** Whose mark it is, for a click to find: an exchange index, a highlight number. */
  ref: string
}

export interface Segment {
  text: string
  mark: Mark | null
}

/**
 * `text[start:end]` cut at the marks inside it. Overlapping marks: the one that starts first
 * wins the overlap, which is what a reader expects of two highlights on one sentence.
 */
export function segments(text: string, start: number, end: number, marks: Mark[]): Segment[] {
  const inside = marks
    .filter((m) => m.end > start && m.start < end && m.end > m.start)
    .sort((a, b) => a.start - b.start || b.end - a.end)
  const out: Segment[] = []
  let at = start
  for (const mark of inside) {
    const from = Math.max(mark.start, at)
    const to = Math.min(mark.end, end)
    if (to <= from) continue
    if (from > at) out.push({ text: text.slice(at, from), mark: null })
    out.push({ text: text.slice(from, to), mark })
    at = to
  }
  if (at < end) out.push({ text: text.slice(at, end), mark: null })
  return out
}

// ---------------------------------------------------------------- editing the questions

export type ExchangeEdit = Pick<
  CoachExchange,
  'question_turns' | 'answer_turns' | 'reaction_turn' | 'kind' | 'topic' | 'question'
>

/**
 * Exchange `i` and the one after it as one: a follow-up that belongs to the same question. Both
 * answers become the answer; the follow-up question stays in the transcript between them, as
 * context. (It cannot join the question: the server wants every answer turn after every
 * question turn, and drops an exchange that is not.)
 */
export function mergeWithNext(exchanges: ExchangeEdit[], i: number): ExchangeEdit[] {
  const a = exchanges[i]
  const b = exchanges[i + 1]
  if (!a || !b) return exchanges
  const merged: ExchangeEdit = {
    ...a,
    answer_turns: [...a.answer_turns, ...b.answer_turns],
    reaction_turn: b.reaction_turn,
  }
  return [...exchanges.slice(0, i), merged, ...exchanges.slice(i + 2)]
}

// ---------------------------------------------------------------- the event stream

export interface LiveReplay {
  key: string
  variant: string
  sample: number
  quick: string
  primary: string
  done: boolean
  error: string | null
}

export interface ActivityItem {
  seq: number | null
  at: string
  kind: string
  text: string
  tone: 'info' | 'good' | 'bad' | 'warn' | 'you'
}

/** Everything the run view draws: the run, plus what only the stream carries. */
export interface CoachView {
  run: CoachRun
  /** The last stored event folded in; the socket resumes after it. */
  lastSeq: number
  /**
   * Whether a task is working on the run. Only the socket's `ready` (or the run as fetched) can
   * say so: a replayed "running" may be from a task that died since, so it never sets this.
   */
  active: boolean
  /** What the last `ready` said, for a status after a stop to fall back to. */
  readyActive: boolean
  activity: ActivityItem[]
  /** Replays as they stream, by `liveKey`. */
  live: Record<string, LiveReplay>
  /** What the coach's model is writing now, and how much of it. */
  progress: { label: string; chars: number } | null
  /** The set was edited since the run started: applying needs `force`. */
  conflict: string | null
  /** The last thing the run refused. */
  problem: string | null
}

const ACTIVITY_LIMIT = 500

export function initialView(run: CoachRun): CoachView {
  return {
    run,
    lastSeq: 0,
    active: run.active,
    readyActive: run.active,
    activity: [],
    live: {},
    progress: null,
    conflict: null,
    problem: null,
  }
}

export function liveKey(key: string, variant: string, sample: number): string {
  return `${key}/${variant}/${sample}`
}

/** The question key the server uses for exchange `idx`. */
export function exchangeKey(idx: number): string {
  return `q${idx + 1}`
}

const ACTIVE: ReadonlySet<CoachStatus> = new Set(['queued', 'running', 'waiting', 'paused'])
const TERMINAL: ReadonlySet<CoachStatus> = new Set(['completed', 'failed', 'cancelled', 'interrupted'])

/** The socket's `ready`: whether a task is working on the run now. */
export function ready(view: CoachView, active: boolean): CoachView {
  return { ...view, active, readyActive: active }
}

/** The status to show: a run the server says is going but no task is working on was cut off. */
export function shownStatus(view: CoachView): CoachStatus {
  const status = view.run.status
  return ACTIVE.has(status) && !view.active ? 'interrupted' : status
}

/** Fold one event into the view. Stored events already folded in (by `seq`) are ignored. */
export function reduce(view: CoachView, frame: CoachEventFrame): CoachView {
  if (frame.seq !== null && frame.seq <= view.lastSeq) return view
  const next: CoachView = { ...view, lastSeq: frame.seq ?? view.lastSeq }
  const p = frame.payload as Record<string, any> // eslint-disable-line @typescript-eslint/no-explicit-any
  const run = (patch: Partial<CoachRun>) => {
    next.run = { ...next.run, ...patch }
  }
  const state = (patch: Partial<CoachRun['state']>) => {
    next.run = { ...next.run, state: { ...next.run.state, ...patch } }
  }
  const exchange = (idx: number, patch: Partial<CoachExchange>) => {
    const list = next.run.state.exchanges ?? []
    if (!list[idx]) return
    state({ exchanges: list.map((e, i) => (i === idx ? { ...e, ...patch } : e)) })
  }
  const round = (n: number, update: (r: CoachRound) => CoachRound) => {
    const rounds = next.run.state.rounds ?? []
    state({ rounds: rounds.map((r) => (r.n === n ? update(r) : r)) })
  }
  const log = (text: string, tone: ActivityItem['tone'] = 'info') => {
    const item = { seq: frame.seq, at: frame.at, kind: frame.kind, text, tone }
    next.activity = [...next.activity, item].slice(-ACTIVITY_LIMIT)
  }

  // What the model was writing is done once anything it was writing for is stored.
  if (frame.seq !== null && frame.kind !== 'note' && frame.kind !== 'override') next.progress = null

  switch (frame.kind) {
    case 'status': {
      const status = p.status as CoachStatus
      run({ status, phase: p.phase ?? next.run.phase })
      if ('error' in p) run({ error: p.error ?? null })
      if (p.summary) state({ summary: p.summary as CoachSummary })
      if (status !== 'waiting') next.problem = null
      if (TERMINAL.has(status)) {
        next.progress = null
        next.active = false
      } else {
        // History replayed past an earlier stop: the task now is whatever `ready` said.
        next.active = view.readyActive
      }
      if (status === 'failed') log(`The run failed: ${p.error ?? 'unknown error'}`, 'bad')
      else if (status === 'completed') log('The run finished.', 'good')
      else if (status === 'cancelled') log('The run was cancelled.', 'warn')
      else if (status === 'paused') log('Paused.', 'warn')
      else if (status === 'interrupted') log('The run was interrupted. Resume it to carry on.', 'warn')
      break
    }
    case 'log':
      log(String(p.text ?? ''))
      break
    case 'exchanges': {
      const old = next.run.state.exchanges ?? []
      const shapes = (p.exchanges ?? []) as CoachExchange[]
      state({
        exchanges: shapes.map((shape) => {
          const same = old.find(
            (e) => e.idx === shape.idx && sameTurns(e.question_turns, shape.question_turns),
          )
          return same ? { ...same, ...shape } : shape
        }),
      })
      log(`Found ${shapes.length} question${shapes.length === 1 ? '' : 's'}.`)
      break
    }
    case 'overview':
      state({ overview: p.overview as CoachOverview })
      break
    case 'human_grade': {
      const grade = p.grade as CoachHumanGrade
      exchange(p.idx, { human: grade })
      log(`Your answer to Q${p.idx + 1}: ${grade.overall}/10 (${signalText(grade.reaction.signal)}).`)
      break
    }
    case 'session_grade': {
      const grade = p.grade as CoachSessionGrade
      exchange(p.idx, { session: grade })
      log(`The session's answer to Q${p.idx + 1}: ${grade.overall}/10.`)
      break
    }
    case 'override':
      exchange(p.idx, { override: p.override })
      log(`You changed Q${p.idx + 1}.`, 'you')
      break
    case 'note': {
      const notes = next.run.state.notes ?? []
      if (!notes.some((n) => n.at === p.at && n.text === p.text)) {
        state({ notes: [...notes, { text: p.text, at: p.at }] })
      }
      log(`Your note: ${p.text}`, 'you')
      break
    }
    case 'replay_start': {
      const id = liveKey(p.key, p.variant, p.sample)
      next.live = {
        ...next.live,
        [id]: { key: p.key, variant: p.variant, sample: p.sample, quick: '', primary: '', done: false, error: null },
      }
      break
    }
    case 'replay_delta': {
      const id = liveKey(p.key, p.variant, p.sample)
      const current =
        next.live[id] ??
        ({ key: p.key, variant: p.variant, sample: p.sample, quick: '', primary: '', done: false, error: null } as LiveReplay)
      const stage = p.stage === 'quick' ? 'quick' : 'primary'
      next.live = { ...next.live, [id]: { ...current, [stage]: current[stage] + String(p.text ?? '') } }
      break
    }
    case 'replay_done': {
      const replay = p.replay as CoachReplay
      const id = liveKey(p.key, p.variant, p.sample)
      next.live = {
        ...next.live,
        [id]: {
          key: p.key,
          variant: p.variant,
          sample: p.sample,
          quick: replay.quick,
          primary: replay.primary,
          done: true,
          error: replay.error,
        },
      }
      if (p.variant === 'baseline' && p.sample === 0) {
        const idx = (next.run.state.exchanges ?? []).findIndex((e) => exchangeKey(e.idx) === p.key)
        if (idx >= 0) exchange(idx, { replays: { baseline: [replay] } })
      }
      break
    }
    case 'round': {
      const incoming = p.round as CoachRound
      const rounds = next.run.state.rounds ?? []
      const existing = rounds.find((r) => r.n === incoming.n)
      state({
        rounds: existing
          ? rounds.map((r) => (r.n === incoming.n ? { ...r, ...incoming, judgments: r.judgments } : r))
          : [...rounds, incoming],
      })
      if (!existing) {
        log(
          incoming.source === 'user'
            ? `Verifying your edit (round ${incoming.n}).`
            : `Round ${incoming.n}: ${incoming.changelog.length} change${incoming.changelog.length === 1 ? '' : 's'} proposed.`,
        )
      }
      break
    }
    case 'judgment': {
      const judgment = p.judgment as CoachJudgment
      round(p.round, (r) => {
        const judgments = { ...(r.judgments ?? {}) }
        const pairs = [...(judgments[p.key] ?? [])]
        pairs[p.pair] = judgment
        judgments[p.key] = pairs
        return { ...r, judgments }
      })
      break
    }
    case 'gate': {
      const gate = p.gate as CoachGate
      const gates = p.gates as CoachRound['gates'] | undefined
      round(p.round, (r) => ({ ...r, gate, ...(gates ? { gates } : {}), status: gate.passed ? 'verified' : 'failed' }))
      log(
        gate.passed ? `Round ${p.round} passed verification.` : `Round ${p.round} did not pass verification.`,
        gate.passed ? 'good' : 'bad',
      )
      break
    }
    case 'applied': {
      const parts = (p.parts as CoachPart[] | undefined) ?? PARTS
      const applied = { ...(next.run.state.applied_parts ?? {}) }
      for (const part of parts) applied[part] = p.round
      // Runs from before the prompts were approved separately applied both, and were done.
      state({ applied_parts: applied, applied_round: p.round, ...(p.parts ? {} : { decision: 'applied' as const }) })
      run({ applied_version_id: p.version_id ?? null })
      next.conflict = null
      log(`Round ${p.round}'s ${parts.map((part) => PART_LABEL[part].toLowerCase()).join(' and ')} was applied to your prompt set.`, 'good')
      break
    }
    case 'declined': {
      const parts = (p.parts as CoachPart[] | undefined) ?? []
      state({ declined_parts: [...(next.run.state.declined_parts ?? []), ...parts] })
      break
    }
    case 'decided':
      state({ decision: p.decision as 'applied' | 'rejected' })
      break
    case 'checkpoint':
      log(CHECKPOINT_TEXT[p.name as string] ?? 'Waiting for you.', 'warn')
      break
    case 'conflict':
      next.conflict = String(p.message ?? 'the prompt set was edited after this run started')
      log(`Not applied: ${next.conflict}.`, 'warn')
      break
    case 'problem':
      next.problem = String(p.message ?? '')
      log(next.problem, 'warn')
      break
    case 'progress':
      next.progress = { label: String(p.label ?? ''), chars: Number(p.chars ?? 0) }
      break
    case 'usage':
      run({ usage: p.usage ?? next.run.usage })
      break
    default:
      break
  }
  return next
}

function sameTurns(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((value, i) => value === b[i])
}

export const CHECKPOINT_TEXT: Record<string, string> = {
  exchanges: 'Waiting for you: check the questions the coach found.',
  review: 'Waiting for you: review the grades, then carry on.',
  replayed: 'Waiting for you: the replays are graded. Pick the questions the first rewrite learns from.',
  rounds: 'Waiting for you: the round is done. Approve a round, or start a new one.',
}

export function signalText(signal: string): string {
  return (
    {
      positive: 'the interviewer liked it',
      neutral: 'neutral reaction',
      probing: 'the interviewer probed further',
      sceptical: 'the interviewer was sceptical',
      moved_on: 'the interviewer moved on',
      none: 'no reaction',
    }[signal] ?? signal
  )
}

/** The phases, as the stepper shows them: each step covers one or two server phases. */
export const STEPS: readonly { title: string; phases: readonly string[] }[] = [
  { title: 'Questions', phases: ['intake', 'exchanges'] },
  { title: 'Overview', phases: ['overview'] },
  { title: 'Grading', phases: ['grading', 'review'] },
  { title: 'Replay', phases: ['replay', 'scoring', 'replayed'] },
  { title: 'Rewrite & verify', phases: ['improve', 'rounds'] },
  { title: 'Approve', phases: ['approve', 'done'] },
]

export function stepOf(phase: string): number {
  const i = STEPS.findIndex((step) => step.phases.includes(phase))
  return i < 0 ? 0 : i
}

/** The round the user is offered: the best one that passed, else the best one that ran. */
// ---------------------------------------------------------------- the two prompts

export const PARTS: CoachPart[] = ['quick', 'answer']
export const PART_LABEL: Record<CoachPart, string> = { quick: 'Pre-answer prompt', answer: 'Answer prompt' }
export const CONTRACT: Record<CoachPart, 'quick_contract' | 'answer_contract'> = {
  quick: 'quick_contract',
  answer: 'answer_contract',
}

type Baseline = { answer_contract: string; quick_contract: string }

export function changedPart(round: CoachRound, baseline: Baseline, part: CoachPart): boolean {
  return round[CONTRACT[part]].trim() !== baseline[CONTRACT[part]].trim()
}

/**
 * Each prompt's verification in a round: null for one the round left as it was, or not yet
 * verified. A round from before the split has one gate, which stands for each prompt it changed.
 */
export function roundGates(round: CoachRound, baseline: Baseline): Record<CoachPart, CoachGate | null> {
  if (round.gates) return { quick: round.gates.quick ?? null, answer: round.gates.answer ?? null }
  const legacy = (part: CoachPart) => (round.gate && changedPart(round, baseline, part) ? round.gate : null)
  return { quick: legacy('quick'), answer: legacy('answer') }
}

/** How one prompt's output did in one comparison, or null when it was not compared. */
export function partJudgment(pair: CoachJudgment | undefined, part: CoachPart): CoachPartJudgment | null {
  if (!pair || pair.error) return null
  if ('quick' in pair || 'answer' in pair) return pair[part] ?? null
  // From before the split: one judgment of the whole answer.
  if (part !== 'answer' || !pair.winner) return null
  return {
    winner: pair.winner,
    candidate_score: pair.candidate_score ?? 0,
    baseline_score: pair.baseline_score ?? 0,
    reason: pair.reason ?? '',
  }
}

/** The round whose rewrite of ``part`` did best, among those that passed. */
export function bestRoundFor(rounds: CoachRound[] | undefined, baseline: Baseline, part: CoachPart): CoachRound | null {
  const passed = (rounds ?? []).filter((r) => roundGates(r, baseline)[part]?.passed)
  if (!passed.length) return null
  const gain = (r: CoachRound) => roundGates(r, baseline)[part]?.metrics.mean_gain ?? -Infinity
  return passed.reduce((best, r) => (gain(r) > gain(best) ? r : best))
}

export function bestRound(rounds: CoachRound[] | undefined): CoachRound | null {
  const scored = (rounds ?? []).filter((r) => r.gate && r.gate.metrics && r.status !== 'lint_failed')
  if (!scored.length) return null
  const passed = scored.filter((r) => r.gate?.passed)
  const pool = passed.length ? passed : scored
  return pool.reduce((best, r) =>
    (r.gate?.metrics.mean_gain ?? -Infinity) > (best.gate?.metrics.mean_gain ?? -Infinity) ? r : best,
  )
}

// ---------------------------------------------------------------- diff

export interface DiffWord {
  op: 'same' | 'add' | 'del'
  text: string
}

/**
 * A word diff of `before` to `after`, whitespace kept: for a changed paragraph, where a line diff
 * can only say the whole thing went and came back.
 */
export function diffWords(before: string, after: string): DiffWord[] {
  const a = before.split(/(\s+)/).filter(Boolean)
  const b = after.split(/(\s+)/).filter(Boolean)
  const out: DiffWord[] = []
  for (const piece of lcsDiff(a, b)) {
    const last = out[out.length - 1]
    if (last && last.op === piece.op) last.text += piece.text
    else out.push({ ...piece })
  }
  return out
}

/**
 * How much of the new text was kept from the old, by non-space characters, from 0 to 1. Below
 * about half, a word diff is mostly noise and the block reads better as old and new whole.
 */
export function keptShare(words: DiffWord[]): number {
  let kept = 0
  let total = 0
  for (const word of words) {
    if (word.op === 'del') continue
    const size = word.text.replace(/\s+/g, '').length
    total += size
    if (word.op === 'same') kept += size
  }
  return total === 0 ? 1 : kept / total
}

/** Longest-common-subsequence diff of two token lists, common head and tail trimmed first. */
function lcsDiff(a: string[], b: string[]): DiffWord[] {
  let head = 0
  while (head < a.length && head < b.length && a[head] === b[head]) head += 1
  let tail = 0
  while (tail < a.length - head && tail < b.length - head && a[a.length - 1 - tail] === b[b.length - 1 - tail]) {
    tail += 1
  }
  const midA = a.slice(head, a.length - tail)
  const midB = b.slice(head, b.length - tail)
  const n = midA.length
  const m = midB.length
  const table = new Int32Array((n + 1) * (m + 1))
  const lcs = (i: number, j: number) => table[i * (m + 1) + j] ?? 0
  for (let i = n - 1; i >= 0; i -= 1) {
    for (let j = m - 1; j >= 0; j -= 1) {
      table[i * (m + 1) + j] = midA[i] === midB[j] ? lcs(i + 1, j + 1) + 1 : Math.max(lcs(i + 1, j), lcs(i, j + 1))
    }
  }
  const out: DiffWord[] = a.slice(0, head).map((text) => ({ op: 'same', text }))
  let i = 0
  let j = 0
  while (i < n && j < m) {
    const left = midA[i] ?? ''
    const right = midB[j] ?? ''
    if (left === right) {
      out.push({ op: 'same', text: left })
      i += 1
      j += 1
    } else if (lcs(i + 1, j) >= lcs(i, j + 1)) {
      out.push({ op: 'del', text: left })
      i += 1
    } else {
      out.push({ op: 'add', text: right })
      j += 1
    }
  }
  for (; i < n; i += 1) out.push({ op: 'del', text: midA[i] ?? '' })
  for (; j < m; j += 1) out.push({ op: 'add', text: midB[j] ?? '' })
  for (const text of a.slice(a.length - tail)) out.push({ op: 'same', text })
  return out
}

export interface DiffLine {
  op: 'same' | 'add' | 'del'
  text: string
}

/** A line diff of `before` to `after`: the longest common subsequence, then the rest. */
export function diffLines(before: string, after: string): DiffLine[] {
  return lcsDiff(before.split('\n'), after.split('\n'))
}
