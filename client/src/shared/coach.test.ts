import { describe, expect, it } from 'vitest'

import {
  applySpeakers,
  bestRound,
  bestRoundFor,
  detectSpeakers,
  diffLines,
  diffWords,
  initialView,
  isLabelled,
  keptShare,
  mergeWithNext,
  partJudgment,
  ready,
  reduce,
  roundGates,
  segments,
  shownStatus,
  transcriptFromTurns,
  turnLines,
  type CoachView,
} from './coach'
import type { CoachEventFrame } from './protocol'
import type { CoachRound, CoachRun } from './types'

describe('detectSpeakers', () => {
  it('finds named speakers in order and guesses the interviewer speaks first', () => {
    const speakers = detectSpeakers(
      'Sarah Chen: Thanks for joining.\nJesse: Happy to be here.\nSarah Chen: Tell me about yourself.\nJesse: Sure.',
    )
    expect(speakers.map((s) => [s.name, s.lines, s.guess])).toEqual([
      ['Sarah Chen', 2, 'They'],
      ['Jesse', 2, 'You'],
    ])
    expect(isLabelled(speakers)).toBe(false)
  })

  it('knows They/You is already mapped', () => {
    const speakers = detectSpeakers('They: Hi.\nYou: Hello.')
    expect(isLabelled(speakers)).toBe(true)
    expect(speakers.map((s) => s.guess)).toEqual(['They', 'You'])
  })

  it('reads timestamps, asides, VTT voices and Otter-style headers', () => {
    const vtt = 'WEBVTT\n\n1\n00:00:01.000 --> 00:00:03.000\n<v Interviewer>Hi there.</v>\n\n2\n00:00:03.500 --> 00:00:05.000\n<v Me>Hello.</v>'
    expect(detectSpeakers(vtt).map((s) => [s.key, s.guess])).toEqual([
      ['interviewer', 'They'],
      ['me', 'You'],
    ])
    const otter = 'Sarah  0:03\nThanks for coming in.\nJesse  0:09\nThanks for having me.'
    expect(detectSpeakers(otter).map((s) => s.key)).toEqual(['sarah', 'jesse'])
    const stamped = '[00:12] Sarah (Acme): Hi.\n[00:15] Jesse: Hello.'
    expect(detectSpeakers(stamped).map((s) => s.key)).toEqual(['sarah', 'jesse'])
  })

  it('does not take "Note:" in an answer for a speaker', () => {
    const speakers = detectSpeakers('A: x\nThey: Why?\nYou: Because.\nNote: this is inline.')
    expect(speakers.map((s) => s.key)).toEqual(['they', 'you'])
  })
})

describe('applySpeakers', () => {
  it('relabels speakers, keeps continuation lines and drops a title', () => {
    const raw = 'Interview with Acme, 3 Oct\nSarah: Tell me about yourself.\nJesse: I build payments systems.\nMostly ledgers.\nSarah: Great.'
    expect(applySpeakers(raw, { sarah: 'They', jesse: 'You' })).toBe(
      'They: Tell me about yourself.\nYou: I build payments systems.\nMostly ledgers.\nThey: Great.',
    )
  })

  it('turns an Otter header into a label with the words after it', () => {
    const raw = 'Sarah  0:03\nThanks for coming in.\nJesse  0:09\nThanks for having me.'
    expect(applySpeakers(raw, { sarah: 'They', jesse: 'You' })).toBe(
      'They:\nThanks for coming in.\nYou:\nThanks for having me.',
    )
  })

  it('keeps a "speaker" mapped to text as part of the turn', () => {
    const raw = 'They: Why?\nYou: Two reasons.\nFirst: latency.\nThey: Ok.'
    expect(applySpeakers(raw, { they: 'They', you: 'You', first: 'text' })).toBe(
      'They: Why?\nYou: Two reasons.\nFirst: latency.\nThey: Ok.',
    )
  })
})

describe('transcriptFromTurns', () => {
  it('joins consecutive lines by one speaker', () => {
    expect(
      transcriptFromTurns([
        { speaker: 'They', text: 'Hi.' },
        { speaker: 'They', text: 'How are you?' },
        { speaker: 'You', text: 'Good.' },
      ]),
    ).toBe('They: Hi. How are you?\nYou: Good.')
  })
})

describe('segments', () => {
  it('cuts a line at its marks, first mark winning an overlap', () => {
    const text = 'You: I sharded the ledger by merchant.'
    const line = turnLines(text)[0]!
    const out = segments(text, line.start, line.end, [
      { start: 7, end: 14, kind: 'strength', ref: 'a' },
      { start: 10, end: 20, kind: 'weakness', ref: 'b' },
    ])
    expect(out.map((s) => [s.text, s.mark?.ref ?? null])).toEqual([
      ['You: I ', null],
      ['sharded', 'a'],
      [' the l', 'b'],
      ['edger by merchant.', null],
    ])
  })
})

describe('mergeWithNext', () => {
  it('folds a follow-up into the question before it', () => {
    const merged = mergeWithNext(
      [
        { question_turns: [0], answer_turns: [1], reaction_turn: 2, kind: 'x', topic: '', question: 'a' },
        { question_turns: [2], answer_turns: [3], reaction_turn: 4, kind: 'x', topic: '', question: 'b' },
      ],
      0,
    )
    // The follow-up question (turn 2) stays between the answers as context: the server drops an
    // exchange with an answer turn before one of its question turns.
    expect(merged).toEqual([
      { question_turns: [0], answer_turns: [1, 3], reaction_turn: 4, kind: 'x', topic: '', question: 'a' },
    ])
  })
})

function run(): CoachRun {
  return {
    id: 'r1',
    prompt_set_id: 'p1',
    prompt_set_tag: 'Mine',
    status: 'running',
    phase: 'intake',
    profile_title: 'Me',
    session_id: null,
    profile_content: 'Backend engineer.',
    transcript: 'They: Q?\nYou: A.\nThey: Nice.',
    baseline: { answer_contract: 'a', quick_contract: 'q' },
    options: {},
    state: {},
    usage: {},
    error: null,
    applied_version_id: null,
    active: true,
    created_at: '',
    updated_at: '',
    finished_at: null,
  }
}

let seq = 0
function event(kind: string, payload: Record<string, unknown>, stored = true): CoachEventFrame {
  return { type: 'event', seq: stored ? ++seq : null, kind, payload, at: '2026-10-27T00:00:00Z' }
}

const shape = {
  idx: 0,
  question_turns: [0],
  answer_turns: [1],
  reaction_turn: 2,
  kind: 'technical',
  topic: 'ledger',
  question: 'Q?',
  split: 'train',
  question_span: [0, 9],
  answer_span: [10, 17],
  reaction_span: [18, 29],
}

const round1: CoachRound = {
  n: 1,
  source: 'coach',
  answer_contract: 'a2',
  quick_contract: 'q2',
  changelog: [{ change: 'shorter', why: 'too long', addresses: [1] }],
  profile_suggestions: [],
  status: 'verifying',
  gate: null,
}

describe('reduce', () => {
  it('folds a run from intake to applied', () => {
    let view: CoachView = initialView(run())
    const frames = [
      event('exchanges', { exchanges: [shape] }),
      event('human_grade', {
        idx: 0,
        grade: { overall: 6, reaction: { signal: 'probing', evidence: '', reading: '' }, highlights: [] },
      }),
      event('replay_start', { key: 'q1', variant: 'baseline', sample: 0 }, false),
      event('replay_delta', { key: 'q1', variant: 'baseline', sample: 0, stage: 'quick', text: 'MORE\nSo, ' }, false),
      event('replay_delta', { key: 'q1', variant: 'baseline', sample: 0, stage: 'primary', text: 'we sharded.' }, false),
      event('replay_done', {
        key: 'q1',
        variant: 'baseline',
        sample: 0,
        replay: { quick: 'So,', primary: 'we sharded.', verdict: false, quick_only: false, error: null },
      }),
      event('round', { round: round1 }),
      event('judgment', {
        round: 1,
        key: 'q1',
        pair: 0,
        judgment: { winner: 'candidate', candidate_score: 8, baseline_score: 6, reason: '', candidate_first: true },
      }),
      event('gate', { round: 1, gate: { passed: true, reasons: [], metrics: { mean_gain: 2 } } }),
      event('status', { status: 'waiting', phase: 'approve' }),
      event('checkpoint', { name: 'approve' }),
      event('applied', { round: 1, version_id: 'v9' }),
      event('status', { status: 'completed', phase: 'done', summary: { questions: 1 } }),
    ]
    for (const frame of frames) view = reduce(view, frame)

    const exchange = view.run.state.exchanges![0]!
    expect(exchange.human?.overall).toBe(6)
    expect(exchange.replays?.baseline?.[0]?.primary).toBe('we sharded.')
    expect(view.live['q1/baseline/0']).toMatchObject({ done: true, primary: 'we sharded.' })
    const r = view.run.state.rounds![0]!
    expect(r.status).toBe('verified')
    expect(r.judgments?.q1?.[0]?.winner).toBe('candidate')
    expect(view.run.state.decision).toBe('applied')
    expect(view.run.applied_version_id).toBe('v9')
    expect(view.run.status).toBe('completed')
    expect(view.active).toBe(false)
    expect(view.activity.some((a) => a.text.includes('applied'))).toBe(true)
  })

  it('streams replay text live without storing it', () => {
    let view = initialView(run())
    view = reduce(view, event('replay_delta', { key: 'q2', variant: 'round1', sample: 1, stage: 'primary', text: 'Hel' }, false))
    view = reduce(view, event('replay_delta', { key: 'q2', variant: 'round1', sample: 1, stage: 'primary', text: 'lo' }, false))
    expect(view.live['q2/round1/1']?.primary).toBe('Hello')
    expect(view.lastSeq).toBe(0)
  })

  it('ignores a stored event it has already folded in', () => {
    let view = initialView(run())
    const note = event('note', { text: 'keep it short', at: 't1' })
    view = reduce(view, note)
    view = reduce(view, note)
    expect(view.run.state.notes).toEqual([{ text: 'keep it short', at: 't1' }])
    expect(view.activity).toHaveLength(1)
  })

  it('keeps a note already in the fetched state from being added twice', () => {
    const fetched = run()
    fetched.state.notes = [{ text: 'focus on design', at: 't0' }]
    const view = reduce(initialView(fetched), event('note', { text: 'focus on design', at: 't0' }))
    expect(view.run.state.notes).toHaveLength(1)
  })

  it('shows a run nobody is working on as interrupted, whatever history says', () => {
    let view = ready(initialView({ ...run(), status: 'interrupted', active: false }), false)
    view = reduce(view, event('status', { status: 'running', phase: 'grading' }))
    expect(view.run.status).toBe('running')
    expect(shownStatus(view)).toBe('interrupted')
  })

  it('a resumed run is live again after an old stop in its history', () => {
    let view = ready(initialView({ ...run(), active: true }), true)
    view = reduce(view, event('status', { status: 'interrupted', phase: 'grading' }))
    view = reduce(view, event('status', { status: 'running', phase: 'grading' }))
    expect(shownStatus(view)).toBe('running')
  })

  it('drops the "writing" line once what it was writing for arrives', () => {
    let view = initialView(run())
    view = reduce(view, event('progress', { label: 'grading answer 1', chars: 1200 }, false))
    expect(view.progress?.label).toBe('grading answer 1')
    view = reduce(view, event('status', { status: 'waiting', phase: 'review' }))
    expect(view.progress).toBeNull()
  })

  it('records a conflict, and clears it once applied', () => {
    let view = initialView(run())
    view = reduce(view, event('conflict', { message: 'the set was edited' }))
    expect(view.conflict).toBe('the set was edited')
    view = reduce(view, event('applied', { round: 1, version_id: null }))
    expect(view.conflict).toBeNull()
  })
})

describe('bestRound', () => {
  it('prefers a passed round, then the biggest gain', () => {
    const rounds: CoachRound[] = [
      { ...round1, n: 1, status: 'failed', gate: { passed: false, reasons: ['x'], metrics: { mean_gain: 3 } } },
      { ...round1, n: 2, status: 'verified', gate: { passed: true, reasons: [], metrics: { mean_gain: 1 } } },
      { ...round1, n: 3, status: 'lint_failed', gate: null },
    ]
    expect(bestRound(rounds)?.n).toBe(2)
    expect(bestRound([rounds[0]!])?.n).toBe(1)
    expect(bestRound([])).toBeNull()
  })
})

describe('diffWords', () => {
  it('marks the words that changed inside a paragraph', () => {
    const before = 'Keep it under 150 words.'
    const after = 'Keep it under 120 words, always.'
    const words = diffWords(before, after)
    expect(words[0]).toEqual({ op: 'same', text: 'Keep it under ' })
    expect(words.filter((w) => w.op !== 'add').map((w) => w.text).join('')).toBe(before)
    expect(words.filter((w) => w.op !== 'del').map((w) => w.text).join('')).toBe(after)
    expect(words.filter((w) => w.op === 'del').map((w) => w.text)).toContain('150')
    expect(words.filter((w) => w.op === 'add').map((w) => w.text)).toContain('120')
  })

  it('tells a small edit from a rewrite', () => {
    expect(keptShare(diffWords('Keep it under 150 words.', 'Keep it under 120 words.'))).toBeGreaterThan(0.5)
    expect(keptShare(diffWords('Speak as the candidate.', 'Answer with one concrete example from your past.'))).toBeLessThan(0.5)
    expect(keptShare([])).toBe(1)
  })
})

describe('diffLines', () => {
  it('marks what was added and removed and keeps the rest', () => {
    expect(diffLines('a\nb\nc\nd', 'a\nB\nc\nd\ne')).toEqual([
      { op: 'same', text: 'a' },
      { op: 'del', text: 'b' },
      { op: 'add', text: 'B' },
      { op: 'same', text: 'c' },
      { op: 'same', text: 'd' },
      { op: 'add', text: 'e' },
    ])
  })

  it('handles identical and empty texts', () => {
    expect(diffLines('x', 'x')).toEqual([{ op: 'same', text: 'x' }])
    expect(diffLines('', 'y')).toEqual([
      { op: 'del', text: '' },
      { op: 'add', text: 'y' },
    ])
  })
})

describe('the two prompts, approved separately', () => {
  const gate = (passed: boolean, gain: number) => ({ passed, reasons: passed ? [] : ['lost'], metrics: { mean_gain: gain } })

  it('folds per-prompt gates, one prompt applied, the other kept, then the decision', () => {
    let view: CoachView = initialView(run())
    const frames = [
      event('round', { round: round1 }),
      event('judgment', {
        round: 1,
        key: 'q1',
        pair: 0,
        judgment: {
          quick: { winner: 'candidate', candidate_score: 8, baseline_score: 5, reason: 'opens better' },
          answer: { winner: 'baseline', candidate_score: 5, baseline_score: 8, reason: 'too long' },
          candidate_verdict_right: true,
          baseline_verdict_right: true,
          candidate_first: true,
        },
      }),
      event('gate', {
        round: 1,
        gate: { passed: true, reasons: ['answer prompt: lost'], metrics: { mean_gain: 3 } },
        gates: { quick: gate(true, 3), answer: gate(false, -3) },
      }),
      event('applied', { round: 1, parts: ['quick'], version_id: 'v9' }),
    ]
    for (const frame of frames) view = reduce(view, frame)
    const r = view.run.state.rounds![0]!
    expect(roundGates(r, view.run.baseline)).toMatchObject({ quick: { passed: true }, answer: { passed: false } })
    expect(partJudgment(r.judgments?.q1?.[0], 'quick')?.winner).toBe('candidate')
    expect(partJudgment(r.judgments?.q1?.[0], 'answer')?.winner).toBe('baseline')
    expect(view.run.state.applied_parts).toEqual({ quick: 1 })
    // Not decided while the answer prompt is still to apply or keep.
    expect(view.run.state.decision).toBeUndefined()

    view = reduce(view, event('declined', { parts: ['answer'] }))
    view = reduce(view, event('decided', { decision: 'applied' }))
    expect(view.run.state.declined_parts).toEqual(['answer'])
    expect(view.run.state.decision).toBe('applied')
  })

  it('reads a round from before the split as one gate for each prompt it changed', () => {
    const old: CoachRound = { ...round1, quick_contract: 'q', status: 'verified', gate: gate(true, 2) }
    const baseline = { answer_contract: 'a', quick_contract: 'q' }
    expect(roundGates(old, baseline)).toEqual({ quick: null, answer: gate(true, 2) })
    expect(partJudgment({ winner: 'candidate', candidate_score: 8, baseline_score: 6, reason: '', candidate_first: true }, 'answer')?.winner).toBe(
      'candidate',
    )
    expect(partJudgment({ winner: 'candidate', candidate_first: true }, 'quick')).toBeNull()
  })

  it('picks the best round for each prompt among those that passed it', () => {
    const baseline = { answer_contract: 'a', quick_contract: 'q' }
    const rounds: CoachRound[] = [
      { ...round1, n: 1, status: 'verified', gate: gate(true, 3), gates: { quick: gate(true, 3), answer: gate(false, -1) } },
      { ...round1, n: 2, quick_contract: 'q', status: 'verified', gate: gate(true, 1), gates: { quick: null, answer: gate(true, 1) } },
    ]
    expect(bestRoundFor(rounds, baseline, 'quick')?.n).toBe(1)
    expect(bestRoundFor(rounds, baseline, 'answer')?.n).toBe(2)
  })
})
