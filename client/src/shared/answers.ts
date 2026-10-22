/**
 * An answer on screen: the two-stage state machine, and the words used to label it.
 *
 * This is the part of `client_cli/src/render.py` that is not drawing -- and it lives here, away
 * from React, because the subtlety is all in the protocol rather than in the layout:
 *
 * * an answer arrives as one `answer_start`, then every `quick` delta, then every `primary`
 *   one, then exactly one `answer_end`. The server never interleaves the two, because the two
 *   texts are read one after the other;
 * * each stage is labelled above its first words, so a glance says which one is being read --
 *   and the label for the answer proper doubles as the handoff, which the candidate needs to
 *   see coming while still speaking the line above it;
 * * there may be no `primary` deltas at all, and that is a *success*: some turns need no fuller
 *   answer, the pre-answer was the whole answer, and `answer_end.quick_only` says so. Silence
 *   there is the one unacceptable outcome -- a candidate who has just read two sentences cannot
 *   otherwise tell whether to keep waiting;
 * * anything other than `reason: "stop"` is worth showing, because a truncated answer and a
 *   short one look identical.
 */

import type { AnswerStage } from './protocol'

/** What each stage is called on screen. The same three names the CLI renderer uses. */
export const QUICK_LABEL = '-- pre-answer --'
export const PRIMARY_LABEL = '-- primary answer --'
/** When no pre-answer came first there is nothing to tell the answer apart from. */
export const ANSWER_LABEL = '-- answer --'
/** Printed instead of nothing when the pre-answer turned out to be the whole answer. */
export const WHOLE_ANSWER_MARKER = "-- that's the whole answer --"

export interface AnswerBlock {
  stage: AnswerStage
  /** The label above this block's first words, decided when the block was opened. */
  label: string
  text: string
}

export interface Answer {
  askId: string
  /** Wall clock of the keypress, for the timestamp on screen. */
  at: number
  blocks: AnswerBlock[]
  /** `thinking` until the first delta, then `streaming`, then `done` on `answer_end`. */
  status: 'thinking' | 'streaming' | 'done'
  /** From `answer_end`: `stop`, `length`, `empty`, `superseded`, `timeout`, ... */
  reason?: string
  quickOnly?: boolean
  /** What the candidate typed in place of "What should I say?"; absent for the ask key. */
  question?: string
  /**
   * On a shared session, who asked, when it was not this window's user: a guest's name on the
   * host, or the host's or another guest's on a guest. Absent means you.
   */
  askedBy?: string
}

/**
 * Opened on the keypress rather than on `answer_start`, so the press is visible immediately
 * instead of after a round trip -- the same reason `request_ask` opens it locally in the CLI.
 */
export function openAnswer(
  askId: string,
  at: number = Date.now(),
  question?: string,
  askedBy?: string,
): Answer {
  return {
    askId,
    at,
    blocks: [],
    status: 'thinking',
    ...(question ? { question } : {}),
    ...(askedBy ? { askedBy } : {}),
  }
}

/** Append a delta in arrival order. Never a rewrite, and never a reordering of the stages. */
export function appendDelta(answer: Answer, stage: AnswerStage, text: string): Answer {
  const last = answer.blocks[answer.blocks.length - 1]
  if (last && last.stage === stage) {
    const blocks = answer.blocks.slice(0, -1).concat({ ...last, text: last.text + text })
    return { ...answer, blocks, status: 'streaming' }
  }
  // A new stage: the label is fixed now, because whether a bridge came first is knowable only
  // at this moment and must not change once the candidate has read it.
  const label = stage === 'quick' ? QUICK_LABEL : answer.blocks.length ? PRIMARY_LABEL : ANSWER_LABEL
  return { ...answer, blocks: [...answer.blocks, { stage, label, text }], status: 'streaming' }
}

export function endAnswer(answer: Answer, reason: string, quickOnly = false): Answer {
  return { ...answer, status: 'done', reason, quickOnly }
}

/**
 * The line to show under a finished answer, or `null` when it simply finished.
 *
 * `quick_only` is loud rather than quiet on purpose: it is the one case where nothing went
 * wrong and yet saying nothing would leave a talking candidate waiting mid-sentence for text
 * that is never coming.
 */
export function closingNote(answer: Answer): string | null {
  if (answer.status !== 'done') return null
  if (answer.reason && answer.reason !== 'stop') return `[answer: ${answer.reason}]`
  if (answer.quickOnly) return WHOLE_ANSWER_MARKER
  return null
}

/** Human words for the `answer_end` reasons worth explaining, for the tooltip on that note. */
export const REASON_HELP: Record<string, string> = {
  length: 'the answer hit the token cap, so it is cut off mid-thought',
  empty: 'the model produced no text at all -- typically a reasoning model that spent its budget thinking',
  superseded: 'a newer ask replaced this one',
  timeout: 'the provider did not answer in time',
  stalled: 'the provider stopped mid-stream',
  error: 'the provider returned an error',
  unavailable: 'this server has no answer engine configured',
}
