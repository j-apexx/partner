/**
 * The caption window's state: settled lines, plus the live captions still being recognised.
 *
 * Live captions are kept **per utterance** (keyed by source and start time), not per speaker.
 * The settled text for an utterance arrives a few seconds after it ends, by which time the
 * next utterance's caption is already on screen; keyed per speaker, that settled text would
 * wipe out the newer caption, which then flickers back on its next update.
 */

import type { CaptionEvent, CaptionSnapshot, LiveCaption } from './types'

/** Enough to scroll back through; a caption window is not an archive. */
const MAX_FINALS = 500

/** A live caption nobody has updated or settled for this long is dropped (its final was filtered). */
export const LIVE_TTL_MS = 10_000

/** Caption and utterance times come from different clocks of the same stream; allow some slack. */
const SLACK_S = 0.05

export const EMPTY_CAPTIONS: CaptionSnapshot = { finals: [], partials: [] }

export function applyCaption(state: CaptionSnapshot, event: CaptionEvent, now = Date.now()): CaptionSnapshot {
  const text = event.text.trim()
  const sameSegment = (live: LiveCaption) =>
    live.source === event.source && Math.abs(live.start - event.start) < SLACK_S

  if (event.kind === 'final') {
    // The final settles every caption of this speaker that began before it ended. The next
    // utterance's caption starts at or after this one's end (right at it, when a long stretch
    // of speech is cut mid-flow), so it is kept.
    const partials = state.partials.filter(
      (live) => live.source !== event.source || live.start >= event.end - SLACK_S,
    )
    if (!text) return { ...state, partials }
    const finals = [...state.finals, { source: event.source, text }]
    return { finals: finals.length > MAX_FINALS ? finals.slice(-MAX_FINALS) : finals, partials }
  }

  const rest = state.partials.filter((live) => !sameSegment(live))
  if (!text) return { ...state, partials: rest }
  const partials = [...rest, { source: event.source, start: event.start, text, at: now }]
  partials.sort((a, b) => a.start - b.start)
  return { ...state, partials }
}

/** Drop live captions that were never settled. Returns the same object when nothing expired. */
export function expireCaptions(state: CaptionSnapshot, now = Date.now()): CaptionSnapshot {
  const partials = state.partials.filter((live) => now - live.at < LIVE_TTL_MS)
  return partials.length === state.partials.length ? state : { ...state, partials }
}
