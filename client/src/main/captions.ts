/**
 * The transcript so far, held here so the caption window can open at any point in a session
 * and still show what was said before it opened. The session window is the source (it owns
 * the socket); this is just a relay with a memory.
 */

import type { CaptionEvent, CaptionSnapshot } from '@shared/types'

/** Enough to scroll back through; a caption window is not an archive. */
const MAX_FINALS = 500

let finals: CaptionSnapshot['finals'] = []
let partials = new Map<number, string>()

export function add(event: CaptionEvent): void {
  const text = event.text.trim()
  if (event.kind === 'final') {
    // The final replaces the caption it was transcribed from.
    partials.delete(event.source)
    if (!text) return
    finals.push({ source: event.source, text })
    if (finals.length > MAX_FINALS) finals = finals.slice(-MAX_FINALS)
  } else if (text) {
    partials.set(event.source, text)
  } else {
    partials.delete(event.source)
  }
}

export function snapshot(): CaptionSnapshot {
  return { finals: [...finals], partials: Object.fromEntries(partials) }
}

/** A new session starts with an empty transcript. */
export function clear(): void {
  finals = []
  partials = new Map()
}
