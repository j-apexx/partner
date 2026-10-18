/**
 * The transcript so far, held here so the caption window can open at any point in a session
 * and still show what was said before it opened. The session window is the source (it owns
 * the socket); this is just a relay with a memory.
 */

import { EMPTY_CAPTIONS, applyCaption, expireCaptions } from '@shared/captions'
import type { CaptionEvent, CaptionSnapshot } from '@shared/types'

let state: CaptionSnapshot = EMPTY_CAPTIONS

export function add(event: CaptionEvent): void {
  state = applyCaption(state, event)
}

export function snapshot(): CaptionSnapshot {
  state = expireCaptions(state)
  return state
}

/** A new session starts with an empty transcript. */
export function clear(): void {
  state = EMPTY_CAPTIONS
}
