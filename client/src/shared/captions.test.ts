import { describe, expect, it } from 'vitest'

import { EMPTY_CAPTIONS, LIVE_TTL_MS, applyCaption, expireCaptions } from './captions'
import type { CaptionEvent, CaptionSnapshot } from './types'

const partial = (source: number, start: number, text: string): CaptionEvent => ({
  kind: 'partial',
  source,
  text,
  start,
  end: start + 1,
})
const final = (source: number, start: number, end: number, text: string): CaptionEvent => ({
  kind: 'final',
  source,
  text,
  start,
  end,
})

function run(...events: CaptionEvent[]): CaptionSnapshot {
  return events.reduce((state, event) => applyCaption(state, event, 0), EMPTY_CAPTIONS)
}

describe('captions', () => {
  it('a late final settles its own caption, not the next one already on screen', () => {
    const state = run(
      partial(1, 0, 'hello there'),
      // The next utterance starts after a pause, before the first one's final lands.
      partial(1, 2.6, 'how are'),
      final(1, 0.1, 2.0, 'Hello there.'),
    )
    expect(state.finals).toEqual([{ source: 1, text: 'Hello there.' }])
    expect(state.partials.map((live) => live.text)).toEqual(['how are'])
  })

  it('keeps the next caption when speech was cut mid-flow', () => {
    const state = run(partial(1, 0, 'a long'), partial(1, 7.0, 'and then'), final(1, 0, 7.0, 'A long one.'))
    expect(state.partials.map((live) => live.text)).toEqual(['and then'])
  })

  it('updates a caption in place and clears it with an empty partial', () => {
    let state = run(partial(0, 1, 'one'), partial(0, 1, 'one two'))
    expect(state.partials.map((live) => live.text)).toEqual(['one two'])
    state = applyCaption(state, partial(0, 1, ''), 0)
    expect(state.partials).toEqual([])
  })

  it('does not touch the other speaker', () => {
    const state = run(partial(0, 0, 'mine'), final(1, 0, 3, 'Theirs.'))
    expect(state.partials.map((live) => live.text)).toEqual(['mine'])
  })

  it('drops a caption that is never settled', () => {
    const state = run(partial(1, 0, 'filtered'))
    expect(expireCaptions(state, LIVE_TTL_MS - 1)).toBe(state)
    expect(expireCaptions(state, LIVE_TTL_MS).partials).toEqual([])
  })
})
