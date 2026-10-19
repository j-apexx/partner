/**
 * The two-stage answer, as the overlay assembles it.
 *
 * These cases are the protocol's awkward ones, and each is a thing that would be invisible
 * until it happened in front of a candidate mid-interview: a pre-answer that is followed by the
 * answer proper, one that turns out to *be* the answer, an answer with no bridge in front of it,
 * and an answer that was cut off by the token cap.
 */

import { describe, expect, it } from 'vitest'

import {
  ANSWER_LABEL,
  PRIMARY_LABEL,
  QUICK_LABEL,
  WHOLE_ANSWER_MARKER,
  appendDelta,
  closingNote,
  endAnswer,
  openAnswer,
} from './answers'

describe('answers', () => {
  it('opens on the keypress, before the server has said anything', () => {
    const answer = openAnswer('ask-1', 1000)
    expect(answer.status).toBe('thinking')
    expect(answer.blocks).toEqual([])
    expect(closingNote(answer)).toBeNull()
  })

  it('labels the bridge, then the answer proper, and never rewrites either', () => {
    let answer = openAnswer('ask-1')
    answer = appendDelta(answer, 'quick', "I'm in Berlin, ")
    answer = appendDelta(answer, 'quick', 'so I overlap with UK hours.')
    answer = appendDelta(answer, 'primary', 'The longer version is')
    expect(answer.blocks.map((block) => block.label)).toEqual([QUICK_LABEL, PRIMARY_LABEL])
    expect(answer.blocks[0]?.text).toBe("I'm in Berlin, so I overlap with UK hours.")
    expect(answer.blocks[1]?.text).toBe('The longer version is')
    expect(answer.status).toBe('streaming')
  })

  it('calls it just "the answer" when no pre-answer came first', () => {
    // A server with the stage off, or an older one: a client that ignored the field entirely
    // would see exactly this, and there is nothing on screen to tell it apart from.
    const answer = appendDelta(openAnswer('ask-2'), 'primary', "I'd go hub-and-spoke")
    expect(answer.blocks[0]?.label).toBe(ANSWER_LABEL)
  })

  it('says so when the pre-answer was the whole answer', () => {
    // Silence here is the one unacceptable outcome: a candidate who has just read two sentences
    // cannot otherwise tell whether to keep waiting mid-sentence for more.
    let answer = appendDelta(openAnswer('ask-3'), 'quick', 'I’m in Berlin.')
    answer = endAnswer(answer, 'stop', true)
    expect(closingNote(answer)).toBe(WHOLE_ANSWER_MARKER)
  })

  it('reports anything other than a clean stop, because a cut-off answer looks short', () => {
    const truncated = endAnswer(appendDelta(openAnswer('ask-4'), 'primary', 'half a th'), 'length')
    expect(closingNote(truncated)).toBe('[answer: length]')
    const clean = endAnswer(appendDelta(openAnswer('ask-5'), 'primary', 'all of it'), 'stop')
    expect(closingNote(clean)).toBeNull()
  })
})

describe('a typed question', () => {
  it('is kept on the answer it opened, and absent for the ask key', () => {
    expect(openAnswer('ask-q', 1000, 'What about BFD?').question).toBe('What about BFD?')
    expect(openAnswer('ask-k', 1000)).not.toHaveProperty('question')
  })
})
