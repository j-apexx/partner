/**
 * The transcript buffer, against the same cases `client_cli/tests/test_transcript.py` covers:
 * speaker labels, merged consecutive turns, the live partial marked "(still speaking)", the
 * partial superseded by its final, and the omission marker once the oldest turns are dropped.
 */

import { describe, expect, it } from 'vitest'

import { SOURCE_MIC, SOURCE_SPEAKER } from './protocol'
import { OMISSION_MARKER, TranscriptBuffer } from './transcript'

/** A clock the test moves by hand, so expiry is asserted rather than waited for. */
function clock(start = 0) {
  const time = { now: start }
  return { time, read: () => time.now }
}

describe('TranscriptBuffer', () => {
  it('labels the speakers and merges consecutive turns by one of them', () => {
    const buffer = new TranscriptBuffer()
    buffer.addFinal(SOURCE_SPEAKER, 'how would you lay out VPCs?')
    buffer.addFinal(SOURCE_MIC, 'hub and spoke')
    buffer.addFinal(SOURCE_MIC, 'with a transit gateway per region')
    expect(buffer.render()).toBe(
      'They: how would you lay out VPCs?\nYou: hub and spoke with a transit gateway per region',
    )
  })

  it('puts the live caption last and flags it, because it is the question being asked', () => {
    const buffer = new TranscriptBuffer()
    buffer.addFinal(SOURCE_MIC, 'that works for me')
    buffer.notePartial(SOURCE_SPEAKER, 'and how would you monitor')
    expect(buffer.render()).toBe(
      'You: that works for me\nThey (still speaking): and how would you monitor',
    )
  })

  it('drops a caption its final superseded, so the sentence is not asked about twice', () => {
    const buffer = new TranscriptBuffer()
    buffer.notePartial(SOURCE_SPEAKER, 'and how would you')
    buffer.addFinal(SOURCE_SPEAKER, 'and how would you monitor it?')
    expect(buffer.render()).toBe('They: and how would you monitor it?')
  })

  it('expires a caption that was never finalised', () => {
    const { time, read } = clock()
    const buffer = new TranscriptBuffer({ partialTtlMs: 8000, now: read })
    buffer.notePartial(SOURCE_SPEAKER, 'erm')
    expect(buffer.empty).toBe(false)
    // An utterance the server discarded as too short never produces a final, and a stale line
    // in the prompt is worse than no line.
    time.now += 9000
    expect(buffer.render()).toBe('')
    expect(buffer.empty).toBe(true)
  })

  it('says the conversation was truncated once it starts dropping turns', () => {
    const buffer = new TranscriptBuffer({ maxTurns: 2 })
    buffer.addFinal(SOURCE_SPEAKER, 'one')
    buffer.addFinal(SOURCE_MIC, 'two')
    buffer.addFinal(SOURCE_SPEAKER, 'three')
    const rendered = buffer.render()
    expect(rendered.startsWith(OMISSION_MARKER)).toBe(true)
    expect(rendered).not.toContain('one')
    expect(rendered).toContain('three')
  })

  it('trims on characters as well as turns', () => {
    const buffer = new TranscriptBuffer({ maxChars: 10 })
    buffer.addFinal(SOURCE_MIC, 'aaaaaaaa')
    buffer.addFinal(SOURCE_MIC, 'bbbbbbbb')
    expect(buffer.render()).toBe(`${OMISSION_MARKER}\nYou: bbbbbbbb`)
  })

  it('ignores empty text, and an empty partial clears that source', () => {
    const buffer = new TranscriptBuffer()
    buffer.addFinal(SOURCE_MIC, '   ')
    expect(buffer.empty).toBe(true)
    buffer.notePartial(SOURCE_SPEAKER, 'half a word')
    buffer.notePartial(SOURCE_SPEAKER, '')
    expect(buffer.empty).toBe(true)
  })
})
