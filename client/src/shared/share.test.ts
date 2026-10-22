import { describe, expect, it } from 'vitest'

import { ANSWER_LABEL, PRIMARY_LABEL, QUICK_LABEL } from './answers'
import type { SharedFinal } from './protocol'
import { answerFromShared, askerName, looksLikeSessionId, normaliseSessionId, unseenFinals } from './share'

describe('shared sessions', () => {
  it('rebuilds an answer from the snapshot with the labels the host shows', () => {
    const answer = answerFromShared(
      {
        ask_id: 'a',
        at: 5,
        screen: false,
        question: 'why us?',
        blocks: [
          { stage: 'quick', text: 'Because ' },
          { stage: 'primary', text: 'you ship.' },
        ],
        status: 'done',
        reason: 'stop',
      },
      'me',
      'Host',
    )
    expect(answer.blocks.map((block) => block.label)).toEqual([QUICK_LABEL, PRIMARY_LABEL])
    expect(answer.status).toBe('done')
    expect(answer.question).toBe('why us?')
    expect(answer.askedBy).toBe('Host')
  })

  it('leaves an answer still being written open', () => {
    const answer = answerFromShared(
      { ask_id: 'a', at: 5, screen: false, blocks: [{ stage: 'primary', text: 'So' }], status: 'streaming' },
      null,
      null,
    )
    expect(answer.status).toBe('streaming')
    expect(answer.blocks[0]?.label).toBe(ANSWER_LABEL)
  })

  it('names who asked, and nobody for your own', () => {
    expect(askerName({ id: 'me', name: 'Me' }, 'me', 'Host')).toBeUndefined()
    expect(askerName({ id: 'other', name: 'Ann' }, 'me', 'Host')).toBe('Ann')
    expect(askerName(undefined, 'me', 'Host')).toBe('Host')
    // On the host itself there is no host name to give: it asked, so it is "you".
    expect(askerName(undefined, null, null)).toBeUndefined()
  })

  it('adds only the finals a rejoining guest lacks', () => {
    const final = (n: number): SharedFinal => ({ type: 'final', source: 1, text: `${n}`, start: n, end: n + 1, n })
    expect(unseenFinals([final(1), final(2), final(3)], 2).map((line) => line.n)).toEqual([3])
  })

  it('reads a pasted session id', () => {
    const id = ' 3F2504E0-4F89-11D3-9A0C-0305E82C3301 \n'
    expect(looksLikeSessionId(id)).toBe(true)
    expect(normaliseSessionId(id)).toBe('3f2504e0-4f89-11d3-9a0c-0305e82c3301')
    expect(looksLikeSessionId('meeting')).toBe(false)
  })
})
