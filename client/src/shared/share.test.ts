import { describe, expect, it } from 'vitest'

import { ANSWER_LABEL, PRIMARY_LABEL, QUICK_LABEL } from './answers'
import type { ChatMessage, SharedFinal } from './protocol'
import {
  answerFromShared,
  askerName,
  isMine,
  looksLikeSessionId,
  MAX_CHAT_SHOWN,
  mergeChat,
  normaliseSessionId,
  unseenFinals,
} from './share'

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

describe('a shared session\'s chat', () => {
  const ann = { id: 'g1', name: 'Ann' }
  const say = (id: string, at: number, from = ann, host = false): ChatMessage => ({
    id,
    at,
    from,
    text: id,
    ...(host ? { host: true } : {}),
  })

  it('merges what is sent again after a reconnect, each message once, oldest first', () => {
    const shown = [say('a', 1), say('c', 3)]
    const merged = mergeChat(shown, [say('b', 2), say('c', 3)])
    expect(merged.map((message) => message.id)).toEqual(['a', 'b', 'c'])
    expect(mergeChat(shown, [])).toBe(shown)
  })

  it('keeps as many as the server does', () => {
    const many = Array.from({ length: MAX_CHAT_SHOWN + 5 }, (_, index) => say(`m${index}`, index))
    const merged = mergeChat([], many)
    expect(merged).toHaveLength(MAX_CHAT_SHOWN)
    expect(merged[0]?.id).toBe('m5')
  })

  it('tells this window\'s own messages from the others\'', () => {
    const fromHost = say('h', 1, { id: 'host', name: 'Host' }, true)
    const fromAnn = say('a', 2)
    expect(isMine(fromHost, 'host', null)).toBe(true)
    expect(isMine(fromAnn, 'host', null)).toBe(false)
    expect(isMine(fromAnn, 'guest', 'g1')).toBe(true)
    expect(isMine(fromAnn, 'guest', 'g2')).toBe(false)
    expect(isMine(fromHost, 'guest', 'g1')).toBe(false)
  })
})
