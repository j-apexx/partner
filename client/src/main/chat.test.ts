import { beforeEach, describe, expect, it } from 'vitest'

import * as chat from './chat'

const say = (id: string, at: number) => ({ id, at, from: { id: 'g1', name: 'Ann' }, text: id })

describe('the chat the chat window opens with', () => {
  beforeEach(() => chat.clear())

  it('keeps each message once, oldest first, whatever order it is sent in', () => {
    chat.add([say('b', 2)])
    chat.add([say('a', 1), say('b', 2)])
    expect(chat.snapshot().messages.map((message) => message.id)).toEqual(['a', 'b'])
  })

  it('ignores what is not a message', () => {
    chat.add([{ id: 'x' }, null, 'hello', say('a', 1)])
    chat.add('not a list')
    expect(chat.snapshot().messages.map((message) => message.id)).toEqual(['a'])
  })

  it('keeps who is chatting, and forgets it all for a new session', () => {
    chat.setContext({ role: 'guest', me: 'g1', hostName: 'Host', guests: 0, canSend: true })
    chat.setContext({ canSend: false })
    expect(chat.snapshot()).toMatchObject({ role: 'guest', me: 'g1', hostName: 'Host', canSend: false })
    chat.add([say('a', 1)])
    chat.clear()
    expect(chat.snapshot()).toMatchObject({ messages: [], role: null, canSend: false })
  })
})
