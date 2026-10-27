import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { DEFAULT_HOTKEYS } from '@shared/hotkeys'
import type { SessionConfig } from '@shared/types'

import { StreamSession, type StreamEvents } from './client'

/** Just enough of a browser WebSocket to see what the session sends, and in what order. */
class FakeSocket {
  static readonly OPEN = 1
  static last: FakeSocket | null = null
  readyState = 0
  bufferedAmount = 0
  sent: unknown[] = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  onerror: (() => void) | null = null
  onclose: ((event: { code: number; reason: string }) => void) | null = null

  constructor(readonly url: string) {
    FakeSocket.last = this
  }

  send(data: unknown): void {
    this.sent.push(typeof data === 'string' ? JSON.parse(data) : data)
  }

  close(): void {}

  open(): void {
    this.readyState = FakeSocket.OPEN
    this.onopen?.()
  }

  receive(message: object): void {
    this.onmessage?.({ data: JSON.stringify(message) })
  }

  /** The JSON messages of one type, in the order they were sent. */
  messages(type: string): Record<string, unknown>[] {
    return this.sent.filter(
      (message): message is Record<string, unknown> =>
        typeof message === 'object' && message !== null && (message as { type?: unknown }).type === type,
    )
  }
}

const config: SessionConfig = {
  role: 'host',
  streamUrl: 'ws://test/v1/stream',
  joinUrl: 'ws://test/v1/join',
  hostName: null,
  token: null,
  sessionId: 'session',
  systemPrompt: 'notes',
  profileId: null,
  promptSetId: null,
  hotkeys: { ...DEFAULT_HOTKEYS },
  language: 'en',
  captureMic: true,
  captureSpeaker: false,
  wavMic: '',
  wavSpeaker: '',
  wavMicDelayS: 0,
}

const events: StreamEvents = {
  status: () => undefined,
  notice: () => undefined,
  connection: () => undefined,
  delta: () => undefined,
  end: () => undefined,
  transcript: () => undefined,
}

function connect(captureScreen?: () => Promise<string | null>, screen: string | null = 'gemini') {
  const session = new StreamSession(config, events, { captureScreen })
  session.start()
  const socket = FakeSocket.last!
  socket.open()
  socket.receive({ type: 'ready', transcript_owner: 'server', answers: 'groq', screen })
  return { session, socket }
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 0))

describe('the screenshot sent with an ask', () => {
  beforeEach(() => {
    vi.stubGlobal('WebSocket', FakeSocket)
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('goes out after the ask, which is never held back for it', async () => {
    let finish: (image: string | null) => void = () => undefined
    const capture = () => new Promise<string | null>((resolve) => (finish = resolve))
    const { session, socket } = connect(capture)

    const askId = session.ask('What is the complexity?', true)
    // On the wire already, before the screenshot exists.
    expect(socket.messages('ask')).toEqual([
      { type: 'ask', ask_id: askId, system_prompt: 'notes', question: 'What is the complexity?', screen: true },
    ])
    expect(socket.messages('screen')).toEqual([])

    finish('data:image/jpeg;base64,AAAA')
    await flush()
    expect(socket.messages('screen')).toEqual([
      { type: 'screen', ask_id: askId, image: 'data:image/jpeg;base64,AAAA' },
    ])
  })

  it('says so when none could be taken, so the server stops waiting', async () => {
    const { session, socket } = connect(() => Promise.reject(new Error('no screen')))
    const askId = session.ask('typed', true)
    await flush()
    expect(socket.messages('screen')).toEqual([{ type: 'screen', ask_id: askId }])
  })

  it('is not taken for an ordinary ask', async () => {
    const capture = vi.fn(async () => 'data:image/jpeg;base64,AAAA')
    const { session, socket } = connect(capture)
    session.ask('typed')
    await flush()
    expect(capture).not.toHaveBeenCalled()
    expect(socket.messages('ask')[0]).not.toHaveProperty('screen')
    expect(socket.messages('screen')).toEqual([])
  })

  it('is not taken when the server does not read screens, though the ask still says screen', async () => {
    const capture = vi.fn(async () => 'data:image/jpeg;base64,AAAA')
    const { session, socket } = connect(capture, null)
    session.ask('typed', true)
    await flush()
    expect(capture).not.toHaveBeenCalled()
    // Still flagged: it is what picks the screen-answer model on the server.
    expect(socket.messages('ask')[0]).toHaveProperty('screen', true)
    expect(socket.messages('screen')).toEqual([])
  })

  it('sends the captured screenshots in place of a fresh one, in order, right after the ask', () => {
    const capture = vi.fn(async () => 'data:image/jpeg;base64,FRESH')
    const { session, socket } = connect(capture)
    const shots = ['data:image/jpeg;base64,ONE', 'data:image/jpeg;base64,TWO', 'data:image/jpeg;base64,THREE']
    const askId = session.ask('explain the diagram', true, shots)
    expect(capture).not.toHaveBeenCalled()
    expect(socket.messages('ask')[0]).toMatchObject({ screen: true, screen_count: 3 })
    expect(socket.messages('screen')).toEqual([{ type: 'screen', ask_id: askId, images: shots }])
    // The ask first: the pre-answer is never held up behind the upload.
    const kinds = socket.sent.map((message) => (message as { type: string }).type)
    expect(kinds.indexOf('ask')).toBeLessThan(kinds.indexOf('screen'))
  })

  it('sends one captured screenshot as a plain one', () => {
    const { session, socket } = connect(vi.fn(async () => null))
    const askId = session.ask('typed', true, ['data:image/jpeg;base64,ONE'])
    expect(socket.messages('ask')[0]).not.toHaveProperty('screen_count')
    expect(socket.messages('screen')).toEqual([
      { type: 'screen', ask_id: askId, image: 'data:image/jpeg;base64,ONE' },
    ])
  })

  it('sends no captured screenshots with an ordinary ask, or to a server that reads none', () => {
    const shots = ['data:image/jpeg;base64,ONE', 'data:image/jpeg;base64,TWO']
    const reading = connect(vi.fn(async () => null))
    reading.session.ask('typed', false, shots)
    expect(reading.socket.messages('screen')).toEqual([])
    expect(reading.session.readsScreen).toBe(true)

    const blind = connect(vi.fn(async () => null), null)
    blind.session.ask('typed', true, shots)
    expect(blind.socket.messages('screen')).toEqual([])
    expect(blind.socket.messages('ask')[0]).not.toHaveProperty('screen_count')
    expect(blind.session.readsScreen).toBe(false)
  })
})

describe('a shared session, on the host', () => {
  beforeEach(() => {
    vi.stubGlobal('WebSocket', FakeSocket)
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  function host(overrides: Partial<StreamEvents> = {}, token: string | null = 'token') {
    const session = new StreamSession({ ...config, token }, { ...events, ...overrides })
    session.start()
    const socket = FakeSocket.last!
    socket.open()
    return { session, socket }
  }

  it('asks to be shared only when signed in', () => {
    expect(host().socket.messages('hello')[0]).toHaveProperty('share', true)
    expect(host({}, null).socket.messages('hello')[0]).not.toHaveProperty('share')
  })

  it('names its prompt set in the hello only when signed in and one was picked', () => {
    const hello = (promptSetId: string | null, token: string | null) => {
      new StreamSession({ ...config, token, promptSetId }, events).start()
      const socket = FakeSocket.last!
      socket.open()
      return socket.messages('hello')[0]
    }
    expect(hello('set-1', 'token')).toHaveProperty('prompt_set_id', 'set-1')
    expect(hello(null, 'token')).not.toHaveProperty('prompt_set_id')
    expect(hello('set-1', null)).not.toHaveProperty('prompt_set_id')
  })

  it('sends its display state once the server says it is shared, and on every change', () => {
    const shareable = vi.fn()
    const { session, socket } = host({ shareable })
    // Before `ready`: kept, not sent.
    session.shareState({ font_size: 16, captures: 0 })
    expect(socket.messages('share_state')).toEqual([])
    socket.receive({ type: 'ready', transcript_owner: 'server', answers: 'groq', share: true })
    expect(shareable).toHaveBeenCalledWith(true)
    expect(socket.messages('share_state')).toEqual([{ type: 'share_state', state: { font_size: 16, captures: 0 } }])
    session.shareState({ font_size: 17, captures: 2 })
    expect(socket.messages('share_state')[1]).toEqual({ type: 'share_state', state: { font_size: 17, captures: 2 } })
  })

  it('sends none to a server that does not share it', () => {
    const { session, socket } = host()
    socket.receive({ type: 'ready', transcript_owner: 'server', answers: 'groq' })
    session.shareState({ font_size: 16, captures: 0 })
    expect(socket.messages('share_state')).toEqual([])
  })

  it('hears who joined and what they pressed', () => {
    const guests = vi.fn()
    const guestAction = vi.fn()
    const { socket } = host({ guests, guestAction })
    const ann = { id: 'g1', name: 'Ann' }
    socket.receive({ type: 'guests', guests: [ann] })
    socket.receive({ type: 'guest_action', action: 'ask', guest: ann, question: 'why?' })
    expect(guests).toHaveBeenCalledWith([ann])
    expect(guestAction).toHaveBeenCalledWith({ type: 'guest_action', action: 'ask', guest: ann, question: 'why?' })
  })

  it('chats only once shared, and hears what comes back', () => {
    const chat = vi.fn()
    const chatHistory = vi.fn()
    const notice = vi.fn()
    const { session, socket } = host({ chat, chatHistory, notice })
    // Not shared yet: not sent, and said so.
    expect(session.chat('hello')).toBe(false)
    expect(notice).toHaveBeenCalledWith('error', expect.stringContaining('not sent'))
    socket.receive({ type: 'ready', transcript_owner: 'server', answers: 'groq', share: true })
    expect(session.chat('  hello  ')).toBe(true)
    expect(socket.messages('chat')).toEqual([{ type: 'chat', text: 'hello' }])
    const message = { id: 'm1', at: 1, from: { id: 'host', name: 'Host' }, text: 'hello', host: true }
    socket.receive({ type: 'chat', message })
    socket.receive({ type: 'chat_history', messages: [message] })
    expect(chat).toHaveBeenCalledWith(message)
    expect(chatHistory).toHaveBeenCalledWith([message])
  })

  it('says which guest an ask was for', () => {
    const { session, socket } = host()
    socket.receive({ type: 'ready', transcript_owner: 'server', answers: 'groq', share: true })
    session.ask('why?', false, [], 'g1')
    expect(socket.messages('ask')[0]).toMatchObject({ question: 'why?', asked_by: 'g1' })
  })
})
