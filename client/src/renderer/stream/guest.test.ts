import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { DEFAULT_HOTKEYS } from '@shared/hotkeys'
import type { SessionConfig } from '@shared/types'

import { GuestSession, type GuestEvents } from './guest'

class FakeSocket {
  static readonly OPEN = 1
  static all: FakeSocket[] = []
  readyState = 0
  sent: Record<string, unknown>[] = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  onclose: ((event: { code: number; reason: string }) => void) | null = null

  constructor(readonly url: string) {
    FakeSocket.all.push(this)
  }

  send(data: string): void {
    this.sent.push(JSON.parse(data))
  }

  close(): void {}

  open(): void {
    this.readyState = FakeSocket.OPEN
    this.onopen?.()
  }

  receive(message: object): void {
    this.onmessage?.({ data: JSON.stringify(message) })
  }

  drop(code: number): void {
    this.readyState = 3
    this.onclose?.({ code, reason: '' })
  }
}

const config: SessionConfig = {
  role: 'guest',
  streamUrl: 'ws://test/v1/stream',
  joinUrl: 'ws://test/v1/join',
  hostName: 'Host',
  token: 'token',
  sessionId: 'session',
  systemPrompt: '',
  profileId: null,
  promptSetId: null,
  hotkeys: { ...DEFAULT_HOTKEYS },
  language: 'en',
  captureMic: false,
  captureSpeaker: false,
  wavMic: '',
  wavSpeaker: '',
  wavMicDelayS: 0,
}

function events(): GuestEvents & Record<string, ReturnType<typeof vi.fn>> {
  return {
    status: vi.fn(),
    notice: vi.fn(),
    connection: vi.fn(),
    joined: vi.fn(),
    host: vi.fn(),
    hostState: vi.fn(),
    open: vi.fn(),
    delta: vi.fn(),
    end: vi.fn(),
    transcript: vi.fn(),
    chat: vi.fn(),
    ended: vi.fn(),
  }
}

const joined = {
  type: 'joined',
  session_id: 'session',
  you: { id: 'g1', name: 'Ann' },
  host: { name: 'Host', online: true },
  state: {},
  finals: [],
  partials: [],
  answers: [],
}

describe('a joined session', () => {
  beforeEach(() => {
    FakeSocket.all = []
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', FakeSocket)
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  function joinWith(handlers = events()) {
    const session = new GuestSession(config, handlers)
    session.start()
    const socket = FakeSocket.all.at(-1)!
    socket.open()
    return { session, socket, handlers }
  }

  it('joins on the join socket with its session id and token, and sends no audio', () => {
    const { socket } = joinWith()
    expect(socket.url).toBe('ws://test/v1/join')
    expect(socket.sent).toEqual([
      { type: 'join', session_id: 'session', token: 'token', client: 'client-desktop/0.1.0' },
    ])
  })

  it('hands what is pressed to the host, with what was typed', () => {
    const { session, socket, handlers } = joinWith()
    socket.receive(joined)
    expect(handlers.connection).toHaveBeenLastCalledWith('open')
    expect(session.action('ask', '  why us? ')).toBe(true)
    expect(session.action('font_larger')).toBe(true)
    expect(session.action('hide_from_sharing', undefined, true)).toBe(true)
    expect(socket.sent.slice(1)).toEqual([
      { type: 'action', action: 'ask', question: 'why us?' },
      { type: 'action', action: 'font_larger' },
      { type: 'action', action: 'hide_from_sharing', hidden: true },
    ])
  })

  it('shows the answers and captions it is sent', () => {
    const { socket, handlers } = joinWith()
    socket.receive(joined)
    socket.receive({ type: 'answer_open', ask_id: 'a', at: 1, screen: false, asked_by: { id: 'g1', name: 'Ann' } })
    socket.receive({ type: 'answer_delta', ask_id: 'a', text: 'Hi', stage: 'quick' })
    socket.receive({ type: 'answer_end', ask_id: 'a', reason: 'stop', quick_only: true })
    socket.receive({ type: 'final', source: 1, text: 'hello', start: 0, end: 1, n: 4 })
    expect(handlers.open).toHaveBeenCalledWith('a', 1, undefined, { id: 'g1', name: 'Ann' })
    expect(handlers.delta).toHaveBeenCalledWith('a', 'quick', 'Hi')
    expect(handlers.end).toHaveBeenCalledWith('a', 'stop', true)
    expect(handlers.transcript).toHaveBeenCalledWith('final', 1, 'hello', 0, 1, 4)
  })

  it('rejoins after a dropped socket, and stops once the session is over', () => {
    const { socket, handlers } = joinWith()
    socket.receive(joined)
    socket.drop(1006)
    vi.advanceTimersByTime(1000)
    const again = FakeSocket.all.at(-1)!
    expect(again).not.toBe(socket)
    again.open()
    again.receive({ type: 'session_ended', reason: 'ended' })
    expect(handlers.ended).toHaveBeenCalledWith('The host ended the session.')
    again.drop(1000)
    vi.advanceTimersByTime(60_000)
    expect(FakeSocket.all.at(-1)).toBe(again)
  })

  it('sends chat to everyone and shows what comes back, its own included', () => {
    const { session, socket, handlers } = joinWith()
    socket.receive(joined)
    expect(session.chat('  hi all  ')).toBe(true)
    expect(session.chat('   ')).toBe(false)
    expect(socket.sent.slice(1)).toEqual([{ type: 'chat', text: 'hi all' }])
    const message = { id: 'm1', at: 5, from: { id: 'g1', name: 'Ann' }, text: 'hi all' }
    socket.receive({ type: 'chat', message })
    expect(handlers.chat).toHaveBeenCalledWith(message)
  })

  it('says so when chat is sent too fast, or while not connected', () => {
    const { session, socket, handlers } = joinWith()
    socket.receive(joined)
    socket.receive({ type: 'warning', code: 'chat_too_fast', message: 'wait a moment' })
    expect(handlers.notice).toHaveBeenLastCalledWith('error', 'wait a moment')
    socket.drop(1006)
    expect(session.chat('anyone?')).toBe(false)
    expect(handlers.notice).toHaveBeenLastCalledWith('error', expect.stringContaining('not sent'))
  })

  it('takes a refusal as final', () => {
    const { socket, handlers } = joinWith()
    socket.receive({ type: 'error', code: 'unknown_session', message: 'no live session with that id' })
    socket.drop(1008)
    vi.advanceTimersByTime(60_000)
    expect(handlers.ended).toHaveBeenCalledWith('No live session with that id.')
    expect(FakeSocket.all).toHaveLength(1)
  })
})
