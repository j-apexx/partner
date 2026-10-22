/**
 * A joined session: the guest's side of a shared session, on `/v1/join`.
 *
 * No audio, and no asking of its own. It shows a copy of what the host's window shows -- the
 * captions and the answers, which the server copies to it as the host gets them -- and what it
 * presses is sent to the host to do (see `shared/share.ts`). Its chat messages go to everyone
 * in the session.
 *
 * A dropped socket is rejoined like the host's stream is reconnected, with backoff. Each join
 * starts with the session so far, which replaces what this window was showing, so nothing that
 * happened while it was away is lost. A refusal (no such session, signed out, full) and the end
 * of the session are final: there is nothing to rejoin.
 */

import {
  MAX_CHAT_CHARS,
  parseServerMessage,
  type AnswerStage,
  type ChatMessage,
  type GuestActionName,
  type GuestServerMessage,
  type HostState,
  type Joined,
} from '@shared/protocol'
import type { SessionConfig } from '@shared/types'

import type { ConnectionState } from './client'

const RECONNECT_MAX_MS = 30_000

export interface GuestEvents {
  status(text: string): void
  notice(level: 'info' | 'warning' | 'error', text: string): void
  connection(state: ConnectionState): void
  /** The session so far, on every join: replaces what is on screen. */
  joined(snapshot: Joined): void
  /** Whether the host is connected. Actions wait for it. */
  host(online: boolean): void
  hostState(state: HostState): void
  /** The host asked; an answer is coming. `askedBy` is the guest it asked for, if any. */
  open(askId: string, at: number, question: string | undefined, askedBy: { id: string; name: string } | undefined): void
  delta(askId: string, stage: AnswerStage, text: string): void
  end(askId: string, reason: string, quickOnly: boolean): void
  transcript(kind: 'final' | 'partial', source: number, text: string, start: number, end: number, n?: number): void
  /** A chat message, this guest's own included. Those before it joined come in `joined`. */
  chat(message: ChatMessage): void
  /** The session is over, or this guest was refused: nothing to rejoin. */
  ended(text: string): void
}

/** What a refusal or an ending says, in the window's words. */
const ENDINGS: Record<string, string> = {
  ended: 'The host ended the session.',
  host_gone: 'The host did not come back, so the session has ended.',
  server_stopping: 'The server stopped, so the session has ended.',
}

export class GuestSession {
  private socket: WebSocket | null = null
  private closing = false
  private over = false
  private backoffMs = 500
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null

  constructor(
    private readonly config: SessionConfig,
    private readonly events: GuestEvents,
  ) {}

  start(): void {
    this.closing = false
    this.connect()
  }

  private connect(): void {
    this.events.connection('connecting')
    let socket: WebSocket
    try {
      socket = new WebSocket(this.config.joinUrl)
    } catch (cause) {
      this.scheduleReconnect((cause as Error).message)
      return
    }
    this.socket = socket

    socket.onopen = () => {
      socket.send(
        JSON.stringify({
          type: 'join',
          session_id: this.config.sessionId,
          token: this.config.token ?? '',
          client: 'client-desktop/0.1.0',
        }),
      )
    }

    socket.onmessage = (event) => {
      if (typeof event.data !== 'string') return
      const message = parseServerMessage<GuestServerMessage>(event.data)
      if (message) this.handle(message)
    }

    socket.onclose = (event) => {
      this.socket = null
      this.events.connection('closed')
      if (this.closing || this.over) return
      // 1008 is a refusal, already explained by the error frame before it.
      if (event.code === 1008) {
        this.finish('')
        return
      }
      this.scheduleReconnect(event.reason || `connection closed (${event.code})`)
    }
  }

  private scheduleReconnect(why: string): void {
    if (this.closing || this.over) return
    const wait = this.backoffMs + Math.random() * 300
    this.events.status(`${why}; rejoining in ${(wait / 1000).toFixed(1)}s`)
    this.backoffMs = Math.min(this.backoffMs * 2, RECONNECT_MAX_MS)
    this.reconnectTimer = setTimeout(() => this.connect(), wait)
  }

  /**
   * Have the host do something, as if pressed there. False when it could not be sent. `hidden`
   * is the value `hide_from_sharing` sets on the host's windows.
   */
  action(action: GuestActionName, question?: string, hidden?: boolean): boolean {
    const socket = this.socket
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      this.events.notice('error', 'not connected to the session')
      return false
    }
    const typed = question?.trim()
    socket.send(
      JSON.stringify({
        type: 'action',
        action,
        ...(typed ? { question: typed } : {}),
        ...(hidden !== undefined ? { hidden } : {}),
      }),
    )
    return true
  }

  /**
   * Send a chat message to everyone in the session. False when it could not be sent. It is
   * shown when the server sends it back.
   */
  chat(text: string): boolean {
    const typed = text.trim()
    if (!typed) return false
    const socket = this.socket
    if (this.over || !socket || socket.readyState !== WebSocket.OPEN) {
      this.events.notice('error', 'not connected to the session; the message was not sent')
      return false
    }
    socket.send(JSON.stringify({ type: 'chat', text: typed.slice(0, MAX_CHAT_CHARS) }))
    return true
  }

  /** Leave the session. The host's carries on. */
  end(): void {
    this.closing = true
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer)
    const socket = this.socket
    if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'bye' }))
    socket?.close()
    this.socket = null
  }

  private finish(text: string): void {
    if (this.over) return
    this.over = true
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer)
    this.events.ended(text)
  }

  private handle(message: GuestServerMessage): void {
    switch (message.type) {
      case 'joined':
        this.backoffMs = 500
        this.events.status('')
        this.events.connection('open')
        this.events.joined(message)
        break
      case 'final':
        this.events.transcript('final', message.source, message.text, message.start, message.end, message.n)
        break
      case 'partial':
        this.events.transcript('partial', message.source, message.text, message.start, message.end)
        break
      case 'answer_open':
        this.events.open(message.ask_id, message.at, message.question, message.asked_by)
        break
      case 'answer_delta':
        if (typeof message.text === 'string') this.events.delta(message.ask_id, message.stage ?? 'primary', message.text)
        break
      case 'answer_end':
        this.events.end(message.ask_id, message.reason ?? 'stop', message.quick_only === true)
        break
      case 'host':
        this.events.host(message.online)
        break
      case 'host_state':
        this.events.hostState(message.state ?? {})
        break
      case 'chat':
        if (message.message) this.events.chat(message.message)
        break
      case 'session_ended':
        this.finish(ENDINGS[message.reason] ?? 'The session has ended.')
        break
      case 'warning':
        // Both are about something this guest just pressed, so they are shown, not logged.
        this.events.notice(
          message.code === 'host_offline' || message.code === 'chat_too_fast' ? 'error' : 'warning',
          message.message,
        )
        break
      case 'error':
        // `too_slow` is followed by a close this window rejoins from; the rest are refusals.
        if (message.code === 'too_slow') break
        this.finish(capitalise(message.message))
        break
    }
  }
}

function capitalise(text: string): string {
  return text ? `${text.charAt(0).toUpperCase()}${text.slice(1)}.` : text
}
