/**
 * One coach run's event stream: `WS /v1/coach/stream`.
 *
 * The server sends the stored events after `after_seq`, then live ones. On a drop this
 * reconnects with the last stored event it handed on, so nothing is missed and nothing is
 * handed on twice -- which is what lets the view fold events without re-reading the run.
 * Commands do not go this way; they go over IPC (`window.ms.coach.command`), where a refusal
 * comes back as an error the page can show.
 */

import { parseServerMessage, type CoachEventFrame, type CoachServerMessage } from '@shared/protocol'

const RECONNECT_MAX_MS = 15_000

/** Why the server closed the socket, by its code, in words. */
const REFUSALS: Record<string, string> = {
  not_authenticated: 'Your sign-in has expired. Sign in again to watch this run.',
  plan_required: 'The Interview Coach is part of the Max plan.',
  unknown_run: 'That run does not exist, or is not yours.',
}

export interface CoachSocketEvents {
  ready(active: boolean, status: string): void
  event(frame: CoachEventFrame): void
  connection(state: 'connecting' | 'open' | 'closed'): void
  /** The server refused the socket (a dead token, a run that is not yours): do not retry. */
  refused(message: string): void
}

export class CoachSocket {
  private socket: WebSocket | null = null
  private lastSeq: number
  private stopped = false
  private backoffMs = 500
  private timer: ReturnType<typeof setTimeout> | null = null

  constructor(
    private readonly url: string,
    private readonly token: string,
    private readonly runId: string,
    private readonly events: CoachSocketEvents,
    afterSeq = 0,
  ) {
    this.lastSeq = afterSeq
  }

  start(): void {
    this.stopped = false
    this.connect()
  }

  stop(): void {
    this.stopped = true
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
    this.socket?.close()
    this.socket = null
  }

  private connect(): void {
    if (this.stopped) return
    this.events.connection('connecting')
    const socket = new WebSocket(this.url)
    this.socket = socket
    socket.onopen = () => {
      socket.send(JSON.stringify({ type: 'hello', token: this.token, run_id: this.runId, after_seq: this.lastSeq }))
    }
    socket.onmessage = (message) => {
      const frame = parseServerMessage<CoachServerMessage>(String(message.data))
      if (!frame) return
      if (frame.type === 'ready') {
        this.backoffMs = 500
        this.events.connection('open')
        this.events.ready(frame.active, frame.status)
      } else if (frame.type === 'event') {
        if (frame.seq !== null) {
          if (frame.seq <= this.lastSeq) return
          this.lastSeq = frame.seq
        }
        this.events.event(frame)
      } else if (frame.type === 'error') {
        this.stopped = true
        this.events.refused(REFUSALS[frame.code] ?? frame.message ?? frame.code)
      }
      // `problem` answers a command sent over the socket; this client sends none.
    }
    socket.onclose = (event) => {
      if (this.socket === socket) this.socket = null
      this.events.connection('closed')
      if (this.stopped) return
      // 1008: the server refused the hello. Reconnecting will not change its mind.
      if (event.code === 1008) {
        this.stopped = true
        this.events.refused(event.reason || 'the server refused the connection')
        return
      }
      const wait = this.backoffMs + Math.random() * 250
      this.backoffMs = Math.min(this.backoffMs * 2, RECONNECT_MAX_MS)
      this.timer = setTimeout(() => this.connect(), wait)
    }
  }
}
