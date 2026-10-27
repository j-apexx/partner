/**
 * One meeting: the WebSocket, the audio queue, and the asks. A port of the parts of
 * `client_cli/src/stream.py` that are not threads and terminals.
 *
 * Shape, and the three properties worth keeping from the Python client:
 *
 * * **both sources on one socket**, tagged by the header's source byte, because that is what
 *   lets the server correlate the two channels for echo suppression;
 * * **a bounded audio queue**, dropped oldest-first. Buffering a whole outage would both grow
 *   without limit and deliver minutes of stale meeting audio on reconnect, which is worse than
 *   a gap;
 * * **the capture outlives the socket.** A reconnect rebuilds the socket and re-sends the same
 *   `session_id`, so the server resumes the same meeting -- and with it the transcript the next
 *   ask is answered from.
 *
 * This runs in the renderer rather than the main process because this is where the audio is:
 * frames arrive from an `AudioWorklet` on the audio thread, and a trip through IPC per 20 ms
 * frame would add a hop to the one path where latency is the product.
 */

import {
  MAX_CHAT_CHARS,
  MAX_SCREEN_IMAGES,
  SAMPLE_INDEX_MODULUS,
  SAMPLE_RATE,
  encodeAudioFrame,
  parseServerMessage,
  type AnswerStage,
  type Ask,
  type ChatMessage,
  type GuestAction,
  type GuestInfo,
  type HostState,
  type Screen,
  type ServerMessage,
  type Source,
} from '@shared/protocol'
import { TranscriptBuffer } from '@shared/transcript'
import type { SessionConfig } from '@shared/types'

/** A second keypress inside this window is a fat finger, not a request to start over. */
const ASK_DEBOUNCE_MS = 750
/** Audio retained while disconnected (2 s at 20 ms frames, two sources), then dropped. */
const MAX_QUEUED_FRAMES = 200
/**
 * Bytes allowed to sit in the socket's own send buffer before we stop feeding it. A stalled
 * TCP connection would otherwise grow that buffer without limit -- the queue above only bounds
 * what we are holding, not what the socket is.
 */
const MAX_BUFFERED_BYTES = 256 * 1024
const RECONNECT_MAX_MS = 30_000

export type ConnectionState = 'connecting' | 'open' | 'closed'

export interface StreamEvents {
  /** The `ready` line, and what replaces it while reconnecting. */
  status(text: string): void
  notice(level: 'info' | 'warning' | 'error', text: string): void
  connection(state: ConnectionState): void
  delta(askId: string, stage: AnswerStage, text: string): void
  end(askId: string, reason: string, quickOnly: boolean): void
  /** A transcript line, for the caption window. */
  transcript(kind: 'final' | 'partial', source: number, text: string, start: number, end: number): void
  /** Whether other clients can join this session by its id, as of the last `ready`. */
  shareable?(shareable: boolean): void
  /** Who has joined this session. */
  guests?(guests: GuestInfo[]): void
  /** A guest pressed something: do it as if it were pressed here. */
  guestAction?(action: GuestAction): void
  /** A chat message on this shared session, this window's own included. */
  chat?(message: ChatMessage): void
  /** Every chat message the server kept, sent on connect: merge it with what is shown. */
  chatHistory?(messages: ChatMessage[]): void
}

export interface StreamOptions {
  /**
   * Takes the screenshot an ask is sent with, as a data URL, or null when it cannot. Without it
   * no screenshot is ever sent.
   */
  captureScreen?: () => Promise<string | null>
}

interface QueuedFrame {
  source: number
  index: number
  pcm: Int16Array
}

export class StreamSession {
  private socket: WebSocket | null = null
  private queue: QueuedFrame[] = []
  private dropped = 0
  private sampleIndex = new Map<number, number>()
  private transcript = new TranscriptBuffer()
  private serverOwnsTranscript = false
  /** Whether the server reads a screenshot with each ask (`ready.screen`). */
  private serverReadsScreen = false
  private askId: string | null = null
  private askedAt = 0
  private closing = false
  private backoffMs = 500
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null
  /** Whether this connection is shared (`ready.share`), and what its guests are shown. */
  private shared = false
  private hostState: HostState = {}

  constructor(
    private readonly config: SessionConfig,
    private readonly events: StreamEvents,
    private readonly options: StreamOptions = {},
  ) {}

  // ---------------------------------------------------------------- connection

  start(): void {
    this.closing = false
    this.connect()
  }

  private connect(): void {
    this.events.connection('connecting')
    let socket: WebSocket
    try {
      socket = new WebSocket(this.config.streamUrl)
    } catch (cause) {
      this.scheduleReconnect((cause as Error).message)
      return
    }
    this.socket = socket

    socket.onopen = () => {
      this.backoffMs = 500
      this.events.connection('open')
      // A half-streamed answer belonged to a socket that is gone; close it out rather than
      // leaving it frozen on screen. The transcript is deliberately kept -- surviving the
      // reconnect is the whole point of holding it here.
      this.finishPendingAsk('disconnected')
      socket.send(
        JSON.stringify({
          type: 'hello',
          session_id: this.config.sessionId,
          sample_rate: SAMPLE_RATE,
          sources: this.sources(),
          language: this.config.language,
          t0_epoch_ms: Date.now(),
          client: 'client-desktop/0.1.0',
          ...(this.config.token ? { token: this.config.token } : {}),
          // Only with a token: a profile is one account's, and means nothing anonymously.
          ...(this.config.token && this.config.profileId ? { profile_id: this.config.profileId } : {}),
          // Likewise; and the server ignores it unless the account's plan has prompt sets.
          ...(this.config.token && this.config.promptSetId ? { prompt_set_id: this.config.promptSetId } : {}),
          // Lets other signed-in clients join this session by its id, and have this window do
          // what they press. Only with a token: a guest is shown whose session it joined.
          ...(this.config.token ? { share: true } : {}),
        }),
      )
      this.drain()
    }

    socket.onmessage = (event) => {
      if (typeof event.data !== 'string') return
      const message = parseServerMessage(event.data)
      if (message) this.handle(message)
    }

    socket.onerror = () => {
      // `onclose` always follows, and carries the only information worth reporting. Reporting
      // both would show every reconnect twice.
    }

    socket.onclose = (event) => {
      this.socket = null
      this.events.connection('closed')
      this.finishPendingAsk('disconnected')
      if (this.closing) return
      // 1008 is the server refusing the hello -- a dead token, which reconnecting cannot fix.
      // The error frame it sent first has already been shown.
      if (event.code === 1008) {
        this.events.notice('error', 'the server refused this session; sign in again')
        return
      }
      this.scheduleReconnect(event.reason || `connection closed (${event.code})`)
    }
  }

  private scheduleReconnect(why: string): void {
    if (this.closing) return
    const wait = this.backoffMs + Math.random() * 300
    this.events.status(`${why}; reconnecting in ${(wait / 1000).toFixed(1)}s`)
    this.backoffMs = Math.min(this.backoffMs * 2, RECONNECT_MAX_MS)
    this.reconnectTimer = setTimeout(() => this.connect(), wait)
  }

  private sources(): number[] {
    const sources: number[] = []
    if (this.config.captureMic || this.config.wavMic) sources.push(0)
    if (this.config.captureSpeaker || this.config.wavSpeaker) sources.push(1)
    return sources.length ? sources : [0]
  }

  // ---------------------------------------------------------------- audio

  /**
   * Queue one frame of 16 kHz mono int16. Called from the capture pipeline, per 20 ms.
   *
   * `at` is the frame's position on the audio clock both sources share (see `worklet.ts`), and
   * is sent as its sample index. Without one, each source counts its own samples from 0.
   */
  pushAudio(source: Source, pcm: Int16Array, at?: number): void {
    const index = at !== undefined ? at % SAMPLE_INDEX_MODULUS : (this.sampleIndex.get(source) ?? 0)
    this.sampleIndex.set(source, (index + pcm.length) % SAMPLE_INDEX_MODULUS)
    if (this.queue.length >= MAX_QUEUED_FRAMES) {
      this.queue.shift()
      this.dropped += 1
    }
    this.queue.push({ source, index, pcm })
    this.drain()
  }

  /**
   * A capture device was reopened. Told to the server so it starts a fresh utterance rather
   * than joining audio from two devices. Frames stamped from the audio clock carry on from
   * where the clock is; only the fallback per-source count restarts at 0.
   */
  noteSourceRestart(source: Source, reason = 'device reopened'): void {
    this.sampleIndex.set(source, 0)
    this.sendJson({ type: 'source_restart', source, reason })
  }

  private drain(): void {
    const socket = this.socket
    if (!socket || socket.readyState !== WebSocket.OPEN) return
    while (this.queue.length) {
      if (socket.bufferedAmount > MAX_BUFFERED_BYTES) return
      const frame = this.queue.shift()
      if (!frame) return
      socket.send(encodeAudioFrame(frame.source, frame.index, frame.pcm))
    }
  }

  /** Frames thrown away so far, for the status line: a gap the user should know about. */
  get droppedFrames(): number {
    return this.dropped
  }

  // ---------------------------------------------------------------- asks

  /**
   * "What should I say?" -- returns the `ask_id` the answer will arrive under, or null when
   * there was nothing to ask about or the press was a double-tap.
   *
   * `question` is what the candidate typed, sent in place of "What should I say?". It needs no
   * transcript: it says what to answer by itself.
   *
   * `fromScreen` is the screen-ask key: a screenshot goes with the ask and the server writes
   * the answer with its screen-answer model. Other asks send no screenshot at all.
   *
   * `screens` is the capture queue: screenshots taken one by one before asking, sent in that
   * order in place of a fresh one, and read together. Empty means take one now. Only a screen
   * ask sends them, and only to a server that reads screens (`readsScreen`).
   */
  ask(
    question?: string,
    fromScreen = false,
    screens: readonly string[] = [],
    /** The guest this ask is for, on a shared session: its guests are shown who asked. */
    askedBy?: string,
  ): string | null {
    const typed = question?.trim() ?? ''
    const now = performance.now()
    if (now - this.askedAt < ASK_DEBOUNCE_MS) return null
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) {
      this.events.notice('error', 'not connected to the server')
      return null
    }
    const transcript = this.transcript.render()
    if (!transcript && !typed) {
      this.events.notice('warning', 'nothing has been transcribed yet')
      return null
    }
    this.askedAt = now
    const askId = crypto.randomUUID().replace(/-/g, '').slice(0, 12)
    this.askId = askId
    const readsScreen = fromScreen && this.serverReadsScreen
    const queued = readsScreen ? screens.slice(0, MAX_SCREEN_IMAGES) : []
    const capture = readsScreen && !queued.length ? this.options.captureScreen : undefined
    if (fromScreen && !queued.length && !capture) {
      this.events.notice('warning', 'the server is not reading screens; answering without it')
    }
    const message: Ask = {
      type: 'ask',
      ask_id: askId,
      system_prompt: this.config.systemPrompt,
      ...(typed ? { question: typed } : {}),
      // Omitted when the server has its own: it saves twelve kilobytes per keypress, and more
      // importantly the answer is then written from the transcript that survived the last
      // reconnect rather than from this one.
      ...(this.serverOwnsTranscript ? {} : { transcript }),
      // Sent for every screen ask, even one with no screenshot to follow: it is also what picks
      // the model the server answers with.
      ...(fromScreen ? { screen: true } : {}),
      ...(queued.length > 1 ? { screen_count: queued.length } : {}),
      ...(askedBy ? { asked_by: askedBy } : {}),
    }
    this.sendJson(message)
    // Already taken, so sent at once -- still after the ask, so the pre-answer is not held up.
    if (queued.length) this.sendJson(screenMessage(askId, queued))
    else if (capture) this.sendScreen(askId, capture)
    return askId
  }

  /** Whether a screen ask sends screenshots (`ready.screen`): queued ones are only used then. */
  get readsScreen(): boolean {
    return this.serverReadsScreen
  }

  /**
   * Take the screenshot and send it after the ask. Never awaited by `ask`: the ask is already on
   * the wire, so the pre-answer starts while this is being taken and uploaded, and only the full
   * answer waits for it on the server.
   */
  private sendScreen(askId: string, capture: () => Promise<string | null>): void {
    capture()
      .catch(() => null)
      .then((image) => {
        // A newer ask, or one that has already ended, has no use for it.
        if (this.askId !== askId) return
        this.sendJson(screenMessage(askId, image ? [image] : []))
      })
  }

  /**
   * What this session's guests are shown of this window: the answers' text size and the capture
   * queue. Kept, and sent again on every reconnect, since the server forgets nothing else of it.
   */
  shareState(state: HostState): void {
    this.hostState = { ...state }
    if (this.shared) this.sendJson({ type: 'share_state', state: this.hostState })
  }

  /**
   * Send a chat message to this session's guests. False when it could not be sent: the session
   * is not shared, or the socket is down. It is shown when the server sends it back.
   */
  chat(text: string): boolean {
    const typed = text.trim()
    if (!typed) return false
    const socket = this.socket
    if (!this.shared || !socket || socket.readyState !== WebSocket.OPEN) {
      this.events.notice('error', 'not connected to the server; the message was not sent')
      return false
    }
    this.sendJson({ type: 'chat', text: typed.slice(0, MAX_CHAT_CHARS) })
    return true
  }

  /** Flush the in-flight utterance, say goodbye, and let the server close the socket. */
  async end(): Promise<void> {
    this.closing = true
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer)
    const socket = this.socket
    if (socket && socket.readyState === WebSocket.OPEN) {
      this.drain()
      this.sendJson({ type: 'flush' })
      this.sendJson({ type: 'bye' })
      // A moment for the two control frames to leave, then close regardless: the user has
      // asked to stop, and the queued finals are no longer theirs to wait for.
      await new Promise((resolve) => setTimeout(resolve, 150))
    }
    socket?.close()
    this.socket = null
    this.queue = []
  }

  private sendJson(message: unknown): void {
    const socket = this.socket
    if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message))
  }

  private finishPendingAsk(reason: string): void {
    if (this.askId === null) return
    const askId = this.askId
    this.askId = null
    this.events.end(askId, reason, false)
  }

  // ---------------------------------------------------------------- inbound

  private handle(message: ServerMessage): void {
    switch (message.type) {
      case 'ready': {
        this.serverOwnsTranscript = message.transcript_owner === 'server'
        this.serverReadsScreen = Boolean(message.screen)
        this.shared = message.share === true
        this.events.shareable?.(this.shared)
        if (this.shared) this.sendJson({ type: 'share_state', state: this.hostState })
        // Cleared rather than set: the session window's header already says "Live".
        this.events.status('')
        // The server's setup is for debugging, not for the session window.
        console.info(
          `connected: ${message.model} on ${message.device} (${message.compute_type})` +
            `, language=${message.language ?? 'auto'}` +
            `, captions=${message.captions ?? 'off'}` +
            `, answers=${message.answers ?? 'off'}` +
            `, quick=${message.answers_quick ?? 'off'}` +
            `, screen=${message.screen ?? 'off'}` +
            `, transcript=${this.serverOwnsTranscript ? 'server' : 'client'}`,
        )
        if (!message.answers) {
          // Worth saying now rather than at the moment it was needed: the hotkey is dead
          // until somebody configures a provider key on the server.
          this.events.notice(
            'warning',
            'this server has no answer engine configured, so asking will fail. Add a provider ' +
              'key on the dashboard settings page.',
          )
        }
        break
      }
      case 'loading':
        this.events.status(message.message)
        break
      case 'final':
        // Kept as the fallback transcript an ask carries when the server has none of its own,
        // and the answer to "has anything been said yet?". Shown only in the caption window.
        this.transcript.addFinal(message.source, message.text)
        this.events.transcript('final', message.source, message.text, message.start, message.end)
        break
      case 'partial':
        this.transcript.notePartial(message.source, message.text)
        this.events.transcript('partial', message.source, message.text, message.start, message.end)
        break
      case 'answer_start':
        // Already opened locally on the keypress, so there is nothing to do here.
        break
      case 'answer_delta':
        // Filtered by ask_id: a superseded answer's deltas can still be in flight, and
        // appending them to the new one would interleave two answers.
        if (message.ask_id === this.askId && typeof message.text === 'string') {
          this.events.delta(message.ask_id, message.stage ?? 'primary', message.text)
        }
        break
      case 'answer_end':
        if (message.ask_id === this.askId) {
          this.askId = null
          this.events.end(message.ask_id, message.reason ?? 'stop', message.quick_only === true)
        }
        break
      case 'warning':
        // `overload` (the transcriber fell behind and dropped an utterance) is for whoever runs
        // the server -- it is logged and recorded there. Nothing in this window can act on it.
        if (message.code === 'overload') break
        this.events.notice('warning', message.message)
        break
      case 'error':
        this.events.notice('error', message.message)
        break
      case 'guests':
        if (Array.isArray(message.guests)) this.events.guests?.(message.guests)
        break
      case 'guest_action':
        this.events.guestAction?.(message)
        break
      case 'chat':
        if (message.message) this.events.chat?.(message.message)
        break
      case 'chat_history':
        if (Array.isArray(message.messages)) this.events.chatHistory?.(message.messages)
        break
    }
  }
}

/** The `screen` message for these screenshots: `image` for one, `images` for several. */
function screenMessage(askId: string, images: readonly string[]): Screen {
  if (images.length > 1) return { type: 'screen', ask_id: askId, images: [...images] }
  return { type: 'screen', ask_id: askId, ...(images.length ? { image: images[0] } : {}) }
}
