/**
 * The IPC contract between the main process and the renderer, and the shapes the server
 * returns. One file, because both ends have to agree and a disagreement is a runtime error in
 * the one place that has no stack trace worth reading.
 */

/** As `POST /v1/auth/login` and `/signup` return it. */
export interface Account {
  id: string
  email: string
  name: string
  role: 'admin' | 'user'
}

/** What `/healthz` says, as far as this client cares. Read before sign-in, so unauthenticated. */
export interface Health {
  status: 'ok' | 'loading'
  model: string | null
  captions: string | null
  answers: string | null
  answers_quick: string | null
  /** Whether `POST /v1/auth/signup` works on this server; the sign-up tab is hidden if not. */
  signup: boolean
  database: string | null
  transcript_store: string | null
}

/** One row of `GET /v1/sessions` -- a meeting, across however many reconnects it took. */
export interface SessionRow {
  id: string
  client_session_id: string
  user: { id: string; email: string } | null
  started_at: string
  ended_at: string | null
  live: boolean
  turn_count: number
  connections: number
  asks: number
}

export interface SessionsPage {
  sessions: SessionRow[]
  next_cursor: string | null
}

/** Everything this install remembers between launches. See `src/main/store.ts`. */
export interface ClientSettings {
  /** The API origin, e.g. `http://127.0.0.1:8000`. The WebSocket URL is derived from it. */
  serverUrl: string
  /** Sent with every ask of the next session. Seeded from `DEFAULT_SYSTEM_PROMPT`. */
  systemPrompt: string
  /** An Electron accelerator, registered globally while a session is running. */
  askShortcut: string
  captureMic: boolean
  captureSpeaker: boolean
  /** Dev only: replay these WAV files instead of opening capture devices. */
  wavMic: string
  wavSpeaker: string
  /** Dev only: delay the mic replay, so two test streams interleave rather than overlap. */
  wavMicDelayS: number
}

/** What the overlay needs to open its socket. Fetched once, by the session window. */
export interface SessionConfig {
  /** `ws(s)://host/v1/stream`, derived from `serverUrl`. */
  streamUrl: string
  /** Attributes the meeting to this account; see `Hello.token`. */
  token: string | null
  /** Minted once per session and re-sent on every reconnect, so the server resumes it. */
  sessionId: string
  systemPrompt: string
  askShortcut: string
  language: string
  captureMic: boolean
  captureSpeaker: boolean
  wavMic: string
  wavSpeaker: string
  wavMicDelayS: number
}

/** The options `startSession` takes. Everything else comes from the stored settings. */
export interface StartSessionOptions {
  systemPrompt: string
}

/** An error from the server, carried across IPC with its `{code, message}` intact. */
export interface ApiErrorShape {
  status: number
  code: string
  message: string
  retryAfterS?: number
}
