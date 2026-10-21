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
  /** The profile the session was started with, as it was then. `id` is null once deleted. */
  profile: { id: string | null; title: string } | null
}

/** `GET /v1/sessions/:id`, as far as this client reads it. */
export interface SessionDetail {
  session: Omit<SessionRow, 'profile'> & {
    profile: { id: string | null; title: string; content: string } | null
  }
}

/** One stored final of a session's transcript. */
export interface TranscriptTurn {
  turn_no: number
  source: number
  /** "You" or "They", labelled by the server. */
  speaker: string
  text: string
  at: string
}

export interface TranscriptPage {
  turns: TranscriptTurn[]
  /** Pass back as `after` for the next page; null on the last one. */
  next_after_turn_no: number | null
}

/** A saved role prompt. `content` is what every ask of a session started with it carries. */
export interface Profile {
  id: string
  title: string
  content: string
  created_at: string
  updated_at: string
}

export interface ProfileInput {
  title: string
  content: string
}

export interface SessionsPage {
  sessions: SessionRow[]
  next_cursor: string | null
}

/** Everything this install remembers between launches. See `src/main/store.ts`. */
export interface ClientSettings {
  /** The profile last started with, selected again on the next launch. Empty for none. */
  profileId: string
  /** An Electron accelerator, registered globally while a session is running. */
  askShortcut: string
  /** The same, for asking about what is on screen: it sends a screenshot with the ask. */
  screenAskShortcut: string
  /**
   * Adds a screenshot to the session window's capture queue, which the next screen ask sends
   * in place of a fresh one: the parts of a long diagram, the files of a project.
   */
  screenCaptureShortcut: string
  captureMic: boolean
  captureSpeaker: boolean
  /** Dev only: replay these WAV files instead of opening capture devices. */
  wavMic: string
  wavSpeaker: string
  /** Dev only: delay the mic replay, so two test streams interleave rather than overlap. */
  wavMicDelayS: number
  /** Keep the session and caption windows out of screen sharing and recordings (the session toolbar's switch). */
  hideFromSharing: boolean
}

/** What the overlay needs to open its socket. Fetched once, by the session window. */
export interface SessionConfig {
  /** `ws(s)://host/v1/stream`, derived from `SERVER_URL` in `shared/server.ts`. */
  streamUrl: string
  /** Attributes the meeting to this account; see `Hello.token`. */
  token: string | null
  /** Minted once per session and re-sent on every reconnect, so the server resumes it. */
  sessionId: string
  /** The profile's content: the prompt every ask carries. */
  systemPrompt: string
  /** Named in the hello, so the server records which profile the meeting was started with. */
  profileId: string | null
  askShortcut: string
  screenAskShortcut: string
  screenCaptureShortcut: string
  language: string
  captureMic: boolean
  captureSpeaker: boolean
  wavMic: string
  wavSpeaker: string
  wavMicDelayS: number
}

/** The options `startSession` takes. Everything else comes from the stored settings. */
export interface StartSessionOptions {
  profileId: string
  /** The profile's content, as the user last saw it. */
  systemPrompt: string
}

/** An error from the server, carried across IPC with its `{code, message}` intact. */
export interface ApiErrorShape {
  status: number
  code: string
  message: string
  retryAfterS?: number
}

/** One transcript line, relayed from the session window to the caption window. */
export interface CaptionEvent {
  /** `final` is settled text; `partial` is the live caption of one utterance, replaced as it grows. */
  kind: 'final' | 'partial'
  source: number
  text: string
  /** Seconds into the stream: which utterance this is, so a final settles the right caption. */
  start: number
  end: number
}

/** A live caption: one utterance still being recognised. */
export interface LiveCaption {
  source: number
  start: number
  text: string
  /** When it was last updated (ms), so one that is never settled can expire. */
  at: number
}

/** What the caption window shows when it opens: the finals so far, and the live captions. */
export interface CaptionSnapshot {
  finals: { source: number; text: string }[]
  partials: LiveCaption[]
}
