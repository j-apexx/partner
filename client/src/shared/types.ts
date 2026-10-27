/**
 * The IPC contract between the main process and the renderer, and the shapes the server
 * returns. One file, because both ends have to agree and a disagreement is a runtime error in
 * the one place that has no stack trace worth reading.
 */

import type { Hotkeys } from './hotkeys'
import type { ChatMessage } from './protocol'

/** An account's plan. Set by an administrator; see `server/src/routes/fields.py:Plan`. */
export type Plan = 'free' | 'pro' | 'max'

/** As `POST /v1/auth/login`, `/signup` and `/me` return it. */
export interface Account {
  id: string
  email: string
  name: string
  role: 'admin' | 'user'
  /** Absent only from a sign-in stored by an older build; the dashboard re-reads it. */
  plan?: Plan
}

/** Whether a plan lets the account keep its own prompt sets: Pro and Max. */
export function hasPromptSets(account: Account): boolean {
  return account.plan === 'pro' || account.plan === 'max'
}

/**
 * A Pro or Max user's own output prompts, under a tag name (`/v1/prompt-sets`). A session
 * started with one is answered under these instead of the server's.
 */
export interface PromptSet {
  id: string
  tag: string
  /** Replaces the server's prompt for the full answer. */
  answer_contract: string
  /** Replaces the server's prompt for the quick pre-answer. */
  quick_contract: string
  created_at: string
  updated_at: string
}

export type PromptSetInput = Pick<PromptSet, 'tag' | 'answer_contract' | 'quick_contract'>

/**
 * What signing up gave: signed in, or -- when the server wants an admin to approve new
 * accounts -- an account that cannot sign in yet, and no session.
 */
export interface SignUpResult {
  user: Account
  approvalRequired: boolean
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
  /** Whether a new account waits for an admin's approval before it can sign in. */
  signup_approval?: boolean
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
  /** The prompt set last started with (Pro and Max). Empty for the server's prompts. */
  promptSetId: string
  /**
   * The session's hotkeys, one Electron accelerator per action, registered globally while a
   * session runs. Empty means none. Set on the settings page; see `shared/hotkeys.ts`.
   */
  hotkeys: Hotkeys
  captureMic: boolean
  captureSpeaker: boolean
  /** Dev only: replay these WAV files instead of opening capture devices. */
  wavMic: string
  wavSpeaker: string
  /** Dev only: delay the mic replay, so two test streams interleave rather than overlap. */
  wavMicDelayS: number
  /** Keep the session, caption and chat windows out of screen sharing and recordings (the session toolbar's switch). */
  hideFromSharing: boolean
}

/** What the overlay needs to open its socket. Fetched once, by the session window. */
export interface SessionConfig {
  /**
   * `host` streams this machine's meeting and answers it; `guest` has joined somebody else's
   * session by its id, and shows it (see `shared/share.ts`).
   */
  role: 'host' | 'guest'
  /** `ws(s)://host/v1/stream`, derived from `SERVER_URL` in `shared/server.ts`. */
  streamUrl: string
  /** `ws(s)://host/v1/join`, where a guest's window connects instead. */
  joinUrl: string
  /** A guest's: whose session it joined, as the server named them when it looked. */
  hostName: string | null
  /** Attributes the meeting to this account; see `Hello.token`. */
  token: string | null
  /** Minted once per session and re-sent on every reconnect, so the server resumes it. */
  sessionId: string
  /** The profile's content: the prompt every ask carries. */
  systemPrompt: string
  /** Named in the hello, so the server records which profile the meeting was started with. */
  profileId: string | null
  /** Named in the hello: the server answers under this prompt set's prompts. Null for its own. */
  promptSetId: string | null
  hotkeys: Hotkeys
  language: string
  captureMic: boolean
  captureSpeaker: boolean
  wavMic: string
  wavSpeaker: string
  wavMicDelayS: number
}

/** `GET /v1/rooms/:session_id`: a live session that can be joined. */
export interface RoomInfo {
  session_id: string
  host: { name: string; online: boolean }
  guests: number
}

/** The options `startSession` takes. Everything else comes from the stored settings. */
export interface StartSessionOptions {
  profileId: string
  /** The profile's content, as the user last saw it. */
  systemPrompt: string
  /** One of the account's prompt sets (Pro and Max), or null for the server's prompts. */
  promptSetId: string | null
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

/**
 * Who is chatting, from the session window (which owns the socket) to the chat window: whose
 * messages are "you", whose session it is, how many have joined, and whether a message can be
 * sent right now.
 */
export interface ChatContext {
  role: 'host' | 'guest' | null
  /** This guest's id; null on the host. */
  me: string | null
  /** The host's name, on a guest. */
  hostName: string | null
  /** How many guests have joined, on the host. */
  guests: number
  /** Connected, and the session is shared and not over. */
  canSend: boolean
}

/** What the chat window shows: the messages so far, oldest first, and who is chatting. */
export interface ChatSnapshot extends ChatContext {
  messages: ChatMessage[]
}
