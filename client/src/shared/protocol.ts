/**
 * The wire protocol, in TypeScript.
 *
 * `protocol/` is an installed Python package precisely so the two Python sides cannot drift; a
 * third language cannot import it, so this is the one place in the repository where the frame
 * header exists twice. It is kept honest by `protocol.test.ts`, which asserts the exact bytes
 * against the values `protocol/tests/test_frames.py` pins -- so a change to the header fails
 * here as well as there.
 *
 * Everything on the wire is 16 kHz mono signed 16-bit little-endian PCM, one 8-byte header per
 * frame, with the source in it: both capture sources travel over a *single* socket, which is
 * what lets the server correlate them for echo suppression.
 */

/** 16 kHz mono int16 -- mirrors `meeting_protocol.frames`. */
export const SAMPLE_RATE = 16000
export const BYTES_PER_SAMPLE = 2

/** The local user, rendered "You:" by the server's labels. */
export const SOURCE_MIC = 0
/** System output / speaker loopback -- the other participants, "They:". */
export const SOURCE_SPEAKER = 1

export type Source = typeof SOURCE_MIC | typeof SOURCE_SPEAKER

export const SOURCE_LABELS: Record<number, string> = { [SOURCE_MIC]: 'You', [SOURCE_SPEAKER]: 'They' }
export const SOURCE_NAMES: Record<number, string> = { [SOURCE_MIC]: 'mic', [SOURCE_SPEAKER]: 'speaker' }

export const PROTOCOL_VERSION = 1
export const HEADER_SIZE = 8
/** `sample_index` is a uint32: it wraps after ~74.5 hours of audio per source. */
export const SAMPLE_INDEX_MODULUS = 2 ** 32

export function label(source: number): string {
  return SOURCE_LABELS[source] ?? `src${source}`
}

/**
 * `<version:u8><source:u8><reserved:u16><sample_index:u32>` little-endian, then the PCM.
 *
 * Returns a fresh buffer rather than writing into the caller's: the worklet transfers its
 * frames across a message port, so the PCM arrives as a buffer we do not own a second copy of.
 */
export function encodeAudioFrame(source: number, sampleIndex: number, pcm: Int16Array): ArrayBuffer {
  if (!(source in SOURCE_LABELS)) throw new Error(`unknown source ${source}`)
  const frame = new ArrayBuffer(HEADER_SIZE + pcm.byteLength)
  const view = new DataView(frame)
  view.setUint8(0, PROTOCOL_VERSION)
  view.setUint8(1, source)
  view.setUint16(2, 0, true)
  // `>>> 0` is the modulus: callers keep a monotonically growing counter, exactly as the
  // Python client does, and the header is the only place it wraps.
  view.setUint32(4, sampleIndex % SAMPLE_INDEX_MODULUS >>> 0, true)
  new Int16Array(frame, HEADER_SIZE).set(pcm)
  return frame
}

/** Byte length of an `ms`-long frame of wire audio. */
export function frameBytes(ms: number): number {
  return Math.round((ms * SAMPLE_RATE) / 1000) * BYTES_PER_SAMPLE
}

// ---------------------------------------------------------------- messages
//
// The JSON half of the protocol, as the client needs it: everything it sends, and everything it
// reads. Mirrors `protocol/meeting_protocol/messages.py`, which documents the semantics -- in
// particular why `transcript` on an ask is optional, and why `answer_end` arrives exactly once.

export interface Hello {
  type: 'hello'
  session_id: string
  sample_rate: number
  sources: number[]
  language?: string | null
  t0_epoch_ms?: number
  client?: string
  /** A bearer token, which attributes the meeting to the signed-in account. */
  token?: string
  /** One of that account's profiles; the meeting records a copy of it. */
  profile_id?: string
  /** One of that account's prompt sets: answers use its prompts. Pro and Max only. */
  prompt_set_id?: string
  /** Let other signed-in clients join this session by its id. Needs a token. */
  share?: boolean
}

export interface Ask {
  type: 'ask'
  ask_id: string
  system_prompt: string
  /** Only sent when the server does not own the transcript; see `Ready.transcript_owner`. */
  transcript?: string
  /** What the candidate typed, in place of "What should I say?". */
  question?: string
  /**
   * A screen ask: written with the server's screen-answer model, and followed by a `screen`
   * message with a screenshot when `Ready.screen` is set. See `Ready.screen`.
   */
  screen?: boolean
  /**
   * How many screenshots the `screen` message will carry, when more than one: the server waits
   * longer for a bigger upload, and gives the vision model longer to read it.
   */
  screen_count?: number
  /** On a shared session: the id of the guest this ask was made for, so its guests see who asked. */
  asked_by?: string
}

/** Most screenshots one screen ask may carry: the size of the session window's capture queue. */
export const MAX_SCREEN_IMAGES = 8

/**
 * The screenshot for an ask that said one was coming. Sent after the ask, so taking it never
 * delays the pre-answer. No `image` means none could be taken, and the server stops waiting.
 */
export interface Screen {
  type: 'screen'
  ask_id: string
  /** A base64 JPEG or PNG data URL. */
  image?: string
  /**
   * Several, in the order they were taken: the capture queue, read together as one -- a long
   * diagram scrolled through, the files of a project. One screenshot goes as `image`.
   */
  images?: string[]
}

/** A shared session's host display state, shown to its guests as it is. */
export interface HostState {
  font_size?: number
  captures?: number
  /** Whether the host's session, caption and chat windows are kept out of screen sharing. */
  hidden_from_sharing?: boolean
}

export type ClientMessage =
  | Hello
  | Ask
  | Screen
  | { type: 'share_state'; state: HostState }
  /** A chat message to everyone in a shared session; shown when the server sends it back. */
  | { type: 'chat'; text: string }
  | { type: 'flush'; source?: number | null }
  | { type: 'source_restart'; source: number; reason?: string }
  | { type: 'bye' }

/** Which of an answer's two stages some text belongs to. Absent means `primary`. */
export type AnswerStage = 'quick' | 'primary'

export interface Ready {
  type: 'ready'
  session_id: string
  model: string
  device: string
  compute_type: string
  language: string | null
  partials: boolean
  captions?: string | null
  answers?: string | null
  answers_quick?: string | null
  /** The screen-analysis engine, or null: then no screenshot is sent with an ask. */
  screen?: string | null
  transcript_owner?: 'server' | 'client'
  /** True when other clients can join this session by its id (`Hello.share`). */
  share?: boolean
}

export interface Transcript {
  type: 'partial' | 'final'
  source: number
  text: string
  start: number
  end: number
  seq?: number
  reason?: string
  committed?: string
}

export type ServerMessage =
  | Ready
  | Transcript
  | { type: 'loading'; message: string }
  | { type: 'answer_start'; ask_id: string; model?: string; stage?: AnswerStage; quick_model?: string | null }
  | { type: 'answer_delta'; ask_id: string; text: string; stage?: AnswerStage }
  | { type: 'answer_end'; ask_id: string; reason: string; quick_only?: boolean }
  | { type: 'warning'; code: string; message: string; source?: number | null }
  | { type: 'error'; code: string; message: string }
  | Guests
  | GuestAction
  | { type: 'chat'; message: ChatMessage }
  /** Every chat message kept, oldest first, sent when the host connects: merge it by id. */
  | { type: 'chat_history'; messages: ChatMessage[] }

// ---------------------------------------------------------------- shared sessions
//
// A host shares its session (`Hello.share`); a guest joins it on `/v1/join` with the session id,
// sees a copy of the host's captions and answers, and has the host do what it presses. See
// `server/src/rooms.py`.

export interface GuestInfo {
  id: string
  name: string
}

/** The longest chat message the server keeps: `MAX_CHAT_CHARS` in `meeting_protocol`. */
export const MAX_CHAT_CHARS = 1000

/** The sender id of the host's chat messages. A guest's is its `GuestInfo.id`. */
export const HOST_SENDER_ID = 'host'

/**
 * One chat message on a shared session. The server sends each to everyone, its sender included,
 * so every window lists the same messages in the same order.
 */
export interface ChatMessage {
  /** Unique within the session: a message sent twice is shown once. */
  id: string
  /** Epoch milliseconds. */
  at: number
  from: GuestInfo
  text: string
  /** True when the host sent it. */
  host?: boolean
}

/** To the host: who has joined. Sent whenever that changes. */
export interface Guests {
  type: 'guests'
  guests: GuestInfo[]
}

/** What a guest can have its host do. */
export type GuestActionName =
  | 'ask'
  | 'ask_screen'
  | 'capture'
  | 'clear_captures'
  | 'font_larger'
  | 'font_smaller'
  | 'hide_from_sharing'

/** To the host: a guest pressed something. Done as if it were pressed here. */
export interface GuestAction {
  type: 'guest_action'
  action: GuestActionName
  guest: GuestInfo
  question?: string
  /** For `hide_from_sharing`: the value to set, not a toggle. */
  hidden?: boolean
}

/** A guest's first frame. */
export interface Join {
  type: 'join'
  session_id: string
  token: string
  client?: string
}

export type GuestClientMessage =
  | Join
  | { type: 'action'; action: GuestActionName; question?: string; hidden?: boolean }
  | { type: 'chat'; text: string }
  | { type: 'bye' }

/** One answer as a guest is shown it, so far. */
export interface SharedAnswer {
  ask_id: string
  /** Epoch milliseconds. */
  at: number
  screen: boolean
  question?: string
  asked_by?: GuestInfo
  blocks: { stage: AnswerStage; text: string }[]
  status: 'thinking' | 'streaming' | 'done'
  reason?: string
  quick_only?: boolean
}

/** A final as a guest gets it: `n` counts the session's finals, so a rejoin adds only new ones. */
export interface SharedFinal extends Transcript {
  type: 'final'
  n: number
}

/** A guest's first message: the session so far. */
export interface Joined {
  type: 'joined'
  session_id: string
  you: GuestInfo
  host: { name: string; online: boolean }
  state: HostState
  finals: SharedFinal[]
  partials: Transcript[]
  /** Newest first. */
  answers: SharedAnswer[]
  /** Oldest first. Absent from an older server. */
  chat?: ChatMessage[]
}

export type GuestServerMessage =
  | Joined
  | SharedFinal
  | (Transcript & { type: 'partial' })
  | {
      type: 'answer_open'
      ask_id: string
      at: number
      screen: boolean
      question?: string
      asked_by?: GuestInfo
    }
  | { type: 'answer_delta'; ask_id: string; text: string; stage?: AnswerStage }
  | { type: 'answer_end'; ask_id: string; reason: string; quick_only?: boolean }
  | { type: 'host'; online: boolean }
  | { type: 'host_state'; state: HostState }
  | { type: 'chat'; message: ChatMessage }
  /** The host ended it (`ended`), never came back (`host_gone`), or the server is stopping. */
  | { type: 'session_ended'; reason: string }
  | { type: 'warning'; code: string; message: string }
  | { type: 'error'; code: string; message: string }

/** A defensive parse: a malformed frame must cost one line, never the receive loop. */
export function parseServerMessage<T extends { type: string } = ServerMessage>(raw: string): T | null {
  try {
    const value = JSON.parse(raw)
    if (value && typeof value === 'object' && typeof value.type === 'string') {
      return value as T
    }
  } catch {
    // Not JSON at all. Ignored, like the Python client ignores it.
  }
  return null
}

// ---------------------------------------------------------------- the Interview Coach
//
// `WS /v1/coach/stream`: one run's events, the stored ones first (from `after_seq`), then live.
// Mirrors `CoachHello` ... `CoachServerMessage` in `protocol/meeting_protocol/messages.py`.

export interface CoachHello {
  type: 'hello'
  token: string
  run_id: string
  /** The last stored event this client has; the server sends the ones after it. 0 for all. */
  after_seq?: number
}

export interface CoachReady {
  type: 'ready'
  run_id: string
  /** A task is working on the run now. False for a finished or interrupted one. */
  active: boolean
  status: string
}

/**
 * One thing a run did. `seq` orders the stored ones and is null for live-only events (streaming
 * answer text, progress), which are never replayed.
 */
export interface CoachEventFrame {
  type: 'event'
  seq: number | null
  kind: string
  payload: Record<string, unknown>
  at: string
}

/** A command the run could not take, and why. The socket stays open. */
export interface CoachProblem {
  type: 'problem'
  command?: string
  message: string
}

/** What the user can tell a run, over the socket. */
export type CoachCommand =
  | {
      type: 'confirm_exchanges'
      /** The questions as edited; absent to confirm them as they are. */
      exchanges?: {
        question_turns: number[]
        answer_turns: number[]
        reaction_turn: number | null
        kind?: string
        topic?: string
        question?: string
      }[]
    }
  | { type: 'review_done' }
  | { type: 'override'; idx: number; overall?: number; note?: string }
  | { type: 'note'; text: string }
  | { type: 'pause' }
  | { type: 'resume' }
  | { type: 'cancel' }
  /** Rewrite & verify one round, learning from these questions (by number); the rest are held
   * out. Absent means every question. */
  | { type: 'new_round'; selected?: number[] }
  /** Verify the user's edit of a finished round, as a round of its own. */
  | { type: 'edit_round'; round: number; answer_contract?: string; quick_contract?: string }
  | {
      type: 'approve'
      /** Apply this round's changed prompts, and finish the run. */
      round: number
      /** Apply it although a prompt in it did not pass verification. */
      unverified?: boolean
      /** Apply over edits made to the set since the run started. */
      force?: boolean
    }
  /** Finish the run without changing the prompt set. */
  | { type: 'reject' }

export type CoachServerMessage =
  | CoachReady
  | CoachEventFrame
  | CoachProblem
  /** The hello was refused; the socket closes with 1008 after it. */
  | { type: 'error'; code: string; message?: string }
