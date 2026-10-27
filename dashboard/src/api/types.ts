/**
 * The server's JSON, as TypeScript.
 *
 * Hand-written against `server/src/routes/*.py` rather than generated from the OpenAPI schema:
 * the routes answer with plain dicts (so the schema says `object`), and a generator pointed at
 * them would produce less than this. Every field below exists in exactly one place on the
 * server, named in the comment.
 */

/** The plans an account can be on, cheapest first. `routes/fields.py:Plan`. */
export const PLANS = ['free', 'pro', 'max'] as const
export type Plan = (typeof PLANS)[number]

/** `routes/auth.py:account_json`, and the `user` of a login response. */
export interface Account {
  id: string
  email: string
  name: string
  role: 'admin' | 'user'
  plan: Plan
}

export interface LoginResponse {
  token: string
  token_type: 'bearer'
  expires_at: string
  user: Account
}

/** `routes/users.py:user_json`. */
export interface User extends Account {
  created_at: string
  updated_at: string
  /** Most recent login that still has a live token, or null if nobody is signed in. */
  last_login_at: string | null
  active_tokens: number
  /** False for a sign-up waiting for an admin; it cannot log in until approved. */
  approved: boolean
  approved_at: string | null
}

/**
 * `routes/prompt_sets.py:prompt_set_json`: a Pro or Max user's own answer prompts, under a tag
 * name. Read here only, through `GET /v1/users/{id}/prompt-sets`.
 */
export interface PromptSet {
  id: string
  tag: string
  /** Replaces the server's `answer_output_contract` for a session started with the set. */
  answer_contract: string
  /** Replaces the server's `answer_quick_output_contract`. */
  quick_contract: string
  created_at: string
  updated_at: string
}

export interface UserList {
  users: User[]
}

export interface CreateUser {
  email: string
  name: string
  role: 'admin' | 'user'
  password: string
}

export interface UpdateUser {
  name?: string
  role?: 'admin' | 'user'
  password?: string
  /** Approve a waiting sign-up, or put an account back to waiting (which signs it out). */
  approved?: boolean
  /** Set the plan. Signs nobody out. */
  plan?: Plan
}

/** `routes/sessions.py:session_json`. A "session" is a meeting, across every reconnect. */
export interface Session {
  id: string
  client_session_id: string
  user: { id: string; email: string | null } | null
  started_at: string
  ended_at: string | null
  /** No connection has closed yet. See the server: that is all the column says. */
  live: boolean
  turn_count: number
  connections: number
  asks: number
  /**
   * The profile the session was started with, as it was then -- a copy, so later edits do not
   * show here. `id` is null once the profile has been deleted. `content` only on the detail
   * route. Null for a session started without one (an older client, or `client_cli`).
   */
  profile: { id: string | null; title: string; content?: string } | null
  /**
   * When the owner deleted it from the desktop client, or null. A user's delete only hides the
   * session from them; it stays here until an admin deletes it.
   */
  hidden_at: string | null
}

export interface SessionPage {
  sessions: Session[]
  /** Pass back verbatim as `cursor`. Null means this was the last page. */
  next_cursor: string | null
}

/** `routes/sessions.py:connection_json`. One WebSocket of a meeting. */
export interface Connection {
  id: string
  seq: number
  started_at: string
  ended_at: string | null
  client: string | null
  language: string | null
  sources: number[]
  whisper_model: string | null
  whisper_device: string | null
  whisper_compute_type: string | null
  close_reason: string | null
  /** Per source ("mic", "speaker"), audio delivered against wall time. See `audio_health.py`. */
  audio?: Record<string, AudioHealth> | null
}

/** `audio_health.py:AudioClock.summary`. A `received_ratio` well under 1 means lost audio. */
export interface AudioHealth {
  frames: number
  wall_s: number
  received_s: number
  clock_s: number
  received_ratio: number | null
  gaps: number
  gap_s: number
  backsteps: number
  slow_windows: number
  /** `[offset_s, received_ratio, clock_ratio]` per 30-second window. */
  windows: [number, number, number][]
}

/**
 * `routes/sessions.py:stage_json`. The pre-answer bridge, the answer proper, or the screen
 * analysis the answer proper waited for.
 */
export interface Stage {
  stage: 'quick' | 'primary' | 'screen' | 'fallback'
  provider: string | null
  model: string | null
  key_fingerprint: string | null
  text: string
  produced_chars: number
  received_chars: number | null
  finish_reason: string | null
  reason: string | null
  /** Quick only: true for COMPLETE, false for MORE, null when the bridge never said. */
  verdict: boolean | null
  clean: boolean | null
  /**
   * False for a primary abandoned because the bridge turned out to be the whole answer, and for
   * a screen analysis that did not make it into the answer's prompt.
   */
  shown: boolean
  started_at: string
  first_token_at: string | null
  ended_at: string | null
  error_code: string | null
  /** The failure in the provider's own words. */
  error_message?: string | null
  /** Fallback only: why it was started -- `slow`, `error` or `empty`. */
  fallback_why?: string | null
}

/** `routes/sessions.py:ask_json`. One press of the ask key. */
export interface Ask {
  id: string
  client_ask_id: string
  transcript: string
  transcript_source: 'server' | 'client' | 'empty'
  transcript_turns: number
  transcript_omitted: boolean
  partials: { source?: number; text?: string }[]
  started_at: string
  ended_at: string | null
  end_reason: string
  quick_only: boolean
  stages: Stage[]
}

export interface SessionDetail {
  session: Session
  connections: Connection[]
  asks: Ask[]
}

/** `routes/sessions.py:turn_json`. One stored final, in arrival order. */
export interface Turn {
  turn_no: number
  source: number
  /** "You" or "They", from the protocol's own table. */
  speaker: string
  text: string
  start_s: number | null
  end_s: number | null
  reason: string | null
  at: string
}

export interface TranscriptPage {
  turns: Turn[]
  next_after_turn_no: number | null
}

/** `llm_config.FIELD_DESCRIPTORS`, generated from the `LlmSettings` model. */
export interface FieldDescriptor {
  type: 'string' | 'integer' | 'number' | 'boolean' | 'array'
  /** The complete set of accepted values, for the `Literal` settings. */
  enum: string[] | null
  nullable: boolean
  /** True for the two output contracts: prose, so a textarea rather than a one-line input. */
  multiline: boolean
  default: unknown
  /** False for the provider key lists, which are write-only and have their own routes. */
  editable: boolean
}

/** One provider key's health, from `routes/config.py:_keys`. Never the whole key. */
export interface KeyHealth {
  fingerprint: string
  /** The key's last five characters, for admins only; null for anyone else or a short key. */
  ending: string | null
  state: string
  cooling_for_s: number | null
  failures: number
  last_error: string | null
  source: 'db' | 'env'
}

/** `routes/config.py:snapshot` -- the one shape every config route answers with. */
export interface ConfigSnapshot {
  effective: Record<string, unknown>
  overrides: Record<string, unknown>
  sources: Record<string, 'db' | 'default'>
  fields: Record<string, FieldDescriptor>
  keys: Record<string, KeyHealth[]>
  engines: {
    answers: string | null
    answers_quick: string | null
    answers_fallback?: string | null
  }
  revision: number
  updated_at: string | null
  updated_by: string | null
  /** What the operator needs told now -- answers off, a provider with no key, dropped rows. */
  warnings: string[]
}

/** `/healthz`, which needs no token. Shown on the sign-in page when the API is reachable. */
export interface Health {
  status: 'ok' | 'loading'
  model: string | null
  captions: string | null
  answers: string | null
  answers_quick: string | null
  llm_config: 'db' | 'defaults'
  answer_keys: Record<string, { total: number; cooling: number }> | null
  database: string | null
  transcript_store: string | null
  /** Whether writes are landing: "ok", or "failing: ..." naming each kind that is not. */
  recording: string | null
}

/** The Whisper settings: one field per `MS_WHISPER_*` variable. */
export interface WhisperValues {
  whisper_model: string
  whisper_device: 'cpu' | 'cuda' | 'auto'
  whisper_compute_type: string
  whisper_cpu_threads: number
  whisper_num_workers: number
}

/** `GET /v1/config/whisper`, and what every write to it answers with. */
export interface WhisperSnapshot {
  effective: WhisperValues
  overrides: Partial<WhisperValues>
  /** The environment's values, which Reset goes back to. */
  defaults: WhisperValues
  sources: Record<keyof WhisperValues, 'db' | 'env'>
  /** Model names to offer. Any other faster-whisper model name or path also works. */
  models: string[]
  /** The model transcribing right now. */
  active: string
  /** A model loading in the background, which replaces `active` once it is ready. */
  loading: string | null
  /** Why the last model change failed to load, until one succeeds. */
  error: string | null
  updated_at: string | null
  updated_by: string | null
}
