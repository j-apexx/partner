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

// ---------------------------------------------------------------- the Interview Coach (Max)

/** Whether a plan includes the Interview Coach: Max only. */
export function hasCoach(account: Account): boolean {
  return account.plan === 'max'
}

/** One saved state of a prompt set (`GET /v1/prompt-sets/:id/versions`), newest first. */
export interface PromptSetVersion {
  id: string
  prompt_set_id: string
  version_no: number
  tag: string
  answer_contract: string
  quick_contract: string
  /** `initial`: the set as it was before its first change. */
  source: 'initial' | 'manual' | 'coach' | 'restore'
  /** The coach run that wrote it, for `coach`. */
  coach_run_id: string | null
  created_at: string
}

export type CoachStatus =
  | 'queued'
  | 'running'
  | 'waiting'
  | 'paused'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'interrupted'

/** Where a run is. `exchanges`, `review` and `approve` are the checkpoints it waits at. */
export type CoachPhase =
  | 'intake'
  | 'exchanges'
  | 'overview'
  | 'grading'
  | 'review'
  | 'replay'
  | 'scoring'
  /** Waiting for the user to pick the questions the first round learns from. */
  | 'replayed'
  | 'improve'
  /** Waiting after a round: another round, an edit, approve one, or finish without. */
  | 'rounds'
  | 'approve'
  | 'done'

/** The rubric, each 1-10. */
export interface CoachScores {
  directness: number
  depth: number
  specificity: number
  structure: number
  seniority: number
  /** Sounds recalled from memory rather than read from documentation. */
  credibility: number
}

/**
 * One measured thing the gate holds a prompt's answers to: the candidate's average against the
 * baseline's, and the ceiling it may never exceed on average whatever the baseline had.
 */
export interface CoachRegisterMetric {
  baseline: number | null
  candidate: number | null
  ceiling: number
}

/** A quote the grader picked, placed in the run's transcript (`start`/`end` are offsets). */
export interface CoachHighlight {
  quote: string
  kind: 'strength' | 'weakness' | 'missed'
  comment: string
  start: number
  end: number
}

export type ReactionSignal = 'positive' | 'neutral' | 'probing' | 'sceptical' | 'moved_on' | 'none'

/** How the candidate's own answer did, read partly from the interviewer's next turn. */
export interface CoachHumanGrade {
  scores: CoachScores
  overall: number
  reaction: {
    signal: ReactionSignal
    evidence: string
    reading: string
    span?: [number, number] | null
  }
  highlights: CoachHighlight[]
  summary: string
  better: string
}

/** How the session's own answer to the same question did. */
export interface CoachSessionGrade {
  scores: CoachScores
  overall: number
  versus_candidate: 'session' | 'candidate' | 'tie'
  versus_reason: string
  invented_facts: string[]
  verdict_right: boolean | null
  failure_tags: string[]
  senior_answer: string
  notes: string
}

/** What a replayed ask produced: the pre-answer, then the answer proper. */
export interface CoachReplay {
  quick: string
  primary: string
  /** True for COMPLETE, false for MORE, null for no verdict. */
  verdict: boolean | null
  quick_only: boolean
  end_reason: string
  quick_model: string | null
  primary_model: string | null
  first_text_ms: number | null
  total_ms: number
  error: string | null
  error_code?: string | null
}

/** One question of the interview, its answer and the reaction to it, with what the coach found. */
export interface CoachExchange {
  idx: number
  question_turns: number[]
  answer_turns: number[]
  reaction_turn: number | null
  kind: string
  topic: string
  question: string
  /** `holdout` questions are never shown to the rewriter; they check it did not overfit. */
  split: 'train' | 'holdout'
  question_span: [number, number]
  answer_span: [number, number]
  reaction_span: [number, number] | null
  human?: CoachHumanGrade
  session?: CoachSessionGrade
  replays?: { baseline?: CoachReplay[] }
  override?: { overall?: number; note?: string }
}

export interface CoachOverview {
  role: string
  interview_type: string
  interviewer_style: string
  topics: string[]
  went_well: string[]
  went_badly: string[]
  outcome_signals: string
  summary: string
  overall: number
}

/**
 * A past session's overview: the coach's read of the whole interview, written by the server
 * once the session has ended. `interrupted` is one a server restart cut off; ask again.
 */
export type SessionOverviewStatus = 'none' | 'running' | 'done' | 'failed' | 'interrupted'

export interface SessionOverview {
  status: SessionOverviewStatus
  overview: CoachOverview | null
  error: string | null
  updated_at: string | null
}

export interface CoachGate {
  passed: boolean
  /** The prompt's replays never got to it (its pre-answers failed), so this is no verdict. */
  untested?: boolean
  reasons: string[]
  metrics: {
    questions?: number
    comparisons?: number
    decided?: number
    wins?: number
    win_rate?: number
    mean_gain?: number
    worst_question?: string | null
    worst_gain?: number | null
    holdout_gain?: number | null
    regression_gain?: number | null
    /** What the answers measured: words, numbers and names per 100 words, and so on. */
    register?: Record<string, CoachRegisterMetric>
    [key: string]: unknown
  }
}

/** The two prompts a rewrite changes, verified and approved separately. */
export type CoachPart = 'quick' | 'answer'

/** How one prompt's output did in one comparison. */
export interface CoachPartJudgment {
  winner: 'candidate' | 'baseline' | 'tie'
  candidate_score: number
  baseline_score: number
  reason: string
}

/**
 * One blind comparison of a rewrite's replay with the current prompts' replay, judged for each
 * prompt: the pre-answers and the full answers. A part is null when there was nothing to compare
 * (a pre-answer ended the answer). Runs from before the split stored one judgment for both, in
 * the top-level fields.
 */
export interface CoachJudgment {
  quick?: CoachPartJudgment | null
  answer?: CoachPartJudgment | null
  candidate_verdict_right?: boolean | null
  baseline_verdict_right?: boolean | null
  candidate_first: boolean
  error?: string
  winner?: 'candidate' | 'baseline' | 'tie'
  candidate_score?: number
  baseline_score?: number
  reason?: string
}

/** One rewrite of the prompt set, and how it did when verified. */
export interface CoachRound {
  n: number
  /** `user`: the user's edit of round `based_on`, verified again before it could be applied. */
  source: 'coach' | 'user'
  based_on?: number
  answer_contract: string
  quick_contract: string
  changelog: { change: string; why: string; addresses: number[] }[]
  /** The picked questions no change addresses (one-based, as `addresses`), with why. Absent
   * from runs before the rewriter was asked. */
  left_alone?: { exchange: number; why: string }[]
  profile_suggestions: { suggestion: string; why: string }[]
  lint?: string[]
  status: 'verifying' | 'verified' | 'failed' | 'lint_failed'
  /** The questions (by number) the round learned from; the rest were held out. Absent from
   * runs from before questions were picked per round. */
  selected?: number[]
  /** Passed when either prompt did; each prompt's own verification is in `gates`. */
  gate: CoachGate | null
  /** Per prompt: null for one this round left as it was. Absent from runs before the split. */
  gates?: Partial<Record<CoachPart, CoachGate | null>>
  /** Per question key (`q1`...): the blind comparisons. Absent from the `round` event. */
  judgments?: Record<string, CoachJudgment[]>
}

export interface CoachSummary {
  questions: number
  candidate_mean: number | null
  session_mean: number | null
  rounds: number
  passed: boolean
  best_round: number | null
  /** Prompts some round rewrote but no round could test (their pre-answers never came). */
  parts_untested?: CoachPart[]
  mean_gain: number | null
  win_rate: number | null
  decision: 'applied' | 'rejected' | null
}

/** Everything a run has worked out so far. Filled in phase by phase. */
export interface CoachState {
  exchanges?: CoachExchange[]
  exchanges_confirmed?: boolean
  overview?: CoachOverview
  review_done?: boolean
  regression?: { key: string; question: string; from_run: string }[]
  rounds?: CoachRound[]
  /** Set when the run is done: a round's prompts applied, or finished without changes. */
  decision?: 'applied' | 'rejected'
  applied_round?: number
  /** Per prompt: the round it was applied from. */
  applied_parts?: Partial<Record<CoachPart, number>>
  /** Runs from before rounds were approved whole: prompts the user chose to keep. */
  declined_parts?: CoachPart[]
  notes?: { text: string; at: string }[]
  summary?: CoachSummary
}

/** A row of `GET /v1/coach/runs`. */
export interface CoachRunSummary {
  id: string
  prompt_set_id: string | null
  prompt_set_tag: string
  status: CoachStatus
  phase: CoachPhase
  profile_title: string
  /** The recorded session the run was started from, if any. */
  session_id: string | null
  summary: CoachSummary | null
  error: string | null
  applied_version_id: string | null
  created_at: string
  updated_at: string
  finished_at: string | null
}

/** `GET /v1/coach/runs/:id`: the run, with its transcript and everything worked out so far. */
export interface CoachRun extends Omit<CoachRunSummary, 'summary'> {
  profile_content: string
  /** Canonical: one "They: ..." or "You: ..." line per turn. Every span is an offset into it. */
  transcript: string
  /** The prompt set as it was when the run started: what every rewrite is compared with. */
  baseline: { answer_contract: string; quick_contract: string }
  options: { auto_run?: boolean }
  state: CoachState
  usage: { calls?: number; sent_chars?: number; received_chars?: number; failures?: number }
  /** A task is working on it now. */
  active: boolean
}

export interface CoachRunInput {
  prompt_set_id: string
  /** Every turn labelled "They:" or "You:"; see `shared/coach.ts` for mapping other names. */
  transcript: string
  /** One of the account's profiles, or `profile` given inline. */
  profile_id?: string
  profile?: { title: string; content: string }
  /** One of your finished sessions: the interview this run is about. */
  session_id?: string
  /** Run straight through, without stopping at the checkpoints. */
  auto_run?: boolean
}

/** What the coach view needs to open its socket. */
export interface CoachStreamConfig {
  url: string
  token: string | null
}

/** A file the user picked, as text. */
export interface ImportedFile {
  name: string
  text: string
}
