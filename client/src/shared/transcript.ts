/**
 * The interview so far, as text for a language model. A port of `client_cli/src/transcript.py`.
 *
 * This client never *displays* a transcript -- the session window is answers only -- so it is
 * easy to assume it does not need one. It does, for two of the three jobs the Python buffer
 * has:
 *
 * 1. the answer to "has anything been said yet?", checked before an ask bothers the server;
 * 2. the fallback sent with an `ask` when the server has no transcript of its own -- a server
 *    with no Redis, or one whose store is unreachable, which says so in `ready` as
 *    `transcript_owner: "client"`.
 *
 * Drop it and the client works perfectly against the maintainer's machine and refuses every ask
 * against a server without a transcript store.
 *
 * The live partial matters more than it looks: VAD hangover is 600 ms and whisper takes seconds,
 * so a question's accurate final lands ~4 s after the interviewer stops talking. The candidate
 * presses the key well inside that window, which means at ask time the question usually exists
 * *only* as a caption. Drop it and the answer addresses the previous question.
 */

import { label } from './protocol'

/** Marks a transcript that had its oldest turns dropped, so the model knows it is a tail. */
export const OMISSION_MARKER = '[earlier conversation omitted]'

/** Past these, the oldest turns go. The same numbers as `client_cli/src/config.py`. */
export const ASK_CONTEXT_CHARS = 12000
export const ASK_CONTEXT_TURNS = 200
/** A caption older than this is no longer "still speaking". */
export const ASK_PARTIAL_TTL_MS = 8000

interface Turn {
  source: number
  text: string
  /** Arrival time, in `performance.now()` milliseconds. Only used to expire a stale partial. */
  at: number
}

export interface TranscriptOptions {
  maxChars?: number
  maxTurns?: number
  partialTtlMs?: number
  now?: () => number
}

/**
 * Finals in arrival order, plus the newest live partial per source.
 *
 * Arrival order, not timestamp order: the two sources have independent sample timelines and
 * both restart at 0 when a capture device is reopened, so cross-source timestamps are not
 * reliably comparable. Arrival order also matches what the candidate saw.
 */
export class TranscriptBuffer {
  private readonly maxChars: number
  private readonly maxTurns: number
  private readonly partialTtlMs: number
  private readonly now: () => number
  private turns: Turn[] = []
  private partials = new Map<number, Turn>()
  private chars = 0
  private omitted = false

  constructor(options: TranscriptOptions = {}) {
    this.maxChars = options.maxChars ?? ASK_CONTEXT_CHARS
    this.maxTurns = options.maxTurns ?? ASK_CONTEXT_TURNS
    this.partialTtlMs = options.partialTtlMs ?? ASK_PARTIAL_TTL_MS
    this.now = options.now ?? (() => performance.now())
  }

  addFinal(source: number, text: string): void {
    const trimmed = text.trim()
    if (!trimmed) return
    // The final supersedes the caption it was transcribed from; without this the same sentence
    // appears twice in the prompt.
    this.partials.delete(source)
    this.turns.push({ source, text: trimmed, at: this.now() })
    this.chars += trimmed.length
    this.trim()
  }

  notePartial(source: number, text: string): void {
    const trimmed = text.trim()
    if (!trimmed) {
      this.partials.delete(source)
      return
    }
    this.partials.set(source, { source, text: trimmed, at: this.now() })
  }

  private trim(): void {
    while (this.turns.length && (this.turns.length > this.maxTurns || this.chars > this.maxChars)) {
      const dropped = this.turns.shift()
      if (!dropped) break
      this.chars -= dropped.text.length
      this.omitted = true
    }
  }

  private livePartials(now: number): Turn[] {
    return [...this.partials.values()]
      .filter((turn) => now - turn.at <= this.partialTtlMs)
      .sort((a, b) => a.at - b.at)
  }

  get empty(): boolean {
    return this.turns.length === 0 && this.livePartials(this.now()).length === 0
  }

  /** Speaker-labelled text, consecutive turns by one speaker merged into a paragraph. */
  render(): string {
    const now = this.now()
    const lines: string[] = this.omitted ? [OMISSION_MARKER] : []

    const merged: Turn[] = []
    for (const turn of this.turns) {
      const last = merged[merged.length - 1]
      if (last && last.source === turn.source) {
        merged[merged.length - 1] = { ...last, text: `${last.text} ${turn.text}`, at: turn.at }
      } else {
        merged.push({ ...turn })
      }
    }
    for (const turn of merged) lines.push(`${label(turn.source)}: ${turn.text}`)

    // Last, and flagged: the most recent thing said and the least certain.
    for (const turn of this.livePartials(now)) {
      lines.push(`${label(turn.source)} (still speaking): ${turn.text}`)
    }
    return lines.join('\n')
  }
}
