/**
 * Shared sessions, the parts that are not sockets or React: turning what the server sends a
 * guest into the answers it shows, and reading a session id somebody pasted.
 *
 * A host shares its session, and anyone signed in who has its session id can join it. The guest
 * sees what the host sees -- the captions and every answer, as they are written -- and what it
 * presses is done by the host, as if pressed there: an ask is answered from the host's
 * transcript, a screen ask reads the host's screen, and the text size is the host's. The server
 * relays; see `server/src/rooms.py`.
 */

import { appendDelta, endAnswer, openAnswer, type Answer } from './answers'
import { HOST_SENDER_ID, type ChatMessage, type GuestInfo, type SharedAnswer, type SharedFinal } from './protocol'

/**
 * Who asked, as an answer shows it: absent for "you", otherwise a name. `me` is this guest's
 * id; `host` is the host's name, for an answer nobody else asked for.
 */
export function askerName(
  askedBy: GuestInfo | undefined,
  me: string | null,
  host: string | null,
): string | undefined {
  if (askedBy) return askedBy.id === me ? undefined : askedBy.name
  // Not asked for a guest: the host asked it, which on the host's own screen is "you".
  return host ?? undefined
}

/** An answer as a guest is first shown it, from the session's snapshot. */
export function answerFromShared(shared: SharedAnswer, me: string | null, host: string | null): Answer {
  let answer = openAnswer(shared.ask_id, shared.at, shared.question, askerName(shared.asked_by, me, host))
  // Replayed through the same state machine as live deltas, so the labels come out the same.
  for (const block of shared.blocks) answer = appendDelta(answer, block.stage, block.text)
  if (shared.status === 'done') answer = endAnswer(answer, shared.reason ?? 'stop', shared.quick_only === true)
  return answer
}

/** The finals of a snapshot this guest does not have yet: `seen` is the highest `n` it has. */
export function unseenFinals(finals: readonly SharedFinal[], seen: number): SharedFinal[] {
  return finals.filter((final) => final.n > seen)
}

/** A session id as typed or pasted: trimmed, and lower case, as a UUID is minted. */
export function normaliseSessionId(text: string): string {
  return text.trim().toLowerCase()
}

/** Whether `text` looks like a session id -- the UUID the host's window copies. */
export function looksLikeSessionId(text: string): boolean {
  return /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(normaliseSessionId(text))
}

/** Most chat messages a window keeps, as the server keeps. */
export const MAX_CHAT_SHOWN = 200

/**
 * The chat with `incoming` added: each message once, by id, oldest first. A rejoin or a host's
 * reconnect sends what was said so far, which overlaps what is on screen.
 */
export function mergeChat(shown: readonly ChatMessage[], incoming: readonly ChatMessage[]): ChatMessage[] {
  if (!incoming.length) return shown as ChatMessage[]
  const byId = new Map(shown.map((message) => [message.id, message]))
  for (const message of incoming) byId.set(message.id, message)
  // Sorted by time, kept in arrival order on a tie (Array.prototype.sort is stable).
  return [...byId.values()].sort((a, b) => a.at - b.at).slice(-MAX_CHAT_SHOWN)
}

/** Whether this window sent `message`: the host's own, or this guest's (`me`). */
export function isMine(message: ChatMessage, role: 'host' | 'guest' | null, me: string | null): boolean {
  if (role === 'host') return message.host === true || message.from.id === HOST_SENDER_ID
  return message.host !== true && message.from.id === me
}
