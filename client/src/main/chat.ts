/**
 * A shared session's chat, held here so the chat window can open at any point and still show
 * what was said before. The session window is the source (it owns the socket) and sends what it
 * is given; the chat window shows it and sends what is typed back through here. Like
 * `captions.ts`, a relay with a memory.
 */

import type { ChatMessage } from '@shared/protocol'
import { mergeChat } from '@shared/share'
import type { ChatContext, ChatSnapshot } from '@shared/types'

const EMPTY: ChatSnapshot = { messages: [], role: null, me: null, hostName: null, guests: 0, canSend: false }

let state: ChatSnapshot = EMPTY

/** Messages from the session window, live or a history to merge: each is kept once, by id. */
export function add(messages: unknown): void {
  if (!Array.isArray(messages)) return
  state = { ...state, messages: mergeChat(state.messages, messages.filter(isChatMessage)) }
}

export function setContext(context: Partial<ChatContext>): void {
  const next: ChatSnapshot = { ...state }
  if (context.role === 'host' || context.role === 'guest') next.role = context.role
  if (typeof context.me === 'string' || context.me === null) next.me = context.me
  if (typeof context.hostName === 'string' || context.hostName === null) next.hostName = context.hostName
  if (typeof context.guests === 'number') next.guests = context.guests
  if (typeof context.canSend === 'boolean') next.canSend = context.canSend
  state = next
}

export function snapshot(): ChatSnapshot {
  return state
}

/** A new session starts with an empty chat. */
export function clear(): void {
  state = EMPTY
}

function isChatMessage(value: unknown): value is ChatMessage {
  if (!value || typeof value !== 'object') return false
  const message = value as Partial<ChatMessage>
  return (
    typeof message.id === 'string' &&
    typeof message.at === 'number' &&
    typeof message.text === 'string' &&
    typeof message.from?.id === 'string' &&
    typeof message.from?.name === 'string'
  )
}
