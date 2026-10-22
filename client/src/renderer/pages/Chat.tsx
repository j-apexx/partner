/**
 * The chat window: a shared session's chat, between the host and everyone joined.
 *
 * Its own window, opened by the session window's speech bubble, rather than a part of the session
 * window: the answers stay where they are while a message is read or written. It holds no socket.
 * The session window does, and sends what it hears through the main process, which also keeps
 * what was said before this window opened (`main/chat.ts`); what is typed here goes back the same
 * way for the session window to send. A message shows once the server has sent it back, to the
 * sender too, so every window lists the same messages in the same order.
 *
 * Like the caption window, it follows the session window's switch for hiding from screen sharing.
 */

import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type FormEvent,
  type KeyboardEvent,
  type ReactNode,
} from 'react'

import { MAX_CHAT_CHARS, type ChatMessage } from '@shared/protocol'
import { isMine } from '@shared/share'
import type { ChatSnapshot } from '@shared/types'

import { Button } from '../ui'

const drag = { WebkitAppRegion: 'drag' } as CSSProperties
const noDrag = { WebkitAppRegion: 'no-drag' } as CSSProperties

// The message box grows with what is typed, up to this many lines, then scrolls.
const MAX_INPUT_LINES = 6

const EMPTY: ChatSnapshot = { messages: [], role: null, me: null, hostName: null, guests: 0, canSend: false }

export function Chat() {
  const [state, setState] = useState<ChatSnapshot>(EMPTY)
  const [draft, setDraft] = useState('')
  const scroller = useRef<HTMLDivElement | null>(null)
  const input = useRef<HTMLTextAreaElement | null>(null)
  // Follow new messages only while the view is at the bottom; scrolling up to reread stops it.
  const following = useRef(true)

  useEffect(() => {
    // Subscribe first: the snapshot already includes anything that arrives before it does.
    const off = window.ms.chat.onChange(setState)
    void window.ms.chat.snapshot().then(setState, () => undefined)
    return off
  }, [])

  const count = state.messages.length
  const lastIsMine = count > 0 && isMine(state.messages[count - 1]!, state.role, state.me)
  useLayoutEffect(() => {
    const element = scroller.current
    // Your own message always scrolls into view: you just sent it.
    if (element && (following.current || lastIsMine)) element.scrollTop = element.scrollHeight
  }, [count, lastIsMine])

  const onScroll = () => {
    const element = scroller.current
    if (element) following.current = element.scrollHeight - element.scrollTop - element.clientHeight < 24
  }

  // Fit the message box to its text, between one line and MAX_INPUT_LINES.
  useLayoutEffect(() => {
    const element = input.current
    if (!element) return
    element.style.height = 'auto'
    const style = getComputedStyle(element)
    const line = parseFloat(style.lineHeight) || 18
    const padding = parseFloat(style.paddingTop) + parseFloat(style.paddingBottom)
    const border = element.offsetHeight - element.clientHeight
    // scrollHeight counts the padding but not the border; the box is border-box.
    element.style.height = `${Math.min(element.scrollHeight, line * MAX_INPUT_LINES + padding) + border}px`
  }, [draft])

  const send = (event?: FormEvent) => {
    event?.preventDefault()
    const text = draft.trim()
    if (!text || !state.canSend) return
    window.ms.chat.send(text)
    setDraft('')
  }

  // Enter sends; Shift+Enter starts a new line. Not while an input method is still composing.
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      send()
    }
  }

  const title =
    state.role === 'guest' && state.hostName
      ? `Chat · ${state.hostName}'s session`
      : state.role === 'host' && state.guests
        ? `Chat · ${state.guests} joined`
        : 'Chat'

  return (
    <div className="flex h-full flex-col">
      <header
        className="flex h-9 shrink-0 select-none items-center justify-between border-b border-white/[0.06] pl-3"
        style={drag}
      >
        <span className="truncate text-[12px] font-medium text-zinc-300">{title}</span>
        <div className="flex h-full items-center" style={noDrag}>
          <HeaderButton label="Close" danger onClick={() => window.ms.window.close()}>
            <path d="M4 4l8 8M12 4l-8 8" />
          </HeaderButton>
        </div>
      </header>

      <div ref={scroller} onScroll={onScroll} className="min-h-0 flex-1 overflow-y-auto px-3 py-3">
        {count === 0 ? (
          <div className="flex h-full flex-col items-center justify-center px-4 text-center">
            <p className="text-sm text-zinc-400">
              {state.role === 'guest'
                ? `Write to ${state.hostName ?? 'the host'} and everyone else who has joined.`
                : state.guests
                  ? 'Write to everyone who has joined.'
                  : 'Nobody has joined yet. Copy the session ID with the link button for someone to join with.'}
            </p>
            <p className="mt-2 text-xs text-zinc-500">Everyone in the session sees these messages, until it ends.</p>
          </div>
        ) : (
          <ul className="flex min-h-full flex-col justify-end space-y-2">
            {state.messages.map((message) => (
              <MessageView key={message.id} message={message} mine={isMine(message, state.role, state.me)} />
            ))}
          </ul>
        )}
      </div>

      <form onSubmit={send} className="flex shrink-0 items-end gap-1.5 border-t border-white/[0.06] px-2.5 py-2">
        <textarea
          ref={input}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={onKeyDown}
          rows={1}
          placeholder={state.canSend ? 'Message everyone… (Shift+Enter for a new line)' : 'Not connected'}
          aria-label="Chat message"
          maxLength={MAX_CHAT_CHARS}
          autoFocus
          className="min-w-0 flex-1 resize-none rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-[5px] text-[13px] leading-[18px] text-zinc-100 placeholder:text-zinc-600 focus:border-accent-500/60 focus:outline-none"
        />
        <Button type="submit" variant="primary" size="sm" disabled={!state.canSend || !draft.trim()}>
          Send
        </Button>
      </form>
    </div>
  )
}

/**
 * One message: who and when above it, yours on the right in the accent colour, everyone else's
 * on the left. The host's is marked as theirs. Selectable, so a line can be copied out.
 */
function MessageView({ message, mine }: { message: ChatMessage; mine: boolean }) {
  const time = new Date(message.at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  return (
    <li className={`flex flex-col ${mine ? 'items-end' : 'items-start'}`}>
      <p className="mb-0.5 px-1 text-[11px] font-medium text-zinc-500">
        {mine ? 'You' : message.from.name}
        {!mine && message.host ? ' · host' : ''} · {time}
      </p>
      <p
        className={`selectable max-w-[85%] whitespace-pre-wrap break-words rounded-xl px-2.5 py-1.5 text-[13px] leading-snug text-zinc-100 ${
          mine ? 'bg-accent-500/20' : 'border border-white/[0.06] bg-zinc-900'
        }`}
      >
        {message.text}
      </p>
    </li>
  )
}

function HeaderButton({
  label,
  danger = false,
  onClick,
  children,
}: {
  label: string
  danger?: boolean
  onClick: () => void
  children: ReactNode
}) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      onClick={onClick}
      className={`flex h-full w-9 items-center justify-center text-zinc-400 transition-colors ${
        danger ? 'hover:bg-red-500 hover:text-white' : 'hover:bg-white/[0.08] hover:text-zinc-100'
      }`}
    >
      <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round">
        {children}
      </svg>
    </button>
  )
}
