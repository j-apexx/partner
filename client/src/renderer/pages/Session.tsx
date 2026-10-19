/**
 * The session overlay: answers, and nothing else.
 *
 * **No transcript on screen**, which is a deliberate subtraction from what the CLI shows. The
 * transcript is for the model, not for the candidate: reading it costs exactly the attention
 * that is supposed to be on the other person, and the thing you actually need -- the answer --
 * scrolls away underneath it. It is still accumulated (see `shared/transcript.ts`), because an
 * ask against a server with no transcript store has to carry one.
 * When it is wanted, the Transcript button opens it in a window of its own (`Captions.tsx`).
 *
 * What is on screen, top to bottom: a header (Live, then Ask, Transcript, collapse and
 * the X that ends the session), a status line while connecting, the answers -- newest
 * first, because the one you are reading is the one that just arrived -- and at the bottom a
 * field for typing a question of your own, sent in place of "What should I say?".
 *
 * Each answer is laid out as the CLI lays it out: the pre-answer labelled and dimmer, the answer
 * proper labelled below it, and a closing note when there is something to say -- a truncation,
 * a failure, or "that's the whole answer" when the bridge turned out to be enough.
 */

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { type Answer, appendDelta, closingNote, endAnswer, openAnswer, REASON_HELP } from '@shared/answers'
import type { SessionConfig } from '@shared/types'

import { startCapture, type Capture } from '../audio/capture'
import { StreamSession, type ConnectionState } from '../stream/client'
import { Banner, Button, Dot, Spinner, messageOf } from '../ui'

interface Notice {
  id: number
  level: 'info' | 'warning' | 'error'
  text: string
}

export function Session() {
  const [status, setStatus] = useState('connecting to the server')
  const [connection, setConnection] = useState<ConnectionState>('connecting')
  const [answers, setAnswers] = useState<Answer[]>([])
  const [notices, setNotices] = useState<Notice[]>([])
  const [fatal, setFatal] = useState<string | null>(null)
  const [shortcut, setShortcut] = useState<string>('')
  // Collapsed: only the header shows, and the window shrinks to it.
  const [collapsed, setCollapsed] = useState(false)
  const [captionsOpen, setCaptionsOpen] = useState(false)
  // A question typed at the bottom of the window, sent in place of "What should I say?".
  const [draft, setDraft] = useState('')
  // The same text, for the ask key's listener, which is registered once and would otherwise
  // only ever see the box as it was then.
  const draftRef = useRef('')

  const stream = useRef<StreamSession | null>(null)
  const capture = useRef<Capture | null>(null)
  const noticeId = useRef(0)
  const header = useRef<HTMLElement | null>(null)
  const footer = useRef<HTMLFormElement | null>(null)
  const content = useRef<HTMLDivElement | null>(null)

  // Only while the session is first opening -- through the first answer -- the window is as tall
  // as what it shows: the header plus the content's natural height. After that it keeps its
  // height, so later answers scroll inside it instead of resizing the window under the user.
  const [fitting, setFitting] = useState(true)

  useLayoutEffect(() => {
    window.ms.window.setCollapsed(collapsed)
  }, [collapsed])

  useLayoutEffect(() => {
    if (!fitting || collapsed || !content.current) return
    const fit = () => {
      const top = header.current?.offsetHeight ?? 0
      const bottom = footer.current?.offsetHeight ?? 0
      window.ms.window.fitHeight(top + (content.current?.offsetHeight ?? 0) + bottom)
    }
    fit()
    const observer = new ResizeObserver(fit)
    observer.observe(content.current)
    return () => observer.disconnect()
  }, [collapsed, fitting])

  const notice = useCallback((level: Notice['level'], text: string) => {
    // Warnings are kept off the session page: it is read mid-interview, and a warning there is
    // a distraction rather than something to act on. They still reach the console.
    if (level === 'warning') {
      console.warn(text)
      return
    }
    noticeId.current += 1
    const id = noticeId.current
    setNotices((previous) => [...previous.slice(-4), { id, level, text }])
    // A notice is a thing that happened, not a state: left on screen it would still be
    // claiming "reconnecting" ten minutes after it reconnected.
    setTimeout(() => setNotices((previous) => previous.filter((item) => item.id !== id)), 12_000)
  }, [])

  // One effect for the whole session: open the socket, open the devices, and tear both down
  // when the window goes. Deliberately not split -- the capture feeds the socket, so their
  // lifetimes are the same lifetime.
  useEffect(() => {
    let cancelled = false

    const run = async () => {
      let config: SessionConfig
      try {
        config = await window.ms.session.config()
      } catch (cause) {
        setFatal(messageOf(cause))
        return
      }
      if (cancelled) return
      setShortcut(config.askShortcut)

      const session = new StreamSession(config, {
        status: setStatus,
        notice,
        connection: setConnection,
        delta: (askId, stage, text) =>
          setAnswers((previous) =>
            previous.map((answer) => (answer.askId === askId ? appendDelta(answer, stage, text) : answer)),
          ),
        end: (askId, reason, quickOnly) => {
          setAnswers((previous) =>
            previous.map((answer) =>
              answer.askId === askId ? endAnswer(answer, reason, quickOnly) : answer,
            ),
          )
          // The first answer is in: one last fit to its final size (next frame, once it has
          // rendered), then the window holds its height.
          requestAnimationFrame(() => requestAnimationFrame(() => setFitting(false)))
        },
        transcript: (kind, source, text, start, end) =>
          window.ms.captions.push({ kind, source, text, start, end }),
      })
      stream.current = session
      session.start()

      try {
        const wav = config.wavMic || config.wavSpeaker ? await loadWavs(config) : undefined
        capture.current = await startCapture({
          mic: config.captureMic,
          speaker: config.captureSpeaker,
          wav,
          onFrame: (source, pcm, index) => session.pushAudio(source, pcm, index),
          onRestart: (source) => session.noteSourceRestart(source),
          notice,
        })
      } catch (cause) {
        // Nothing to transcribe means nothing to answer from, so this one is fatal -- said
        // plainly, with the X still there to end it and get back to the dashboard.
        setFatal(messageOf(cause))
      }
    }

    void run()
    return () => {
      cancelled = true
      void capture.current?.stop()
      void stream.current?.end()
    }
  }, [notice])

  const editDraft = (text: string) => {
    draftRef.current = text
    setDraft(text)
  }

  // Every way of asking -- Send, the Ask button, the ask key -- sends what is typed in the box
  // at the bottom, and "What should I say?" only when the box is empty.
  const ask = useCallback(() => {
    // Opened on every ask, even one that is refused: the answer, or the notice saying why
    // there is none, is in the part a collapsed overlay hides.
    setCollapsed(false)
    const typed = draftRef.current.trim() || undefined
    const askId = stream.current?.ask(typed)
    if (!askId) return
    setAnswers((previous) => [openAnswer(askId, Date.now(), typed), ...previous])
    // Cleared only once it is sent: a refused ask (not connected, or a double press) keeps it.
    if (typed) {
      draftRef.current = ''
      setDraft('')
    }
  }, [])

  const sendDraft = (event: React.FormEvent) => {
    event.preventDefault()
    if (draft.trim()) ask()
  }

  // Whether the caption window is open, so the Transcript button can show it.
  useEffect(() => {
    void window.ms.captions.isOpen().then(setCaptionsOpen, () => undefined)
    return window.ms.captions.onOpen(setCaptionsOpen)
  }, [])

  // The global shortcut, and the in-window key for when this window does happen to be focused.
  useEffect(() => {
    const offAsk = window.ms.onAsk(ask)
    // A shortcut another app already holds is logged rather than shown: no warnings on this page.
    const offShortcut = window.ms.onShortcut((payload) => {
      if (!payload.registered) console.warn(`${payload.accelerator} is taken by another app`)
    })
    const onKey = (event: KeyboardEvent) => {
      // Typing a question: "?" is part of it, and Enter sends it through the form instead.
      if ((event.target as HTMLElement | null)?.closest('input, textarea')) return
      if (event.key === '?' || (event.key === 'Enter' && (event.metaKey || event.ctrlKey))) {
        event.preventDefault()
        ask()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => {
      offAsk()
      offShortcut()
      window.removeEventListener('keydown', onKey)
    }
  }, [ask])

  const end = async () => {
    await capture.current?.stop()
    await stream.current?.end()
    await window.ms.session.end()
  }

  const dragHandlers = useWindowDrag()

  // Double-clicking the title bar collapses or expands the window, as a title bar does. Placed
  // on the root rather than the header: a press captures the pointer for dragging, which can
  // retarget the double-click, so where it landed is worked out from its position instead.
  const toggleOnTitleBar = (event: React.MouseEvent<HTMLElement>) => {
    const bar = header.current?.getBoundingClientRect()
    if (!bar || event.clientY < bar.top || event.clientY > bar.bottom) return
    const under = document.elementFromPoint(event.clientX, event.clientY)
    if (under?.closest('button, a, input, textarea, select, kbd')) return
    setCollapsed((previous) => !previous)
  }

  const tone = connection === 'open' ? 'ok' : connection === 'connecting' ? 'busy' : 'off'

  return (
    <div className="flex h-full flex-col" {...dragHandlers} onDoubleClick={toggleOnTitleBar}>
      <header
        ref={header}
        className={`flex h-11 shrink-0 items-center justify-between gap-2 pl-3 pr-1.5 ${
          collapsed ? '' : 'border-b border-white/[0.06]'
        }`}
      >
        <div className="flex min-w-0 items-center gap-2">
          <Dot tone={tone} />
          <p className="truncate text-[13px] font-medium text-zinc-200">
            {connection === 'open' ? 'Live' : connection === 'connecting' ? 'Connecting' : 'Offline'}
          </p>
        </div>
        <div className="flex items-center gap-1">
          <Button variant="primary" size="sm" onClick={ask} disabled={connection !== 'open'}>
            Ask
          </Button>
          <Button
            variant={captionsOpen ? 'ghost' : 'subtle'}
            size="sm"
            title={captionsOpen ? 'Close the live transcript' : 'Show the live transcript'}
            aria-pressed={captionsOpen}
            onClick={() => window.ms.captions.toggle()}
          >
            Transcript
          </Button>
          <button
            type="button"
            title={collapsed ? 'Expand' : 'Collapse'}
            aria-label={collapsed ? 'Expand' : 'Collapse'}
            aria-expanded={!collapsed}
            onClick={() => setCollapsed((previous) => !previous)}
            className="flex h-7 w-7 items-center justify-center rounded-md text-zinc-500 transition-colors hover:bg-white/[0.08] hover:text-zinc-100"
          >
            <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round">
              {collapsed ? <path d="M3 8h10M8 3v10" /> : <path d="M3 8h10" />}
            </svg>
          </button>
          <button
            type="button"
            title="End session"
            aria-label="End session"
            onClick={() => void end()}
            className="flex h-7 w-7 items-center justify-center rounded-md text-zinc-500 transition-colors hover:bg-red-500 hover:text-white"
          >
            <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round">
              <path d="M4 4l8 8M12 4l-8 8" />
            </svg>
          </button>
        </div>
      </header>

      {/* Kept mounted while collapsed (just hidden), so the answers and their scroll position
          are still there when it opens again. */}
      <div className={`min-h-0 flex-1 overflow-y-auto ${collapsed ? 'hidden' : ''}`}>
        <div ref={content}>
          <div className="space-y-2 px-3 pt-2.5">
            {/* Only while there is something to say -- connecting, reconnecting, the model
                loading. Once connected the header's "Live" says it. */}
            {status ? (
              <p className="truncate font-mono text-[11px] leading-snug text-zinc-500" title={status}>
                {status}
              </p>
            ) : null}
            {fatal ? <Banner kind="error">{fatal}</Banner> : null}
            {notices.map((item) => (
              <Banner key={item.id} kind={item.level}>
                {item.text}
              </Banner>
            ))}
          </div>

          <div className="px-3 py-3">
            {answers.length === 0 ? (
              <div className="flex flex-col items-center justify-center px-6 py-4 text-center">
                <kbd className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 font-mono text-xs text-zinc-300">
                  {shortcut}
                </kbd>
                <p className="mt-3 text-sm text-zinc-400">
                  Press when you are asked something, or type your own question below. The
                  answer appears here as it is written.
                </p>
              </div>
            ) : (
              <ul className="space-y-3">
                {answers.map((answer, index) => (
                  <li key={answer.askId} className="group">
                    <AnswerView answer={answer} dimmed={index > 0} />
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>

      {/* A question of your own, sent in place of "What should I say?" by Send, the Ask button
          or the ask key. Hidden with the rest of the window when it is collapsed. */}
      <form
        ref={footer}
        onSubmit={sendDraft}
        className={`flex shrink-0 items-center gap-1.5 border-t border-white/[0.06] px-2.5 py-2 ${
          collapsed ? 'hidden' : ''
        }`}
      >
        <input
          value={draft}
          onChange={(event) => editDraft(event.target.value)}
          placeholder="Type a question to ask instead…"
          aria-label="Your question"
          maxLength={2000}
          className="h-7 min-w-0 flex-1 rounded-lg border border-white/10 bg-white/[0.04] px-2.5 text-[13px] text-zinc-100 placeholder:text-zinc-600 focus:border-accent-500/60 focus:outline-none"
        />
        <Button type="submit" variant="primary" size="sm" disabled={connection !== 'open' || !draft.trim()}>
          Send
        </Button>
      </form>
    </div>
  )
}

/**
 * Move the window by pressing anywhere on it and dragging -- not just the header.
 *
 * Presses on a button, a link or a field are left alone, and so is one on a scrollbar, so
 * those still work. The page is not text-selectable, since a press-and-drag on an answer now
 * moves the window.
 */
function useWindowDrag() {
  const dragging = useRef(false)
  const frame = useRef(0)

  const onPointerDown = (event: React.PointerEvent<HTMLElement>) => {
    if (event.button !== 0) return
    const target = event.target as HTMLElement
    if (target.closest('button, a, input, textarea, select, kbd')) return
    if (onScrollbar(target, event.clientX, event.clientY)) return
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    dragging.current = true
    window.ms.window.dragStart()
  }

  const onPointerMove = () => {
    if (!dragging.current || frame.current) return
    // One move per frame: pointer events can arrive far faster than the window can be moved.
    frame.current = requestAnimationFrame(() => {
      frame.current = 0
      if (dragging.current) window.ms.window.dragMove()
    })
  }

  const stop = (event: React.PointerEvent<HTMLElement>) => {
    if (!dragging.current) return
    dragging.current = false
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId)
    }
    window.ms.window.dragEnd()
  }

  return { onPointerDown, onPointerMove, onPointerUp: stop, onPointerCancel: stop }
}

/** Whether a press at (x, y) landed on the scrollbar of `target` or one of its ancestors. */
function onScrollbar(target: HTMLElement, x: number, y: number): boolean {
  for (let element: HTMLElement | null = target; element; element = element.parentElement) {
    if (element.scrollHeight > element.clientHeight || element.scrollWidth > element.clientWidth) {
      const rect = element.getBoundingClientRect()
      if (x >= rect.left + element.clientLeft + element.clientWidth) return true
      if (y >= rect.top + element.clientTop + element.clientHeight) return true
    }
  }
  return false
}

/**
 * One answer. `dimmed` for the older ones: their text is greyed until hovered. Done with text
 * colour rather than `opacity`, which on this see-through window would let the desktop show
 * through the card and its text.
 */
function AnswerView({ answer, dimmed = false }: { answer: Answer; dimmed?: boolean }) {
  const note = closingNote(answer)
  // The primary answer is still being written: shown after the pre-answer until its first words
  // arrive, and beside its label while it streams.
  const hasPrimary = answer.blocks.some((block) => block.stage === 'primary')
  const waitingForPrimary = answer.status === 'streaming' && !hasPrimary
  const quickText = dimmed ? 'text-zinc-500 group-hover:text-zinc-400' : 'text-zinc-400'
  const mainText = dimmed ? 'text-zinc-400 group-hover:text-zinc-100' : 'text-zinc-100'
  return (
    <article className="rounded-xl border border-white/[0.06] bg-zinc-900 p-3.5">
      <p className="mb-2 text-[11px] font-medium text-zinc-500">
        {new Date(answer.at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
      </p>
      {/* What the candidate typed, above what came back for it. Absent for a plain ask. */}
      {answer.question ? (
        <div className="mb-3 rounded-lg border border-accent-500/20 bg-accent-500/10 px-2.5 py-2">
          <p className="mb-0.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">You asked</p>
          <p className={`whitespace-pre-wrap text-sm leading-relaxed transition-colors ${mainText}`}>
            {answer.question}
          </p>
        </div>
      ) : null}
      {answer.status === 'thinking' ? <Spinner label="Thinking…" /> : null}
      {answer.blocks.map((block, index) => (
        <div key={`${block.stage}-${index}`} className="mb-3 last:mb-0">
          <p className="mb-1 flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-accent-400">
            {block.label}
            {block.stage === 'primary' && answer.status === 'streaming' ? (
              <span className="h-3 w-3 animate-spin rounded-full border-2 border-zinc-700 border-t-accent-400" aria-label="Writing" />
            ) : null}
          </p>
          {/* The pre-answer dimmer than the answer proper: it is scaffolding, true enough to
              say while waiting and abandoned once the real answer lands below it. Dim marks it
              as the thing to read *first* rather than the thing to read. `whitespace-pre-wrap`
              because the server's contract is one speakable sentence per line. */}
          <p
            className={`whitespace-pre-wrap leading-relaxed ${
              block.stage === 'quick' ? `text-sm ${quickText}` : `text-[15px] ${mainText}`
            } transition-colors`}
          >
            {block.text}
          </p>
        </div>
      ))}
      {waitingForPrimary ? (
        <div className="mt-1">
          <Spinner label="Thinking…" />
        </div>
      ) : null}
      {note ? (
        <p
          className="mt-2 text-[11px] text-amber-400/90"
          title={answer.reason ? REASON_HELP[answer.reason] : undefined}
        >
          {note}
        </p>
      ) : null}
    </article>
  )
}


/** Dev replay: the files are read by the main process, which is the only side with a disk. */
async function loadWavs(config: SessionConfig) {
  const [mic, speaker] = await Promise.all([
    config.wavMic ? window.ms.dev.readWav(config.wavMic) : undefined,
    config.wavSpeaker ? window.ms.dev.readWav(config.wavSpeaker) : undefined,
  ])
  return { mic, speaker, micDelayS: config.wavMicDelayS }
}
