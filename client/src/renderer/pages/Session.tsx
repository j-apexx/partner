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
 * What is on screen, top to bottom: a draggable header with the Ask and End buttons, the status
 * line, and the answers -- newest first, because the one you are reading is the one that just
 * arrived.
 *
 * Each answer is laid out as the CLI lays it out: the pre-answer labelled and dimmer, the answer
 * proper labelled below it, and a closing note when there is something to say -- a truncation,
 * a failure, or "that's the whole answer" when the bridge turned out to be enough.
 */

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { type Answer, appendDelta, closingNote, endAnswer, openAnswer, REASON_HELP } from '@shared/answers'
import { SOURCE_MIC, type Source } from '@shared/protocol'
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
  const [capturing, setCapturing] = useState<Source[] | null>(null)
  const [fatal, setFatal] = useState<string | null>(null)
  const [shortcut, setShortcut] = useState<string>('')
  const [shortcutFailed, setShortcutFailed] = useState(false)
  // Collapsed: only the header shows, and the window shrinks to it.
  const [collapsed, setCollapsed] = useState(false)
  const [captionsOpen, setCaptionsOpen] = useState(false)

  const stream = useRef<StreamSession | null>(null)
  const capture = useRef<Capture | null>(null)
  const noticeId = useRef(0)
  const header = useRef<HTMLElement | null>(null)
  const content = useRef<HTMLDivElement | null>(null)

  // The window is as tall as what it shows: the header, plus the content's natural height
  // unless collapsed. Re-measured whenever the content changes size -- an answer streaming in,
  // a notice arriving or leaving -- and the main process caps it at the screen's bottom edge,
  // past which the content scrolls.
  useLayoutEffect(() => {
    const fit = () => {
      const top = header.current?.offsetHeight ?? 0
      const rest = collapsed ? 0 : (content.current?.offsetHeight ?? 0)
      window.ms.window.fitHeight(top + rest)
    }
    fit()
    if (collapsed || !content.current) return
    const observer = new ResizeObserver(fit)
    observer.observe(content.current)
    return () => observer.disconnect()
  }, [collapsed])

  const notice = useCallback((level: Notice['level'], text: string) => {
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
        end: (askId, reason, quickOnly) =>
          setAnswers((previous) =>
            previous.map((answer) =>
              answer.askId === askId ? endAnswer(answer, reason, quickOnly) : answer,
            ),
          ),
        transcript: (kind, source, text) => window.ms.captions.push({ kind, source, text }),
      })
      stream.current = session
      session.start()

      try {
        const wav = config.wavMic || config.wavSpeaker ? await loadWavs(config) : undefined
        capture.current = await startCapture({
          mic: config.captureMic,
          speaker: config.captureSpeaker,
          wav,
          onFrame: (source, pcm) => session.pushAudio(source, pcm),
          onRestart: (source) => session.noteSourceRestart(source),
          notice,
        })
        if (!cancelled) setCapturing(capture.current.active)
      } catch (cause) {
        // Nothing to transcribe means nothing to answer from, so this one is fatal -- said
        // plainly, with the End button still there to get back to the dashboard.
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

  const ask = useCallback(() => {
    const askId = stream.current?.ask()
    if (askId) {
      setAnswers((previous) => [openAnswer(askId), ...previous])
      // An answer is on its way; a collapsed overlay would hide it.
      setCollapsed(false)
    }
  }, [])

  // Whether the caption window is open, so the Transcript button can show it.
  useEffect(() => {
    void window.ms.captions.isOpen().then(setCaptionsOpen, () => undefined)
    return window.ms.captions.onOpen(setCaptionsOpen)
  }, [])

  // The global shortcut, and the in-window key for when this window does happen to be focused.
  useEffect(() => {
    const offAsk = window.ms.onAsk(ask)
    const offShortcut = window.ms.onShortcut((payload) => setShortcutFailed(!payload.registered))
    const onKey = (event: KeyboardEvent) => {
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

  const tone = connection === 'open' ? 'ok' : connection === 'connecting' ? 'busy' : 'off'

  return (
    <div className="flex h-full flex-col">
      <header
        ref={header}
        className={`flex h-11 shrink-0 items-center justify-between gap-2 pl-3 pr-1.5 ${
          collapsed ? '' : 'border-b border-white/[0.06]'
        }`}
        style={{ WebkitAppRegion: 'drag' } as React.CSSProperties}
      >
        <div className="flex min-w-0 items-center gap-2">
          <Dot tone={tone} />
          <p className="truncate text-[13px] font-medium text-zinc-200">
            {connection === 'open' ? 'Live' : connection === 'connecting' ? 'Connecting' : 'Offline'}
            {capturing ? (
              <span className="font-normal text-zinc-500"> · {capturing.map(sourceName).join(' + ')}</span>
            ) : null}
          </p>
        </div>
        <div className="flex items-center gap-1" style={{ WebkitAppRegion: 'no-drag' } as React.CSSProperties}>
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
          <Button variant="danger" size="sm" onClick={() => void end()}>
            End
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
        </div>
      </header>

      {/* Kept mounted while collapsed (just hidden), so the answers and their scroll position
          are still there when it opens again. */}
      <div className={`min-h-0 flex-1 overflow-y-auto ${collapsed ? 'hidden' : ''}`}>
        <div ref={content}>
          <div className="space-y-2 px-3 pt-2.5">
            <p className="selectable truncate font-mono text-[11px] leading-snug text-zinc-500" title={status}>
              {status}
            </p>
            {shortcutFailed ? (
              <Banner kind="warning">
                {shortcut} is already taken by another app, so the global shortcut is off. The Ask
                button still works.
              </Banner>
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
                  Press when you are asked something. The answer appears here as it is written.
                </p>
              </div>
            ) : (
              <ul className="space-y-3">
                {answers.map((answer, index) => (
                  <li key={answer.askId} className={index > 0 ? 'opacity-60 transition-opacity hover:opacity-100' : ''}>
                    <AnswerView answer={answer} />
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}

function AnswerView({ answer }: { answer: Answer }) {
  const note = closingNote(answer)
  return (
    <article className="selectable rounded-xl border border-white/[0.06] bg-zinc-900/70 p-3.5">
      <p className="mb-2 text-[11px] font-medium text-zinc-500">
        {new Date(answer.at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
      </p>
      {answer.status === 'thinking' ? <Spinner label="Thinking…" /> : null}
      {answer.blocks.map((block, index) => (
        <div key={`${block.stage}-${index}`} className="mb-3 last:mb-0">
          <p className="mb-1 text-[11px] font-semibold uppercase tracking-wider text-accent-400">{block.label}</p>
          {/* The pre-answer dimmer than the answer proper: it is scaffolding, true enough to
              say while waiting and abandoned once the real answer lands below it. Dim marks it
              as the thing to read *first* rather than the thing to read. `whitespace-pre-wrap`
              because the server's contract is one speakable sentence per line. */}
          <p
            className={`whitespace-pre-wrap leading-relaxed ${
              block.stage === 'quick' ? 'text-sm text-zinc-400' : 'text-[15px] text-zinc-100'
            }`}
          >
            {block.text}
          </p>
        </div>
      ))}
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

function sourceName(source: Source): string {
  return source === SOURCE_MIC ? 'you' : 'them'
}

/** Dev replay: the files are read by the main process, which is the only side with a disk. */
async function loadWavs(config: SessionConfig) {
  const [mic, speaker] = await Promise.all([
    config.wavMic ? window.ms.dev.readWav(config.wavMic) : undefined,
    config.wavSpeaker ? window.ms.dev.readWav(config.wavSpeaker) : undefined,
  ])
  return { mic, speaker, micDelayS: config.wavMicDelayS }
}
