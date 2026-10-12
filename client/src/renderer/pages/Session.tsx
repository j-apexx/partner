/**
 * The session overlay: answers, and nothing else.
 *
 * **No transcript on screen**, which is a deliberate subtraction from what the CLI shows. The
 * transcript is for the model, not for the candidate: reading it costs exactly the attention
 * that is supposed to be on the other person, and the thing you actually need -- the answer --
 * scrolls away underneath it. It is still accumulated (see `shared/transcript.ts`), because an
 * ask against a server with no transcript store has to carry one.
 *
 * What is on screen, top to bottom: a draggable header with the Ask and End buttons, the status
 * line, and the answers -- newest first, because the one you are reading is the one that just
 * arrived.
 *
 * Each answer is laid out as the CLI lays it out: the pre-answer labelled and dimmer, the answer
 * proper labelled below it, and a closing note when there is something to say -- a truncation,
 * a failure, or "that's the whole answer" when the bridge turned out to be enough.
 */

import { useCallback, useEffect, useRef, useState } from 'react'

import { type Answer, appendDelta, closingNote, endAnswer, openAnswer, REASON_HELP } from '@shared/answers'
import { SOURCE_MIC, type Source } from '@shared/protocol'
import type { SessionConfig } from '@shared/types'

import { startCapture, type Capture } from '../audio/capture'
import { StreamSession, type ConnectionState } from '../stream/client'
import { Banner, Button, Spinner, messageOf } from '../ui'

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

  const stream = useRef<StreamSession | null>(null)
  const capture = useRef<Capture | null>(null)
  const noticeId = useRef(0)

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
    if (askId) setAnswers((previous) => [openAnswer(askId), ...previous])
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

  return (
    <div className="flex h-full flex-col">
      <header
        className="flex items-center justify-between gap-2 border-b border-slate-800 px-3 py-2"
        style={{ WebkitAppRegion: 'drag' } as React.CSSProperties}
      >
        <div className="min-w-0">
          <p className="truncate text-xs font-semibold text-slate-300">
            {connection === 'open' ? 'in session' : connection === 'connecting' ? 'connecting' : 'offline'}
            {capturing ? ` · ${capturing.map(sourceName).join(' + ')}` : ''}
          </p>
        </div>
        <div className="flex gap-2" style={{ WebkitAppRegion: 'no-drag' } as React.CSSProperties}>
          <Button variant="primary" onClick={ask} disabled={connection !== 'open'}>
            Ask
          </Button>
          <Button variant="danger" onClick={() => void end()}>
            End
          </Button>
        </div>
      </header>

      <div className="space-y-2 px-3 py-2">
        <p className="selectable font-mono text-[11px] leading-snug text-slate-500">{status}</p>
        {shortcutFailed ? (
          <Banner kind="warning">
            {shortcut} is already taken by something else, so the global shortcut is off. The Ask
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

      <div className="min-h-0 flex-1 overflow-y-auto px-3 pb-3">
        {answers.length === 0 ? (
          <p className="px-1 py-6 text-sm text-slate-500">
            Press <span className="font-mono text-slate-400">{shortcut}</span> when you are asked
            something, and the answer appears here as it is written.
          </p>
        ) : (
          <ul className="space-y-4">
            {answers.map((answer) => (
              <li key={answer.askId}>
                <AnswerView answer={answer} />
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  )
}

function AnswerView({ answer }: { answer: Answer }) {
  const note = closingNote(answer)
  return (
    <article className="selectable rounded border border-slate-800 bg-slate-950/60 p-3">
      <p className="mb-1 font-mono text-[10px] uppercase tracking-wide text-slate-600">
        {new Date(answer.at).toLocaleTimeString()}
      </p>
      {answer.status === 'thinking' ? <Spinner label="thinking…" /> : null}
      {answer.blocks.map((block, index) => (
        <div key={`${block.stage}-${index}`} className="mb-2 last:mb-0">
          <p className="font-mono text-[11px] font-semibold text-emerald-500">{block.label}</p>
          {/* The pre-answer dimmer than the answer proper: it is scaffolding, true enough to
              say while waiting and abandoned once the real answer lands below it. Dim marks it
              as the thing to read *first* rather than the thing to read. `whitespace-pre-wrap`
              because the server's contract is one speakable sentence per line. */}
          <p
            className={`whitespace-pre-wrap text-sm leading-relaxed ${
              block.stage === 'quick' ? 'text-emerald-200/70' : 'text-emerald-100'
            }`}
          >
            {block.text}
          </p>
        </div>
      ))}
      {note ? (
        <p
          className="mt-1 font-mono text-[11px] text-amber-400"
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
