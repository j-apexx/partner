/**
 * The session overlay: answers, and nothing else.
 *
 * **No transcript on screen**, which is a deliberate subtraction from what the CLI shows. The
 * transcript is for the model, not for the candidate: reading it costs exactly the attention
 * that is supposed to be on the other person, and the thing you actually need -- the answer --
 * scrolls away underneath it. It is still accumulated (see `shared/transcript.ts`), because an
 * ask against a server with no transcript store has to carry one.
 * When it is wanted, the Caption button opens it in a window of its own (`Captions.tsx`).
 *
 * What is on screen, top to bottom: a header (Live, then Ask, Answer from the screen, Capture
 * the screen with its queue count, Caption, screen-share hiding, smaller and larger text,
 * collapse and the X that ends the session), a
 * status line while connecting, the answers -- newest first, because the one you are reading is
 * the one that just arrived -- and at the bottom a field for typing a question of your own, sent
 * in place of "What should I say?".
 *
 * **The capture queue.** Capture (its button or its key) takes a screenshot and keeps it here,
 * in this window, without asking anything; the header shows how many are waiting. The next
 * screen ask sends all of them, in the order taken, in place of a fresh screenshot, and the
 * server reads them together -- a diagram too big for one screen scrolled through part by part,
 * a problem across pages, the files of a project -- to explain, solve or complete it.
 *
 * Each answer is laid out as the CLI lays it out: the pre-answer labelled and dimmer, the answer
 * proper labelled below it, and a closing note when there is something to say -- a truncation,
 * a failure, or "that's the whole answer" when the bridge turned out to be enough.
 *
 * **Shared sessions.** A signed-in host's session can be joined by its id, which the link button
 * copies; while anyone is joined, a people icon in the header counts them. The same window is
 * the guest's, opened by joining from the dashboard: it streams no audio, shows the host's
 * captions and answers as they are written, and hands what is pressed -- ask, answer from the
 * screen, capture, clear, larger and smaller text, hiding from screen sharing -- to the host's
 * window to do, as if pressed there. The caption window and collapsing stay the guest's own. See
 * `shared/share.ts`.
 *
 * **Chat.** On a shared session, the speech bubble swaps the answers for a chat between the host
 * and everyone joined, and the field at the bottom writes to it instead of asking. A message that
 * arrives while the answers are showing counts on the bubble's badge and shows briefly as a
 * notice, so a host mid-interview sees "mention the migration" without having to look for it.
 * Every message comes back from the server, the sender's own included, so all windows agree.
 */

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { type Answer, appendDelta, closingNote, endAnswer, openAnswer, REASON_HELP } from '@shared/answers'
import { formatAccelerator, type HotkeyAction, type Hotkeys } from '@shared/hotkeys'
import {
  MAX_CHAT_CHARS,
  MAX_SCREEN_IMAGES,
  type ChatMessage,
  type GuestAction,
  type GuestInfo,
  type HostState,
} from '@shared/protocol'
import { answerFromShared, askerName, isMine, mergeChat, unseenFinals } from '@shared/share'
import type { SessionConfig } from '@shared/types'

import { startCapture, type Capture } from '../audio/capture'
import { StreamSession, type ConnectionState } from '../stream/client'
import { GuestSession } from '../stream/guest'
import { Markdown } from '../Markdown'
import { Banner, Button, Dot, Spinner, messageOf, platform } from '../ui'

/**
 * The answers' text size, set with the header's - and + and remembered across sessions. It is
 * the answer proper's size: what you typed matches it, and the pre-answer is a pixel smaller,
 * as it is dimmer.
 */
const FONT_KEY = 'ms.session.fontSize'
const FONT_DEFAULT = 15
const FONT_MIN = 11
const FONT_MAX = 28
const FONT_STEP = 1

function storedFontSize(): number {
  try {
    const value = Number(localStorage.getItem(FONT_KEY))
    if (value >= FONT_MIN && value <= FONT_MAX) return value
  } catch {
    // Storage unavailable: the default is fine.
  }
  return FONT_DEFAULT
}

/** One screenshot in the capture queue. */
interface Shot {
  id: number
  image: string
}

interface Notice {
  id: number
  level: 'info' | 'warning' | 'error'
  text: string
}

/** What a guest's window shows when the session is over, or it could not join. */
const ENDED_DEFAULT = 'This session can no longer be joined.'

/** How much of a chat message the notice for it shows. */
const CHAT_PREVIEW_CHARS = 140

/** What the window's body shows: the answers, or on a shared session the chat. */
type View = 'answers' | 'chat'

export function Session() {
  const [status, setStatus] = useState('connecting to the server')
  // Host or guest, once the config is read. Refs for the listeners registered once.
  const [role, setRole] = useState<'host' | 'guest' | null>(null)
  const roleRef = useRef<'host' | 'guest' | null>(null)
  // The host's: this session's id, whether it can be joined, and who has.
  const [sessionId, setSessionId] = useState('')
  const [shareable, setShareable] = useState(false)
  const [guests, setGuests] = useState<GuestInfo[]>([])
  // The guest's: whose session, whether they are connected, what their capture queue holds, and
  // why the session is over once it is.
  const [hostName, setHostName] = useState<string | null>(null)
  const hostNameRef = useRef<string | null>(null)
  const [hostOnline, setHostOnline] = useState(true)
  const [hostCaptures, setHostCaptures] = useState(0)
  // Whether the host's windows are hidden from screen sharing: what a guest's monitor button
  // shows and switches. The ref is for the hotkey's listener.
  const [hostHidden, setHostHidden] = useState(false)
  const hostHiddenRef = useRef(false)
  const [ended, setEnded] = useState<string | null>(null)
  /** This guest's id, to tell its own asks from the others'. */
  const me = useRef<string | null>(null)
  /** The highest final number a guest has put in the caption window, so a rejoin adds only new ones. */
  const finalsSeen = useRef(0)
  const [connection, setConnection] = useState<ConnectionState>('connecting')
  const [answers, setAnswers] = useState<Answer[]>([])
  const [notices, setNotices] = useState<Notice[]>([])
  const [fatal, setFatal] = useState<string | null>(null)
  // The session's hotkeys, as set on the settings page; empty until the config is read.
  const [hotkeys, setHotkeys] = useState<Hotkeys | null>(null)
  const keyOf = (action: HotkeyAction) => formatAccelerator(hotkeys?.[action] ?? '', platform)
  const shortcut = keyOf('ask')
  const screenShortcut = keyOf('askScreen')
  const captureShortcut = keyOf('capture')
  /** `label (keys)`, or the label alone when the action has no hotkey. */
  const withKey = (label: string, action: HotkeyAction) => {
    const keys = keyOf(action)
    return keys ? `${label} (${keys})` : label
  }
  // The capture queue, in the order taken; sent with the next screen ask. The ref is what the
  // key listeners and the ask read, since they are registered once.
  const [shots, setShots] = useState<Shot[]>([])
  const shotsRef = useRef<Shot[]>([])
  const shotId = useRef(0)
  // Collapsed: only the header shows, and the window shrinks to it.
  const [collapsed, setCollapsed] = useState(false)
  const [captionsOpen, setCaptionsOpen] = useState(false)
  // Whether this window and the caption window are kept out of the meeting's screen share.
  // Remembered across sessions; read from the settings on open.
  const [hiddenFromSharing, setHiddenFromSharing] = useState(false)
  // The same, for the hotkey's listener, which is registered once.
  const hiddenRef = useRef(false)
  // The answers' text size; see FONT_KEY.
  const [fontSize, setFontSize] = useState(storedFontSize)
  // The same, for the shared state sent when the socket opens.
  const fontSizeRef = useRef(fontSize)
  // The answers or the chat, and refs to both for the listeners registered once.
  const [view, setView] = useState<View>('answers')
  const viewRef = useRef<View>('answers')
  const collapsedRef = useRef(false)
  // The shared session's chat, oldest first; how many arrived while it was not showing; and
  // what is being written to it.
  const [chat, setChat] = useState<ChatMessage[]>([])
  const [unread, setUnread] = useState(0)
  const [chatDraft, setChatDraft] = useState('')
  // A question typed at the bottom of the window, sent in place of "What should I say?".
  const [draft, setDraft] = useState('')
  // The same text, for the ask key's listener, which is registered once and would otherwise
  // only ever see the box as it was then.
  const draftRef = useRef('')

  const stream = useRef<StreamSession | null>(null)
  const guest = useRef<GuestSession | null>(null)
  // A host does a guest's action with the handlers below, which are declared after the effect
  // that opens the socket: so it is called through this.
  const onGuestAction = useRef<(action: GuestAction) => void>(() => undefined)
  const capture = useRef<Capture | null>(null)
  const noticeId = useRef(0)
  const header = useRef<HTMLElement | null>(null)
  const scroller = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    void window.ms.settings.get().then((settings) => {
      hiddenRef.current = settings.hideFromSharing
      setHiddenFromSharing(settings.hideFromSharing)
    })
  }, [])

  const applyHiddenFromSharing = useCallback((value: boolean) => {
    hiddenRef.current = value
    void window.ms.window.setHiddenFromSharing(value).then((hidden) => {
      hiddenRef.current = hidden
      setHiddenFromSharing(hidden)
    })
  }, [])

  const toggleHiddenFromSharing = useCallback(() => {
    // A guest's switches the host's windows, and shows their state once the host has done it.
    if (roleRef.current === 'guest') {
      guest.current?.action('hide_from_sharing', undefined, !hostHiddenRef.current)
      return
    }
    applyHiddenFromSharing(!hiddenRef.current)
  }, [applyHiddenFromSharing])

  useLayoutEffect(() => {
    window.ms.window.setCollapsed(collapsed)
  }, [collapsed])

  // A new answer goes in at the top, so the list scrolls up to it -- smoothly, so it reads as
  // the list moving rather than the page jumping. Keyed on the newest answer, not on every
  // streamed word, so reading an older answer is not interrupted while this one is written.
  const newest = answers[0]?.askId
  useEffect(() => {
    if (newest && viewRef.current === 'answers') scroller.current?.scrollTo({ top: 0, behavior: 'smooth' })
  }, [newest])

  // The chat reads the other way: oldest at the top, so it is scrolled to the newest at the
  // bottom when it opens and as messages arrive. The answers open at their newest, the top.
  useEffect(() => {
    viewRef.current = view
    collapsedRef.current = collapsed
    if (view === 'chat' && !collapsed) setUnread(0)
  }, [view, collapsed])
  useEffect(() => {
    const element = scroller.current
    if (!element) return
    element.scrollTo({ top: view === 'chat' ? element.scrollHeight : 0 })
  }, [view])
  useEffect(() => {
    const element = scroller.current
    if (element && viewRef.current === 'chat') element.scrollTo({ top: element.scrollHeight, behavior: 'smooth' })
  }, [chat.length])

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

    // A chat message as it arrives. Someone else's, while the chat is not showing, counts on the
    // bubble and shows as a notice.
    const receiveChat = (message: ChatMessage) => {
      setChat((previous) => mergeChat(previous, [message]))
      if (isMine(message, roleRef.current, me.current)) return
      if (viewRef.current === 'chat' && !collapsedRef.current) return
      setUnread((count) => count + 1)
      const text =
        message.text.length > CHAT_PREVIEW_CHARS ? `${message.text.slice(0, CHAT_PREVIEW_CHARS)}…` : message.text
      notice('info', `${message.from.name}: ${text}`)
    }

    const run = async () => {
      let config: SessionConfig
      try {
        config = await window.ms.session.config()
      } catch (cause) {
        setFatal(messageOf(cause))
        return
      }
      if (cancelled) return
      setHotkeys(config.hotkeys)
      roleRef.current = config.role
      setRole(config.role)
      setSessionId(config.sessionId)
      if (config.role === 'guest') {
        joinAsGuest(config)
        return
      }

      const session = new StreamSession(
        config,
        {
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
          },
          transcript: (kind, source, text, start, end) =>
            window.ms.captions.push({ kind, source, text, start, end }),
          shareable: setShareable,
          guests: setGuests,
          guestAction: (action) => onGuestAction.current(action),
          chat: receiveChat,
          // What was said while this window was away; nothing to count, it is merged in.
          chatHistory: (messages) => setChat((previous) => mergeChat(previous, messages)),
        },
        // Only a screen ask (its own key or button) sends the screen with it.
        { captureScreen: () => window.ms.screen.capture() },
      )
      stream.current = session
      // What its guests are shown, from the start: the effect below keeps it up to date.
      session.shareState({
        font_size: fontSizeRef.current,
        captures: shotsRef.current.length,
        hidden_from_sharing: hiddenRef.current,
      })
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

    // The guest's window: no audio, and the host's session on screen instead of its own.
    const joinAsGuest = (config: SessionConfig) => {
      hostNameRef.current = config.hostName
      setHostName(config.hostName)
      setStatus('joining the session')
      const pushFinal = (source: number, text: string, start: number, end: number, n?: number) => {
        if (n !== undefined) {
          if (n <= finalsSeen.current) return
          finalsSeen.current = n
        }
        window.ms.captions.push({ kind: 'final', source, text, start, end })
      }
      const session = new GuestSession(config, {
        status: setStatus,
        notice,
        connection: setConnection,
        joined: (snapshot) => {
          me.current = snapshot.you.id
          hostNameRef.current = snapshot.host.name
          setHostName(snapshot.host.name)
          setHostOnline(snapshot.host.online)
          applyHostState(snapshot.state)
          // Replaces what was on screen: after a rejoin, this is everything, newer included.
          setAnswers(snapshot.answers.map((shared) => answerFromShared(shared, me.current, snapshot.host.name)))
          for (const final of unseenFinals(snapshot.finals, finalsSeen.current)) {
            pushFinal(final.source, final.text, final.start, final.end, final.n)
          }
          for (const partial of snapshot.partials) {
            window.ms.captions.push({ kind: 'partial', ...partial })
          }
          setChat((previous) => mergeChat(previous, snapshot.chat ?? []))
        },
        host: setHostOnline,
        hostState: applyHostState,
        open: (askId, at, question, askedBy) => {
          // Opened for everyone, so the guest who asked sees it open as the host does.
          setCollapsed(false)
          setAnswers((previous) => [
            openAnswer(askId, at, question, askerName(askedBy, me.current, hostNameRef.current)),
            ...previous.filter((answer) => answer.askId !== askId),
          ])
        },
        delta: (askId, stage, text) =>
          setAnswers((previous) =>
            previous.map((answer) => (answer.askId === askId ? appendDelta(answer, stage, text) : answer)),
          ),
        end: (askId, reason, quickOnly) =>
          setAnswers((previous) =>
            previous.map((answer) => (answer.askId === askId ? endAnswer(answer, reason, quickOnly) : answer)),
          ),
        transcript: (kind, source, text, start, end, n) => {
          if (kind === 'final') pushFinal(source, text, start, end, n)
          else window.ms.captions.push({ kind, source, text, start, end })
        },
        chat: receiveChat,
        ended: (text) => {
          setStatus('')
          setEnded(text || ENDED_DEFAULT)
        },
      })
      guest.current = session
      session.start()
    }

    // The host's text size, capture queue and screen-sharing switch, as a guest is shown them.
    const applyHostState = (state: HostState) => {
      if (typeof state.font_size === 'number') {
        setFontSize(Math.min(FONT_MAX, Math.max(FONT_MIN, state.font_size)))
      }
      setHostCaptures(typeof state.captures === 'number' ? state.captures : 0)
      hostHiddenRef.current = state.hidden_from_sharing === true
      setHostHidden(hostHiddenRef.current)
    }

    void run()
    return () => {
      cancelled = true
      void capture.current?.stop()
      void stream.current?.end()
      guest.current?.end()
    }
  }, [notice])

  const editDraft = (text: string) => {
    draftRef.current = text
    setDraft(text)
  }

  const resize = useCallback((step: number) => {
    // A guest's text is the host's: the host makes it bigger, and both windows follow.
    if (roleRef.current === 'guest') {
      guest.current?.action(step > 0 ? 'font_larger' : 'font_smaller')
      return
    }
    setFontSize((size) => Math.min(FONT_MAX, Math.max(FONT_MIN, size + step)))
  }, [])

  const replaceShots = useCallback((next: Shot[]) => {
    shotsRef.current = next
    setShots(next)
  }, [])

  // Capture: the screen into the queue, for the next screen ask. Nothing is asked, and the
  // window stays as it is -- collapsed, if it was -- with the header's count going up.
  const captureShot = useCallback(async () => {
    // A guest's capture is the host's screen, into the host's queue.
    if (roleRef.current === 'guest') {
      guest.current?.action('capture')
      return
    }
    if (shotsRef.current.length >= MAX_SCREEN_IMAGES) {
      notice('error', `${MAX_SCREEN_IMAGES} screenshots are waiting already: answer from them, or clear them`)
      return
    }
    const image = await window.ms.screen.capture().catch(() => null)
    if (!image) {
      notice('error', 'the screen could not be captured')
      return
    }
    // Read again after the capture: another may have landed while this one was being taken.
    if (shotsRef.current.length >= MAX_SCREEN_IMAGES) return
    shotId.current += 1
    replaceShots([...shotsRef.current, { id: shotId.current, image }])
  }, [notice, replaceShots])

  const clearShots = useCallback(() => {
    if (roleRef.current === 'guest') guest.current?.action('clear_captures')
    else replaceShots([])
  }, [replaceShots])

  // Every way of asking -- Send, the Ask buttons, the ask keys -- sends what is typed in the box
  // at the bottom, and "What should I say?" only when the box is empty. `fromScreen` is the
  // screen ask: the captured screenshots go with it, or a fresh one when none are waiting.
  // `forGuest` is a guest's ask, done here: its question in place of the box, which is left as
  // it is.
  const ask = useCallback((fromScreen: boolean = false, forGuest?: { guest: GuestInfo; question?: string }) => {
    // Opened on every ask, even one that is refused: the answer, or the notice saying why
    // there is none, is in the part a collapsed overlay hides.
    setCollapsed(false)
    // And on the answers, for an ask made here. One done for a guest leaves the chat open: the
    // host may be reading what that guest wrote.
    if (!forGuest) setView('answers')
    const typed = (forGuest ? forGuest.question?.trim() : draftRef.current.trim()) || undefined
    if (roleRef.current === 'guest') {
      // The host asks it; the answer opens here when the server says it has.
      const sent = guest.current?.action(fromScreen ? 'ask_screen' : 'ask', typed)
      if (sent && typed) {
        draftRef.current = ''
        setDraft('')
      }
      return
    }
    const queued = fromScreen ? shotsRef.current : []
    const session = stream.current
    const askId = session?.ask(
      typed,
      fromScreen,
      queued.map((shot) => shot.image),
      forGuest?.guest.id,
    )
    if (!askId) return
    // Sent, so spent -- unless the server reads no screens, and they were never sent.
    if (queued.length && session?.readsScreen) replaceShots([])
    setAnswers((previous) => [openAnswer(askId, Date.now(), typed, forGuest?.guest.name), ...previous])
    // Cleared only once it is sent: a refused ask (not connected, or a double press) keeps it.
    if (typed && !forGuest) {
      draftRef.current = ''
      setDraft('')
    }
  }, [replaceShots])

  // A guest pressed something: done here, as if it were pressed here.
  useEffect(() => {
    onGuestAction.current = (action) => {
      switch (action.action) {
        case 'ask':
        case 'ask_screen':
          ask(action.action === 'ask_screen', { guest: action.guest, question: action.question })
          break
        case 'capture':
          void captureShot()
          break
        case 'clear_captures':
          replaceShots([])
          break
        case 'font_larger':
          resize(FONT_STEP)
          break
        case 'font_smaller':
          resize(-FONT_STEP)
          break
        case 'hide_from_sharing':
          if (typeof action.hidden === 'boolean') applyHiddenFromSharing(action.hidden)
          break
      }
    }
  }, [applyHiddenFromSharing, ask, captureShot, replaceShots, resize])

  // What the guests are shown of this window, kept up to date.
  useEffect(() => {
    fontSizeRef.current = fontSize
    if (roleRef.current === 'host') {
      stream.current?.shareState({
        font_size: fontSize,
        captures: shots.length,
        hidden_from_sharing: hiddenFromSharing,
      })
    }
  }, [fontSize, shots.length, hiddenFromSharing])

  const copySessionId = () => {
    void window.ms.copy(sessionId).then(
      () => notice('info', 'Session ID copied. Whoever joins with it sees this session and can ask from it.'),
      () => notice('error', 'the session ID could not be copied'),
    )
  }

  const showGuests = () => {
    const names = guests.map((each) => each.name).join(', ')
    notice('info', `Joined: ${names}`)
  }

  const sendDraft = (event: React.FormEvent) => {
    event.preventDefault()
    if (draft.trim()) ask()
  }

  const sendChat = (event: React.FormEvent) => {
    event.preventDefault()
    const text = chatDraft.trim()
    if (!text) return
    const sent = roleRef.current === 'guest' ? guest.current?.chat(text) : stream.current?.chat(text)
    // Kept when it was not sent, to send again.
    if (sent) setChatDraft('')
  }

  // The bubble: the chat, opening the window if it is collapsed; pressed again, the answers.
  const toggleChat = () => {
    if (view === 'chat' && !collapsed) {
      setView('answers')
      return
    }
    setCollapsed(false)
    setView('chat')
  }

  // Whether the caption window is open, so the Caption button can show it.
  useEffect(() => {
    void window.ms.captions.isOpen().then(setCaptionsOpen, () => undefined)
    return window.ms.captions.onOpen(setCaptionsOpen)
  }, [])

  // The global shortcut, and the in-window key for when this window does happen to be focused.
  useEffect(() => {
    const offHotkey = window.ms.onHotkey((action) => {
      switch (action) {
        case 'ask':
          ask(false)
          break
        case 'askScreen':
          ask(true)
          break
        case 'capture':
          void captureShot()
          break
        case 'fontLarger':
          resize(FONT_STEP)
          break
        case 'fontSmaller':
          resize(-FONT_STEP)
          break
        case 'captions':
          window.ms.captions.toggle()
          break
        case 'collapse':
          setCollapsed((previous) => !previous)
          break
        case 'hideFromSharing':
          toggleHiddenFromSharing()
          break
      }
    })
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
      offHotkey()
      offShortcut()
      window.removeEventListener('keydown', onKey)
    }
  }, [ask, captureShot, resize, toggleHiddenFromSharing])

  const end = async () => {
    // A guest leaves; the host's session carries on.
    guest.current?.end()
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

  useEffect(() => {
    // A guest's is the host's size, not one to remember for its own sessions.
    if (roleRef.current === 'guest') return
    try {
      localStorage.setItem(FONT_KEY, String(fontSize))
    } catch {
      // Not remembered for the next session, which is all this costs.
    }
  }, [fontSize])

  const isGuest = role === 'guest'
  // A guest can act only while the host is there to do it, and not once the session is over.
  const canAct = connection === 'open' && (!isGuest || (hostOnline && !ended))
  // Chat is for a shared session. A guest's goes on while the host is reconnecting.
  const chatAvailable = isGuest || shareable
  const canChat = chatAvailable && connection === 'open' && !ended
  const chatting = view === 'chat' && chatAvailable
  // A host whose session stops being shared (a reconnect to a server that does not) is put back
  // on the answers, so nothing is left counting toward a chat it cannot see.
  useEffect(() => {
    if (!chatAvailable) setView('answers')
  }, [chatAvailable])
  const tone = ended
    ? 'off'
    : connection === 'open'
      ? isGuest && !hostOnline
        ? 'busy'
        : 'ok'
      : connection === 'connecting'
        ? 'busy'
        : 'off'
  const headline = ended
    ? 'Session ended'
    : connection === 'open'
      ? isGuest
        ? hostOnline
          ? `Joined ${hostName ?? 'a session'}`
          : 'Host offline'
        : 'Live'
      : connection === 'connecting'
        ? isGuest
          ? 'Joining'
          : 'Connecting'
        : 'Offline'
  // The capture queue: this window's own, or on a guest the host's, by its count.
  const captures = isGuest ? hostCaptures : shots.length
  const whose = isGuest ? "the host's" : 'the'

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
          <p className="truncate text-[13px] font-medium text-zinc-200">{headline}</p>
        </div>
        <div className="flex items-center gap-0.5">
          <IconButton
            label={shortcut ? `Ask (${shortcut})` : 'Ask'}
            tone="primary"
            onClick={() => ask(false)}
            disabled={!canAct}
          >
            {/* A spark: answer now. */}
            <path d="M8 1.75l1.55 4.2 4.2 1.55-4.2 1.55L8 13.25l-1.55-4.2-4.2-1.55 4.2-1.55z" />
          </IconButton>
          <IconButton
            label={`${
              captures
                ? `Answer from ${whose} ${captures} captured ${captures === 1 ? 'screenshot' : 'screenshots'}`
                : `Answer from ${whose} screen`
            }${screenShortcut ? ` (${screenShortcut})` : ''}`}
            onClick={() => ask(true)}
            disabled={!canAct}
          >
            {/* A viewfinder: the four corners of the screen, and a spark in the middle. */}
            <path d="M2 5.25v-1.5c0-.97.78-1.75 1.75-1.75h1.5M10.75 2h1.5c.97 0 1.75.78 1.75 1.75v1.5M14 10.75v1.5c0 .97-.78 1.75-1.75 1.75h-1.5M5.25 14h-1.5C2.78 14 2 13.22 2 12.25v-1.5" />
            <path d="M8 5.25l.8 1.95 1.95.8-1.95.8L8 10.75l-.8-1.95-1.95-.8 1.95-.8z" />
          </IconButton>
          <IconButton
            label={`Capture ${whose} screen for the next screen answer${
              captureShortcut ? ` (${captureShortcut})` : ''
            }: ${captures} of ${MAX_SCREEN_IMAGES} waiting`}
            onClick={() => void captureShot()}
            disabled={captures >= MAX_SCREEN_IMAGES || (isGuest && !canAct)}
            badge={captures || undefined}
          >
            {/* A camera: the screen taken, kept for later. */}
            <path d="M2 5.75c0-.69.56-1.25 1.25-1.25h1.6l1-1.5h4.3l1 1.5h1.6c.69 0 1.25.56 1.25 1.25v6c0 .69-.56 1.25-1.25 1.25h-9.5C2.56 13 2 12.44 2 11.75z" />
            <circle cx="8" cy="8.5" r="2.25" />
          </IconButton>
          {captures ? (
            <button
              type="button"
              aria-label={`Clear ${whose} ${captures} captured ${captures === 1 ? 'screenshot' : 'screenshots'}`}
              onClick={clearShots}
              disabled={isGuest && !canAct}
              className="flex h-7 items-center rounded-md px-1 text-zinc-500 transition-colors hover:bg-white/[0.08] hover:text-zinc-100 disabled:pointer-events-none disabled:opacity-40"
            >
              <svg
                viewBox="0 0 16 16"
                width="11"
                height="11"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                aria-hidden="true"
              >
                <path d="M4.5 4.5l7 7M11.5 4.5l-7 7" />
              </svg>
            </button>
          ) : null}
          <IconButton
            label={withKey(captionsOpen ? 'Close the caption window' : 'Open the caption window', 'captions')}
            pressed={captionsOpen}
            onClick={() => window.ms.captions.toggle()}
          >
            {/* Closed captions: "CC" in a box. */}
            <rect x="1.75" y="3.25" width="12.5" height="9.5" rx="1.75" />
            <path d="M7 6.4a1.7 1.7 0 1 0 0 3.2M11.5 6.4a1.7 1.7 0 1 0 0 3.2" />
          </IconButton>
          <IconButton
            label={withKey(
              isGuest
                ? hostHidden
                  ? "The host's session and caption windows are hidden from screen sharing and the taskbar. Click to show them"
                  : "The host's session and caption windows are visible in screen sharing and the taskbar. Click to hide them"
                : hiddenFromSharing
                  ? 'Session and caption windows hidden from screen sharing and the taskbar. Click to show them'
                  : 'Session and caption windows visible in screen sharing and the taskbar. Click to hide them',
              'hideFromSharing',
            )}
            pressed={isGuest ? hostHidden : hiddenFromSharing}
            onClick={toggleHiddenFromSharing}
            disabled={isGuest && !canAct}
          >
            {/* A monitor, struck through while the windows are kept off it. */}
            <rect x="1.75" y="2.5" width="12.5" height="8.5" rx="1.5" />
            <path d="M5.5 13.75h5M8 11v2.75" />
            {(isGuest ? hostHidden : hiddenFromSharing) ? <path d="M2 1.5l12 12" /> : null}
          </IconButton>
          <IconButton
            label={withKey(`Smaller text, now ${fontSize}px`, 'fontSmaller')}
            onClick={() => resize(-FONT_STEP)}
            disabled={fontSize <= FONT_MIN}
          >
            {/* A small "A" and a minus. */}
            <path d="M1.75 12.5L4.5 5.5l2.75 7M2.85 10h3.3M9.75 9h4.5" />
          </IconButton>
          <IconButton
            label={withKey(`Larger text, now ${fontSize}px`, 'fontLarger')}
            onClick={() => resize(FONT_STEP)}
            disabled={fontSize >= FONT_MAX}
          >
            {/* A small "A" and a plus. */}
            <path d="M1.75 12.5L4.5 5.5l2.75 7M2.85 10h3.3M9.75 9h4.5M12 6.75v4.5" />
          </IconButton>
          <IconButton
            label={withKey(collapsed ? 'Expand' : 'Collapse', 'collapse')}
            expanded={!collapsed}
            onClick={() => setCollapsed((previous) => !previous)}
          >
            {collapsed ? <path d="M3 8h10M8 3v10" /> : <path d="M3 8h10" />}
          </IconButton>
          {/* The host's: copy the id a guest joins with. Only while the server shares it. */}
          {!isGuest && shareable ? (
            <IconButton label="Copy the session ID, for someone to join with" onClick={copySessionId}>
              {/* Two links of a chain. */}
              <path d="M6.75 9.25a2.5 2.5 0 0 0 3.54 0l2.12-2.12a2.5 2.5 0 0 0-3.54-3.54l-.7.7" />
              <path d="M9.25 6.75a2.5 2.5 0 0 0-3.54 0L3.59 8.87a2.5 2.5 0 0 0 3.54 3.54l.7-.7" />
            </IconButton>
          ) : null}
          {/* And who has: shown only while someone is joined, with how many. */}
          {!isGuest && guests.length ? (
            <IconButton
              label={`${guests.length} joined: ${guests.map((each) => each.name).join(', ')}`}
              pressed
              onClick={showGuests}
              badge={guests.length}
            >
              {/* Two people. */}
              <circle cx="6" cy="5.5" r="2.25" />
              <path d="M1.75 13c0-2.35 1.9-4 4.25-4s4.25 1.65 4.25 4" />
              <path d="M10.5 3.4a2.25 2.25 0 0 1 0 4.2M12 9.3c1.35.5 2.25 1.9 2.25 3.7" />
            </IconButton>
          ) : null}
          {/* The chat, on a shared session, with how many messages are unread. */}
          {chatAvailable ? (
            <IconButton
              label={
                chatting && !collapsed
                  ? 'Back to the answers'
                  : unread
                    ? `Chat: ${unread} unread ${unread === 1 ? 'message' : 'messages'}`
                    : 'Chat with everyone in this session'
              }
              pressed={chatting && !collapsed}
              onClick={toggleChat}
              badge={unread || undefined}
            >
              {/* A speech bubble. */}
              <path d="M2.25 4c0-.97.78-1.75 1.75-1.75h8c.97 0 1.75.78 1.75 1.75v5c0 .97-.78 1.75-1.75 1.75H7.25L4.5 13.25v-2.5H4c-.97 0-1.75-.78-1.75-1.75z" />
            </IconButton>
          ) : null}
          <IconButton
            label={isGuest ? 'Leave the session' : 'End session'}
            tone="danger"
            onClick={() => void end()}
          >
            <path d="M4 4l8 8M12 4l-8 8" />
          </IconButton>
        </div>
      </header>

      {/* Kept mounted while collapsed (just hidden), so the answers and their scroll position
          are still there when it opens again. */}
      <div ref={scroller} className={`min-h-0 flex-1 overflow-y-auto ${collapsed ? 'hidden' : ''}`}>
        {/* At least as tall as the scroll area, so the empty state can sit in its middle. */}
        <div className="flex min-h-full flex-col">
          <div className="space-y-2 px-3 pt-2.5">
            {/* Only while there is something to say -- connecting, reconnecting, the model
                loading. Once connected the header's "Live" says it. */}
            {status ? (
              <p className="truncate font-mono text-[11px] leading-snug text-zinc-500" title={status}>
                {status}
              </p>
            ) : null}
            {fatal ? <Banner kind="error">{fatal}</Banner> : null}
            {ended ? <Banner kind="info">{ended}</Banner> : null}
            {notices.map((item) => (
              <Banner key={item.id} kind={item.level}>
                {item.text}
              </Banner>
            ))}
          </div>

          <div className="flex flex-1 flex-col px-3 py-3">
            {chatting ? (
              chat.length === 0 ? (
                <div className="flex flex-1 flex-col items-center justify-center px-6 py-4 text-center">
                  <p className="text-sm text-zinc-400">
                    {isGuest
                      ? `Write to ${hostName ?? 'the host'} and everyone else who has joined.`
                      : guests.length
                        ? 'Write to everyone who has joined.'
                        : 'Nobody has joined yet. Copy the session ID with the link button for someone to join with.'}
                  </p>
                  <p className="mt-2 text-xs text-zinc-500">
                    Everyone in the session sees these messages, until it ends.
                  </p>
                </div>
              ) : (
                <ul className="mt-auto space-y-2">
                  {chat.map((message) => (
                    <ChatView
                      key={message.id}
                      message={message}
                      mine={isMine(message, role, me.current)}
                      fontSize={fontSize}
                    />
                  ))}
                </ul>
              )
            ) : answers.length === 0 ? (
              <div className="flex flex-1 flex-col items-center justify-center px-6 py-4 text-center">
                {shortcut ? (
                  <kbd className="mb-3 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 font-mono text-xs text-zinc-300">
                    {shortcut}
                  </kbd>
                ) : null}
                {isGuest ? (
                  <p className="mb-2 text-sm text-zinc-300">
                    You joined {hostName ? `${hostName}'s` : 'a'} session. What you ask is asked on their
                    window, from their transcript and their screen, and the answer appears on both.
                  </p>
                ) : null}
                <p className="text-sm text-zinc-400">
                  {shortcut ? 'Press when you are asked something' : 'Press Ask when you are asked something'}, or
                  type your own question below. The answer appears here as it is written.
                </p>
                {screenShortcut ? (
                  <p className="mt-2 text-xs text-zinc-500">
                    <kbd className="rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 font-mono text-[11px] text-zinc-300">
                      {screenShortcut}
                    </kbd>{' '}
                    answers from what is on your screen: a coding problem, code, a slide.
                  </p>
                ) : null}
                {captureShortcut ? (
                  <p className="mt-2 text-xs text-zinc-500">
                    <kbd className="rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 font-mono text-[11px] text-zinc-300">
                      {captureShortcut}
                    </kbd>{' '}
                    captures a screen for later, up to {MAX_SCREEN_IMAGES}: the next screen answer
                    reads them all together, for a diagram or a project too big for one screen.
                  </p>
                ) : null}
              </div>
            ) : (
              <ul className="space-y-3">
                {answers.map((answer, index) => (
                  <li key={answer.askId} className="group">
                    <AnswerView answer={answer} dimmed={index > 0} fontSize={fontSize} />
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>

      {/* A question of your own, sent in place of "What should I say?" by Send, the Ask button
          or the ask key -- or, with the chat showing, a message to everyone. Each keeps its own
          text. Hidden with the rest of the window when it is collapsed. */}
      <form
        onSubmit={chatting ? sendChat : sendDraft}
        className={`flex shrink-0 items-center gap-1.5 border-t border-white/[0.06] px-2.5 py-2 ${
          collapsed ? 'hidden' : ''
        }`}
      >
        {chatting ? (
          <input
            key="chat"
            value={chatDraft}
            onChange={(event) => setChatDraft(event.target.value)}
            placeholder="Message everyone in this session…"
            aria-label="Chat message"
            maxLength={MAX_CHAT_CHARS}
            autoFocus
            className="h-7 min-w-0 flex-1 rounded-lg border border-white/10 bg-white/[0.04] px-2.5 text-[13px] text-zinc-100 placeholder:text-zinc-600 focus:border-accent-500/60 focus:outline-none"
          />
        ) : (
          <input
            key="question"
            value={draft}
            onChange={(event) => editDraft(event.target.value)}
            placeholder="Type a question to ask instead…"
            aria-label="Your question"
            maxLength={2000}
            className="h-7 min-w-0 flex-1 rounded-lg border border-white/10 bg-white/[0.04] px-2.5 text-[13px] text-zinc-100 placeholder:text-zinc-600 focus:border-accent-500/60 focus:outline-none"
          />
        )}
        <Button
          type="submit"
          variant="primary"
          size="sm"
          disabled={chatting ? !canChat || !chatDraft.trim() : !canAct || !draft.trim()}
        >
          Send
        </Button>
      </form>
    </div>
  )
}

/**
 * One toolbar button: an icon, with its name as the accessible label. No hover tooltip: a
 * tooltip popping up over the answers mid-interview is a distraction, and it would show in a
 * screen share. `pressed` marks a switch that is on; `primary` is the one action the window is
 * for, marked by its colour alone.
 */
function IconButton({
  label,
  onClick,
  children,
  tone = 'default',
  pressed,
  expanded,
  disabled = false,
  badge,
}: {
  label: string
  onClick: () => void
  children: React.ReactNode
  tone?: 'default' | 'primary' | 'danger'
  pressed?: boolean
  expanded?: boolean
  disabled?: boolean
  /** A count in the corner, such as the screenshots waiting in the capture queue. */
  badge?: number
}) {
  const colours =
    tone === 'primary'
      ? 'text-accent-400 hover:bg-white/[0.08] hover:text-accent-300'
      : tone === 'danger'
        ? 'text-zinc-500 hover:bg-red-500 hover:text-white'
        : pressed
          ? 'bg-accent-500/20 text-accent-300 hover:bg-accent-500/30'
          : 'text-zinc-400 hover:bg-white/[0.08] hover:text-zinc-100'
  return (
    <button
      type="button"
      aria-label={label}
      aria-pressed={pressed}
      aria-expanded={expanded}
      disabled={disabled}
      onClick={onClick}
      className={`relative flex h-7 w-7 items-center justify-center rounded-md transition-colors disabled:pointer-events-none disabled:opacity-40 ${colours}`}
    >
      {badge ? (
        <span
          aria-hidden="true"
          className="absolute -right-0.5 -top-0.5 flex h-3.5 min-w-3.5 items-center justify-center rounded-full bg-accent-500 px-1 text-[9px] font-semibold leading-none text-white"
        >
          {badge}
        </span>
      ) : null}
      <svg
        viewBox="0 0 16 16"
        width="14"
        height="14"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        {children}
      </svg>
    </button>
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
function AnswerView({
  answer,
  dimmed = false,
  fontSize,
}: {
  answer: Answer
  dimmed?: boolean
  fontSize: number
}) {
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
        {/* On a shared session, an ask somebody else made. */}
        {answer.askedBy && !answer.question ? ` · asked by ${answer.askedBy}` : null}
      </p>
      {/* What the candidate typed, above what came back for it. Absent for a plain ask. */}
      {answer.question ? (
        <div className="mb-3 rounded-lg border border-accent-500/20 bg-accent-500/10 px-2.5 py-2">
          <p className="mb-0.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
            {answer.askedBy ? `${answer.askedBy} asked` : 'You asked'}
          </p>
          <p
            className={`whitespace-pre-wrap leading-relaxed transition-colors ${mainText}`}
            style={{ fontSize }}
          >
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
              as the thing to read *first* rather than the thing to read. Markdown, so an
              answer that writes code shows it as a code block. */}
          <Markdown
            text={block.text}
            className={`break-words leading-relaxed ${block.stage === 'quick' ? quickText : mainText} transition-colors`}
            style={{ fontSize: block.stage === 'quick' ? fontSize - 1 : fontSize }}
          />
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


/**
 * One chat message: who and when above it, yours on the right in the accent colour, everyone
 * else's on the left. The host's is marked as theirs on a guest's window.
 */
function ChatView({ message, mine, fontSize }: { message: ChatMessage; mine: boolean; fontSize: number }) {
  const time = new Date(message.at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  return (
    <li className={`flex flex-col ${mine ? 'items-end' : 'items-start'}`}>
      <p className="mb-0.5 px-1 text-[11px] font-medium text-zinc-500">
        {mine ? 'You' : message.from.name}
        {!mine && message.host ? ' · host' : ''} · {time}
      </p>
      <p
        className={`max-w-[85%] whitespace-pre-wrap break-words rounded-xl px-2.5 py-1.5 leading-snug text-zinc-100 ${
          mine ? 'bg-accent-500/20' : 'border border-white/[0.06] bg-zinc-900'
        }`}
        style={{ fontSize: Math.max(FONT_MIN, fontSize - 1) }}
      >
        {message.text}
      </p>
    </li>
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
