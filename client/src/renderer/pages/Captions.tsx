/**
 * The live transcript, in its own window: what both sides said, as it is said.
 *
 * Kept out of the session window on purpose (see the note at the top of `Session.tsx`): it is
 * there when you want to check what was asked, and closed otherwise. The lines arrive from the
 * session window through the main process, which also keeps what was said before this window
 * opened.
 *
 * Consecutive lines from the same speaker run together into one paragraph, like subtitles. The
 * live caption -- the words still being recognised -- is shown dimmer at the end of its
 * speaker's paragraph until the settled text replaces it.
 */

import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'

import { EMPTY_CAPTIONS, applyCaption, expireCaptions } from '@shared/captions'
import { label } from '@shared/protocol'
import type { CaptionSnapshot } from '@shared/types'

const FONT_KEY = 'ms.captions.fontSize'
const FONT_DEFAULT = 18
const FONT_MIN = 12
const FONT_MAX = 40
const FONT_STEP = 2

const drag = { WebkitAppRegion: 'drag' } as CSSProperties
const noDrag = { WebkitAppRegion: 'no-drag' } as CSSProperties

function storedFontSize(): number {
  try {
    const value = Number(localStorage.getItem(FONT_KEY))
    if (value >= FONT_MIN && value <= FONT_MAX) return value
  } catch {
    // Storage unavailable: the default is fine.
  }
  return FONT_DEFAULT
}

interface Paragraph {
  source: number
  /**
   * The finals, kept as separate lines rather than joined into one string: each is rendered as
   * its own text node, so a new line appends a node instead of rewriting the paragraph -- which
   * would wipe out whatever the user had selected in it.
   */
  lines: string[]
  /** Live captions at the end of the paragraph, oldest first. */
  live: string[]
}

/** Finals grouped by speaker, with each live caption on the end of its speaker's last paragraph. */
function paragraphs(state: CaptionSnapshot): Paragraph[] {
  const out: Paragraph[] = []
  for (const final of state.finals) {
    const last = out[out.length - 1]
    if (last && last.source === final.source && !last.live.length) last.lines.push(final.text)
    else out.push({ source: final.source, lines: [final.text], live: [] })
  }
  for (const live of state.partials) {
    const last = out[out.length - 1]
    if (last && last.source === live.source) last.live.push(live.text)
    else out.push({ source: live.source, lines: [], live: [live.text] })
  }
  return out
}

export function Captions() {
  const [state, setState] = useState<CaptionSnapshot>(EMPTY_CAPTIONS)
  const [fontSize, setFontSize] = useState(storedFontSize)
  const scroller = useRef<HTMLDivElement | null>(null)
  // Follow new lines only while the view is at the bottom; scrolling up to reread stops it.
  const following = useRef(true)
  // Paused while the user is selecting text: scrolling would move it out from under them.
  const selecting = useRef(false)

  useEffect(() => {
    // Subscribe first: the snapshot already includes anything that arrives before it does.
    const off = window.ms.captions.onLine((line) => setState((previous) => applyCaption(previous, line)))
    void window.ms.captions.snapshot().then(setState, () => undefined)
    // A caption whose final was filtered out is never settled; let it go after a while.
    const timer = window.setInterval(() => setState((previous) => expireCaptions(previous)), 1000)
    return () => {
      off()
      window.clearInterval(timer)
    }
  }, [])

  useEffect(() => {
    try {
      localStorage.setItem(FONT_KEY, String(fontSize))
    } catch {
      // Not remembered across windows, which is all this costs.
    }
  }, [fontSize])

  // Released anywhere, including outside the text, ends a selection drag. A release can go
  // missing (the window losing focus mid-drag), so a move with no button held ends it too:
  // otherwise following would stay paused until the next click.
  useEffect(() => {
    const done = () => {
      selecting.current = false
    }
    const moved = (event: MouseEvent) => {
      if (event.buttons === 0) done()
    }
    window.addEventListener('mouseup', done)
    window.addEventListener('mousemove', moved)
    window.addEventListener('blur', done)
    return () => {
      window.removeEventListener('mouseup', done)
      window.removeEventListener('mousemove', moved)
      window.removeEventListener('blur', done)
    }
  }, [])

  useLayoutEffect(() => {
    const element = scroller.current
    if (element && following.current && !selecting.current && !hasSelectionIn(element)) {
      element.scrollTop = element.scrollHeight
    }
  }, [state, fontSize])

  const onScroll = () => {
    const element = scroller.current
    if (element) following.current = element.scrollHeight - element.scrollTop - element.clientHeight < 24
  }

  const resize = (step: number) =>
    setFontSize((size) => Math.min(FONT_MAX, Math.max(FONT_MIN, size + step)))

  const shown = paragraphs(state)

  return (
    <div className="flex h-full flex-col">
      <header
        className="flex h-9 shrink-0 select-none items-center justify-between border-b border-white/[0.06] pl-3"
        style={drag}
      >
        <span className="text-[12px] font-medium text-zinc-300">Transcript</span>
        <div className="flex h-full items-center" style={noDrag}>
          <span className="mr-1 w-7 text-center font-mono text-[11px] text-zinc-500">{fontSize}</span>
          <HeaderButton label="Smaller text" onClick={() => resize(-FONT_STEP)} disabled={fontSize <= FONT_MIN}>
            <path d="M3 8h10" />
          </HeaderButton>
          <HeaderButton label="Larger text" onClick={() => resize(FONT_STEP)} disabled={fontSize >= FONT_MAX}>
            <path d="M3 8h10M8 3v10" />
          </HeaderButton>
          <HeaderButton label="Close" danger onClick={() => window.ms.window.close()}>
            <path d="M4 4l8 8M12 4l-8 8" />
          </HeaderButton>
        </div>
      </header>

      <div
        ref={scroller}
        onScroll={onScroll}
        onMouseDown={(event) => {
          // A press on the scrollbar is not a selection, and Chromium sends no mouseup after
          // one: counting it stopped following for good once the user dragged back down.
          const element = event.currentTarget
          const x = event.clientX - element.getBoundingClientRect().left
          if (event.button === 0 && x < element.clientWidth) selecting.current = true
        }}
        // No scroll anchoring: following is done here, and the browser's own adjustments would
        // fight it as the live caption is rewritten.
        className="selectable min-h-0 flex-1 space-y-2 overflow-y-auto px-4 py-3 leading-snug [overflow-anchor:none]"
        style={{ fontSize }}
      >
        {shown.length === 0 ? (
          <p className="text-zinc-500" style={{ fontSize: Math.min(fontSize, 14) }}>
            Nothing said yet. Lines appear here as they are heard.
          </p>
        ) : (
          shown.map((paragraph, index) => (
            <p key={index} className="select-text text-zinc-100">
              <span
                className={`mr-2 font-semibold ${paragraph.source === 0 ? 'text-accent-400' : 'text-amber-300'}`}
              >
                {label(paragraph.source)}:
              </span>
              {paragraph.lines.map((line, lineIndex) => (
                // Each settled line eases in from the live caption's colour instead of
                // snapping, so the caption being replaced does not flash.
                <span key={lineIndex} className="caption-settle">
                  {lineIndex > 0 ? ' ' : ''}
                  {line}
                </span>
              ))}
              {paragraph.live.map((text, liveIndex) => (
                <span key={`live-${paragraph.lines.length + liveIndex}`} className="text-zinc-300">
                  {paragraph.lines.length || liveIndex ? ' ' : ''}
                  {text}
                </span>
              ))}
            </p>
          ))
        )}
      </div>
    </div>
  )
}

/** Whether the user has text selected inside `element`. */
function hasSelectionIn(element: HTMLElement): boolean {
  const selection = window.getSelection()
  return Boolean(
    selection && !selection.isCollapsed && selection.anchorNode && element.contains(selection.anchorNode),
  )
}

function HeaderButton({
  label: name,
  danger = false,
  disabled = false,
  onClick,
  children,
}: {
  label: string
  danger?: boolean
  disabled?: boolean
  onClick: () => void
  children: ReactNode
}) {
  return (
    <button
      type="button"
      title={name}
      aria-label={name}
      disabled={disabled}
      onClick={onClick}
      className={`flex h-full w-9 items-center justify-center text-zinc-400 transition-colors disabled:opacity-30 ${
        danger ? 'hover:bg-red-500 hover:text-white' : 'hover:bg-white/[0.08] hover:text-zinc-100'
      }`}
    >
      <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round">
        {children}
      </svg>
    </button>
  )
}
