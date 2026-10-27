/**
 * The interview, one turn per line, with what the grader picked out of it highlighted: strengths,
 * weaknesses, what was missed, and the interviewer's reaction. Clicking a line or a highlight
 * opens its question; opening a question scrolls here to it.
 */

import { useEffect, useMemo, useRef } from 'react'

import { segments, turnLines, type Mark } from '@shared/coach'
import type { CoachExchange } from '@shared/types'

import { HIGHLIGHT_LABELS, HIGHLIGHT_STYLES } from './parts'

export function TranscriptPanel({
  transcript,
  exchanges,
  selected,
  onSelect,
}: {
  transcript: string
  exchanges: CoachExchange[]
  selected: number | null
  onSelect: (idx: number) => void
}) {
  const lines = useMemo(() => turnLines(transcript), [transcript])

  // Which exchange each turn belongs to, and which turn opens it.
  const owner = useMemo(() => {
    const map = new Map<number, { idx: number; role: 'question' | 'answer' | 'reaction' }>()
    for (const e of exchanges) {
      for (const t of e.question_turns) map.set(t, { idx: e.idx, role: 'question' })
      for (const t of e.answer_turns) map.set(t, { idx: e.idx, role: 'answer' })
      if (e.reaction_turn !== null && !map.has(e.reaction_turn)) map.set(e.reaction_turn, { idx: e.idx, role: 'reaction' })
    }
    return map
  }, [exchanges])

  const marks = useMemo(() => {
    const out: (Mark & { comment: string })[] = []
    for (const e of exchanges) {
      for (const h of e.human?.highlights ?? []) {
        out.push({ start: h.start, end: h.end, kind: h.kind, ref: String(e.idx), comment: h.comment })
      }
      const span = e.human?.reaction.span
      if (span) {
        out.push({ start: span[0], end: span[1], kind: 'reaction', ref: String(e.idx), comment: e.human?.reaction.reading ?? '' })
      }
    }
    return out
  }, [exchanges])

  const lineRefs = useRef(new Map<number, HTMLDivElement>())
  useEffect(() => {
    if (selected === null) return
    const first = exchanges.find((e) => e.idx === selected)?.question_turns[0]
    if (first === undefined) return
    lineRefs.current.get(first)?.scrollIntoView({ block: 'center', behavior: 'smooth' })
  }, [selected, exchanges])

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-1 border-b border-white/[0.06] px-4 py-2 text-[11px] text-zinc-500">
        <span className="font-semibold uppercase tracking-wide">Transcript</span>
        {Object.entries(HIGHLIGHT_LABELS).map(([kind, label]) => (
          <span key={kind} className="flex items-center gap-1">
            <span className={`inline-block h-2.5 w-2.5 rounded-sm ${HIGHLIGHT_STYLES[kind]}`} />
            {label}
          </span>
        ))}
      </div>
      <div className="selectable min-h-0 flex-1 space-y-1 overflow-y-auto px-3 py-3 text-[13px] leading-relaxed">
        {lines.map((line) => {
          const belongs = owner.get(line.idx)
          const isSelected = belongs !== undefined && belongs.idx === selected
          const opens = belongs?.role === 'question' && exchanges.find((e) => e.idx === belongs.idx)?.question_turns[0] === line.idx
          return (
            <div
              key={line.idx}
              ref={(node) => {
                if (node) lineRefs.current.set(line.idx, node)
                else lineRefs.current.delete(line.idx)
              }}
              onClick={() => belongs && onSelect(belongs.idx)}
              className={`relative rounded-md py-1 pl-9 pr-2 transition-colors ${
                belongs ? 'cursor-pointer' : ''
              } ${isSelected ? 'bg-accent-500/[0.08] ring-1 ring-inset ring-accent-500/20' : belongs ? 'hover:bg-white/[0.03]' : ''}`}
            >
              {opens && belongs ? (
                <span className="absolute left-1.5 top-1.5 rounded bg-white/[0.06] px-1 font-mono text-[10px] text-zinc-400">
                  Q{belongs.idx + 1}
                </span>
              ) : null}
              {segments(transcript, line.start, line.end, marks).map((piece, i) => {
                // The label: coloured by speaker rather than highlighted.
                if (i === 0 && !piece.mark && piece.text.startsWith(`${line.speaker}:`)) {
                  const label = `${line.speaker}:`
                  return (
                    <span key={i}>
                      <span className={`font-semibold ${line.speaker === 'You' ? 'text-accent-300' : 'text-zinc-400'}`}>{label}</span>
                      <span className={line.speaker === 'You' ? 'text-zinc-100' : 'text-zinc-300'}>{piece.text.slice(label.length)}</span>
                    </span>
                  )
                }
                if (!piece.mark) {
                  return (
                    <span key={i} className={line.speaker === 'You' ? 'text-zinc-100' : 'text-zinc-300'}>
                      {piece.text}
                    </span>
                  )
                }
                const mark = piece.mark as Mark & { comment?: string }
                return (
                  <mark
                    key={i}
                    title={`${HIGHLIGHT_LABELS[mark.kind] ?? mark.kind}: ${mark.comment ?? ''}`}
                    onClick={(event) => {
                      event.stopPropagation()
                      onSelect(Number(mark.ref))
                    }}
                    className={`cursor-pointer rounded-sm px-0.5 underline decoration-dotted underline-offset-2 ${HIGHLIGHT_STYLES[mark.kind] ?? ''}`}
                  >
                    {piece.text}
                  </mark>
                )
              })}
            </div>
          )
        })}
      </div>
    </div>
  )
}
