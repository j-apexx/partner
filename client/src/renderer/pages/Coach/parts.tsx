/** Small pieces the coach's pages share. */

import type { ReactNode } from 'react'

import { STEPS, stepOf } from '@shared/coach'
import type { CoachOverview, CoachStatus } from '@shared/types'

import { Card } from '../../ui'

/**
 * The questions the next round learns from, picked from either tab: the Prompt changes tab's
 * picker and the Questions tab's checkboxes are the same selection.
 */
export interface QuestionPick {
  picked: ReadonlySet<number>
  toggle: (idx: number) => void
  /** Pick every question, or none. */
  setAll: (on: boolean) => void
  /** The round the picks are for. */
  round: number
}

export const STATUS_TEXT: Record<CoachStatus, string> = {
  queued: 'Queued',
  running: 'Running',
  waiting: 'Waiting for you',
  paused: 'Paused',
  completed: 'Finished',
  failed: 'Failed',
  cancelled: 'Cancelled',
  interrupted: 'Interrupted',
}

export function StatusBadge({ status }: { status: CoachStatus }) {
  const tone = {
    queued: 'bg-white/[0.06] text-zinc-300',
    running: 'bg-accent-500/15 text-accent-300',
    waiting: 'bg-amber-500/15 text-amber-300',
    paused: 'bg-white/[0.06] text-zinc-300',
    completed: 'bg-emerald-500/15 text-emerald-300',
    failed: 'bg-red-500/15 text-red-300',
    cancelled: 'bg-white/[0.06] text-zinc-400',
    interrupted: 'bg-amber-500/10 text-amber-200',
  }[status]
  return (
    <span className={`inline-flex shrink-0 items-center gap-1.5 rounded-full px-2 py-0.5 text-[11px] font-semibold ${tone}`}>
      {status === 'running' ? <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-accent-400" /> : null}
      {STATUS_TEXT[status]}
    </span>
  )
}

/** A 1-10 score, coloured by band. */
export function Score({ value, label, title }: { value: number | null | undefined; label?: string; title?: string }) {
  if (value === null || value === undefined) return null
  const tone =
    value >= 8 ? 'text-emerald-300 bg-emerald-500/10' : value >= 6 ? 'text-zinc-200 bg-white/[0.06]' : value >= 4 ? 'text-amber-300 bg-amber-500/10' : 'text-red-300 bg-red-500/10'
  return (
    <span title={title} className={`inline-flex shrink-0 items-baseline gap-1 rounded-md px-1.5 py-0.5 font-mono text-[11px] ${tone}`}>
      {label ? <span className="font-sans text-[10px] uppercase tracking-wide opacity-70">{label}</span> : null}
      {formatScore(value)}
    </span>
  )
}

export function formatScore(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(1)
}

export function signed(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined) return '–'
  return `${value >= 0 ? '+' : ''}${value.toFixed(digits)}`
}

export function percent(value: number | null | undefined): string {
  if (value === null || value === undefined) return '–'
  return `${Math.round(value * 100)}%`
}

/** The run's progress through its phases. */
export function Stepper({ phase, status }: { phase: string; status: CoachStatus }) {
  const current = phase === 'done' ? STEPS.length : stepOf(phase)
  const stopped = status === 'failed' || status === 'cancelled' || status === 'interrupted'
  return (
    <ol className="flex items-center gap-1.5 overflow-x-auto text-[11px]">
      {STEPS.map((step, i) => {
        const done = i < current || (status === 'completed' && phase === 'done')
        const here = i === current && status !== 'completed'
        const spinning = here && status === 'running'
        const tone = done
          ? 'text-emerald-300'
          : here
            ? stopped
              ? 'text-amber-300'
              : status === 'waiting'
                ? 'text-amber-300'
                : 'text-accent-300'
            : 'text-zinc-600'
        return (
          <li key={step.title} className="flex shrink-0 items-center gap-1.5">
            {i > 0 ? <span className={`h-px w-4 ${done || here ? 'bg-white/20' : 'bg-white/[0.06]'}`} /> : null}
            <span className={`flex items-center gap-1 font-medium ${tone}`}>
              <span
                className={`relative flex h-4 w-4 items-center justify-center rounded-full text-[9px] ring-1 ring-inset ${
                  done ? 'bg-emerald-500/15 ring-emerald-500/30' : spinning ? 'ring-white/10' : here ? 'ring-current' : 'ring-white/10'
                }`}
              >
                {spinning ? (
                  <span
                    aria-hidden="true"
                    className="absolute inset-0 animate-spin rounded-full border-[1.5px] border-transparent border-t-current border-r-current motion-reduce:animate-none"
                  />
                ) : null}
                {done ? '✓' : i + 1}
              </span>
              {step.title}
            </span>
          </li>
        )
      })}
    </ol>
  )
}

export function Tabs<T extends string>({
  tabs,
  value,
  onChange,
}: {
  tabs: readonly { key: T; label: string; badge?: ReactNode }[]
  value: T
  onChange: (tab: T) => void
}) {
  return (
    <div className="flex shrink-0 gap-1 border-b border-white/[0.06] px-3" role="tablist">
      {tabs.map((tab) => (
        <button
          key={tab.key}
          type="button"
          role="tab"
          aria-selected={value === tab.key}
          onClick={() => onChange(tab.key)}
          className={`-mb-px flex items-center gap-1.5 border-b-2 px-2.5 py-2 text-[13px] font-medium transition-colors ${
            value === tab.key ? 'border-accent-400 text-zinc-100' : 'border-transparent text-zinc-500 hover:text-zinc-200'
          }`}
        >
          {tab.label}
          {tab.badge}
        </button>
      ))}
    </div>
  )
}

/** A heading inside a card. */
export function Label({ children }: { children: ReactNode }) {
  return <p className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-zinc-500">{children}</p>
}

export const HIGHLIGHT_STYLES: Record<string, string> = {
  strength: 'bg-emerald-500/20 text-emerald-100 decoration-emerald-400/60',
  weakness: 'bg-amber-500/20 text-amber-100 decoration-amber-400/60',
  missed: 'bg-red-500/20 text-red-100 decoration-red-400/60',
  reaction: 'bg-sky-500/15 text-sky-100 decoration-sky-400/60',
}

export const HIGHLIGHT_LABELS: Record<string, string> = {
  strength: 'Strength',
  weakness: 'Weakness',
  missed: 'Missed',
  reaction: 'Reaction',
}

export function BackButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={label}
      title={label}
      className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-zinc-400 transition-colors hover:bg-white/[0.08] hover:text-zinc-100"
    >
      <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="M10 3L5 8l5 5" />
      </svg>
    </button>
  )
}

/** One score with its label, in the row above an overview. */
export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="rounded-lg bg-white/[0.03] px-3 py-2 ring-1 ring-inset ring-white/[0.05]">
      <p className="text-[10.5px] uppercase tracking-wide text-zinc-500">{label}</p>
      <div className="mt-1 flex items-baseline gap-2">
        {value ?? <span className="text-zinc-600">–</span>}
        {hint ? <span className="text-[11px] text-zinc-500">{hint}</span> : null}
      </div>
    </div>
  )
}

/**
 * The read of a whole interview: the summary, who and what it was, the topics, and what went
 * well and badly. The coach's Overview tab shows it under its scores, and a past session's
 * Overview tab under the interview's overall score.
 */
export function OverviewBody({ overview }: { overview: CoachOverview }) {
  return (
    <>
      <Card className="space-y-2 px-4 py-3 text-[13px] leading-relaxed text-zinc-300">
        <p className="text-zinc-100">{overview.summary}</p>
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[12.5px]">
          <dt className="text-zinc-500">Role</dt>
          <dd>{overview.role}</dd>
          <dt className="text-zinc-500">Interview</dt>
          <dd>{overview.interview_type}</dd>
          <dt className="text-zinc-500">Interviewer</dt>
          <dd>{overview.interviewer_style}</dd>
          <dt className="text-zinc-500">How it went</dt>
          <dd>{overview.outcome_signals}</dd>
        </dl>
        {overview.topics.length ? (
          <div className="flex flex-wrap gap-1 pt-1">
            {overview.topics.map((topic) => (
              <span key={topic} className="rounded bg-white/[0.06] px-1.5 py-0.5 text-[11px] text-zinc-300">
                {topic}
              </span>
            ))}
          </div>
        ) : null}
      </Card>
      <div className="grid gap-3 md:grid-cols-2">
        <Card className="px-4 py-3">
          <Label>Went well</Label>
          <ul className="list-inside list-disc space-y-1 text-[12.5px] text-zinc-300 marker:text-emerald-400">
            {overview.went_well.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </Card>
        <Card className="px-4 py-3">
          <Label>Went badly</Label>
          <ul className="list-inside list-disc space-y-1 text-[12.5px] text-zinc-300 marker:text-amber-400">
            {overview.went_badly.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </Card>
      </div>
    </>
  )
}
