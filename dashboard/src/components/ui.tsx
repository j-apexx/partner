/**
 * The small pieces every page uses: states, badges, times, errors, dialogs.
 *
 * One file rather than one per component. They are six to twenty lines each, they are only ever
 * used together, and splitting them would mean nine imports at the top of every page for no
 * reader's benefit.
 */

import { useEffect, useRef, type ReactNode } from 'react'

import { ApiError } from '../api/client'

// ------------------------------------------------------------------ states

export function Spinner({ label = 'Loading' }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-sm text-zinc-400">
      <span
        aria-hidden
        className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-zinc-600 border-t-indigo-400"
      />
      {label}
    </span>
  )
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="px-4 py-10 text-center text-sm text-zinc-500">{children}</div>
}

/**
 * Whatever went wrong, in the server's own words.
 *
 * The messages are written for whoever caused them -- a 503 from the admin API names the
 * command to run -- so they are shown verbatim rather than mapped onto something friendlier.
 */
export function ErrorNote({ error, className = '' }: { error: unknown; className?: string }) {
  if (!error) return null
  const api = error instanceof ApiError ? error : null
  return (
    <p
      role="alert"
      className={`rounded-md border border-red-900/60 bg-red-950/40 px-3 py-2 text-sm text-red-200 ${className}`}
    >
      {message(error)}
      {api?.code ? <span className="ml-2 font-mono text-xs text-red-300/70">{api.code}</span> : null}
    </p>
  )
}

export function message(error: unknown): string {
  if (error instanceof ApiError) return error.message
  if (error instanceof Error) return error.message || 'something went wrong'
  return 'something went wrong'
}

/** The server's `warnings` list: a configuration can turn answers off without being invalid. */
export function Warnings({ warnings }: { warnings: string[] }) {
  if (!warnings.length) return null
  return (
    <ul className="space-y-2">
      {warnings.map((warning) => (
        <li
          key={warning}
          className="rounded-md border border-amber-900/60 bg-amber-950/30 px-3 py-2 text-sm text-amber-200"
        >
          {warning}
        </li>
      ))}
    </ul>
  )
}

// ------------------------------------------------------------------ labels

const TONES = {
  neutral: 'border-zinc-700 bg-zinc-800/60 text-zinc-300',
  good: 'border-emerald-800 bg-emerald-950/50 text-emerald-300',
  warn: 'border-amber-800 bg-amber-950/40 text-amber-300',
  bad: 'border-red-900 bg-red-950/40 text-red-300',
  info: 'border-indigo-800 bg-indigo-950/40 text-indigo-300',
} as const

export type Tone = keyof typeof TONES

export function Badge({
  children,
  tone = 'neutral',
  title,
}: {
  children: ReactNode
  tone?: Tone
  title?: string
}) {
  return (
    <span
      title={title}
      className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-xs font-medium ${TONES[tone]}`}
    >
      {children}
    </span>
  )
}

/** A session its owner deleted from the desktop client: gone for them, kept for an admin. */
export function HiddenBadge({ at }: { at: string }) {
  return (
    <Badge
      tone="bad"
      title={`The owner deleted this session from the desktop client on ${new Date(at).toLocaleString()}. It is hidden from them and kept here until an admin deletes it.`}
    >
      deleted by user
    </Badge>
  )
}

/** An absolute timestamp, with the relative one as the hover. The absolute is the useful one
 * when you are comparing a dashboard against a log line. */
export function Time({ at, relative = false }: { at: string | null; relative?: boolean }) {
  if (!at) return <span className="text-zinc-600">—</span>
  const date = new Date(at)
  const absolute = date.toLocaleString()
  return (
    <time dateTime={at} title={relative ? absolute : ago(date)} className="whitespace-nowrap">
      {relative ? ago(date) : absolute}
    </time>
  )
}

export function ago(date: Date): string {
  const seconds = (Date.now() - date.getTime()) / 1000
  const units: [number, string][] = [
    [60, 'second'],
    [60, 'minute'],
    [24, 'hour'],
    [7, 'day'],
    [4.345, 'week'],
    [12, 'month'],
  ]
  let value = seconds
  for (const [size, name] of units) {
    if (Math.abs(value) < size) return plural(Math.round(value), name)
    value /= size
  }
  return plural(Math.round(value), 'year')
}

function plural(value: number, unit: string): string {
  const rounded = Math.abs(value)
  const suffix = rounded === 1 ? '' : 's'
  return value < 0 ? `in ${rounded} ${unit}${suffix}` : `${rounded} ${unit}${suffix} ago`
}

export function duration(from: string, to: string | null): string {
  if (!to) return '—'
  const seconds = (new Date(to).getTime() - new Date(from).getTime()) / 1000
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`
  if (seconds < 90) return `${seconds.toFixed(1)} s`
  const minutes = Math.floor(seconds / 60)
  return `${minutes}m ${Math.round(seconds % 60)}s`
}

// ------------------------------------------------------------------ dialogs

/**
 * A modal, as a real `<dialog>`.
 *
 * Which buys the focus trap, the backdrop, Escape, and `aria-modal` from the platform instead
 * of from three hooks and a portal.
 */
export function Modal({
  title,
  onClose,
  children,
  wide = false,
}: {
  title: string
  onClose: () => void
  children: ReactNode
  /** For reading long text, such as prompts. */
  wide?: boolean
}) {
  const ref = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    const dialog = ref.current
    dialog?.showModal()
    return () => dialog?.close()
  }, [])

  return (
    <dialog
      ref={ref}
      onCancel={(event) => {
        event.preventDefault()
        onClose()
      }}
      // The backdrop closes it, but only the backdrop: a click inside must not.
      onClick={(event) => {
        if (event.target === ref.current) onClose()
      }}
      className={`w-full ${wide ? 'max-w-3xl' : 'max-w-lg'} rounded-lg border border-zinc-800 bg-zinc-900 p-0 text-zinc-100 backdrop:bg-black/60`}
    >
      <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3">
        <h2 className="text-sm font-semibold">{title}</h2>
        <button type="button" onClick={onClose} className="btn-ghost px-2 py-1" aria-label="Close">
          ✕
        </button>
      </div>
      <div className="px-5 py-4">{children}</div>
    </dialog>
  )
}

export function Confirm({
  title,
  confirmLabel,
  pending,
  error,
  onConfirm,
  onClose,
  children,
}: {
  title: string
  confirmLabel: string
  pending?: boolean
  error?: unknown
  onConfirm: () => void
  onClose: () => void
  children: ReactNode
}) {
  return (
    <Modal title={title} onClose={onClose}>
      <div className="space-y-4">
        <div className="space-y-2 text-sm text-zinc-300">{children}</div>
        <ErrorNote error={error} />
        <div className="flex justify-end gap-2">
          <button type="button" className="btn-ghost" onClick={onClose} disabled={pending}>
            Cancel
          </button>
          <button type="button" className="btn-danger" onClick={onConfirm} disabled={pending}>
            {pending ? 'Working…' : confirmLabel}
          </button>
        </div>
      </div>
    </Modal>
  )
}

// ------------------------------------------------------------------ layout bits

export function PageHeader({
  title,
  description,
  children,
}: {
  title: string
  description?: ReactNode
  children?: ReactNode
}) {
  return (
    <header className="flex flex-wrap items-start justify-between gap-3">
      <div>
        <h1 className="text-lg font-semibold text-zinc-100">{title}</h1>
        {description ? <p className="mt-1 max-w-3xl text-sm text-zinc-400">{description}</p> : null}
      </div>
      <div className="flex items-center gap-2">{children}</div>
    </header>
  )
}

export function Field({
  label,
  hint,
  children,
}: {
  label: string
  hint?: ReactNode
  children: ReactNode
}) {
  return (
    <label className="block space-y-1">
      <span className="label">{label}</span>
      {children}
      {hint ? <span className="block text-xs text-zinc-500">{hint}</span> : null}
    </label>
  )
}
