/**
 * The handful of controls both windows use. Deliberately small: this app has three screens, and
 * a component library for three screens is more code to read than the screens themselves.
 */

import type { ButtonHTMLAttributes, ReactNode } from 'react'

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'ghost' | 'danger'
}

export function Button({ variant = 'ghost', className = '', ...rest }: ButtonProps) {
  const styles = {
    primary: 'bg-emerald-600 hover:bg-emerald-500 text-white border-emerald-500',
    ghost: 'bg-slate-800 hover:bg-slate-700 text-slate-100 border-slate-700',
    danger: 'bg-slate-800 hover:bg-red-900/60 text-red-300 border-slate-700',
  }[variant]
  return (
    <button
      {...rest}
      className={`rounded border px-3 py-1.5 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${styles} ${className}`}
    />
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
    <label className="block">
      <span className="mb-1 block text-xs font-semibold uppercase tracking-wide text-slate-400">
        {label}
      </span>
      {children}
      {hint ? <span className="mt-1 block text-xs text-slate-500">{hint}</span> : null}
    </label>
  )
}

export const inputStyles =
  'w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 ' +
  'placeholder:text-slate-600 focus:border-emerald-500 focus:outline-none'

/**
 * An error, as the server wrote it.
 *
 * The message is displayed verbatim on purpose: the server's `{code, message}` pairs are written
 * to be read by whoever caused them -- a 503 from a server with no database names the three
 * commands that fix it -- so inventing a friendlier sentence here would throw away the only
 * useful part.
 */
export function Banner({ kind, children }: { kind: 'error' | 'warning' | 'info'; children: ReactNode }) {
  const styles = {
    error: 'border-red-900 bg-red-950/60 text-red-200',
    warning: 'border-amber-900 bg-amber-950/50 text-amber-200',
    info: 'border-slate-700 bg-slate-800/60 text-slate-300',
  }[kind]
  return <div className={`selectable rounded border px-3 py-2 text-sm ${styles}`}>{children}</div>
}

export function Spinner({ label }: { label: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-sm text-slate-400">
      <span className="h-3 w-3 animate-spin rounded-full border-2 border-slate-600 border-t-emerald-400" />
      {label}
    </span>
  )
}

/** `Error` -> something to show. Keeps the server's message when there is one. */
export function messageOf(cause: unknown): string {
  return cause instanceof Error ? cause.message : String(cause)
}
