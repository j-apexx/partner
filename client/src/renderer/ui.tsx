/**
 * The handful of controls both windows use. Deliberately small: this app has three screens, and
 * a component library for three screens is more code to read than the screens themselves.
 */

import { useEffect, useState, type ButtonHTMLAttributes, type CSSProperties, type ReactNode } from 'react'

/** The OS, as `process.platform` names it, for showing hotkeys the way its keyboard labels them. */
export const platform = /Mac/.test(navigator.userAgent)
  ? 'darwin'
  : /Windows/.test(navigator.userAgent)
    ? 'win32'
    : 'linux'

const drag = { WebkitAppRegion: 'drag' } as CSSProperties
const noDrag = { WebkitAppRegion: 'no-drag' } as CSSProperties

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'ghost' | 'subtle' | 'danger'
  size?: 'sm' | 'md' | 'lg'
}

export function Button({ variant = 'ghost', size = 'md', className = '', ...rest }: ButtonProps) {
  const styles = {
    primary: 'bg-accent-500 text-white shadow-sm shadow-accent-500/20 hover:bg-accent-400',
    ghost: 'bg-white/[0.06] text-zinc-100 hover:bg-white/[0.1]',
    subtle: 'text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-100',
    danger: 'text-zinc-400 hover:bg-red-500/10 hover:text-red-400',
  }[variant]
  const sizes = {
    sm: 'h-7 px-2.5 text-xs',
    md: 'h-8 px-3 text-sm',
    lg: 'h-10 px-4 text-sm',
  }[size]
  return (
    <button
      {...rest}
      className={`inline-flex items-center justify-center gap-1.5 rounded-lg font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500/60 disabled:pointer-events-none disabled:opacity-40 ${sizes} ${styles} ${className}`}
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
      <span className="mb-1.5 block text-[13px] font-medium text-zinc-300">{label}</span>
      {children}
      {hint ? <span className="mt-1.5 block text-xs text-zinc-500">{hint}</span> : null}
    </label>
  )
}

export const inputStyles =
  'w-full rounded-lg border border-white/[0.08] bg-white/[0.03] px-3 py-2 text-sm text-zinc-100 ' +
  'placeholder:text-zinc-600 transition-colors focus:border-accent-500/70 focus:bg-white/[0.05] ' +
  'focus:outline-none focus:ring-4 focus:ring-accent-500/10'

/**
 * The delete control on a list row: a trash button that, once pressed, covers the row with a
 * one-line confirmation until it is confirmed or cancelled.
 *
 * Render it inside a `relative` row; `className` positions the trash button.
 */
export function RowDelete({
  label,
  prompt,
  onConfirm,
  className = '',
}: {
  /** For the trash button's tooltip and screen readers, e.g. "Delete session". */
  label: string
  prompt: string
  onConfirm: () => Promise<void>
  className?: string
}) {
  const [confirming, setConfirming] = useState(false)
  const [busy, setBusy] = useState(false)

  const confirm = async () => {
    setBusy(true)
    try {
      await onConfirm()
    } finally {
      // On success the row is usually gone by now; on failure the caller shows the error.
      setBusy(false)
      setConfirming(false)
    }
  }

  if (confirming) {
    return (
      <div className="absolute inset-0 z-10 flex items-center justify-between gap-2 rounded-lg bg-zinc-900 px-3 ring-1 ring-inset ring-red-500/30">
        <span className="truncate text-xs text-zinc-300">{prompt}</span>
        <span className="flex shrink-0 items-center gap-1">
          <Button variant="danger" size="sm" className="text-red-400" disabled={busy} onClick={() => void confirm()}>
            {busy ? 'Deleting…' : 'Delete'}
          </Button>
          <Button variant="subtle" size="sm" disabled={busy} onClick={() => setConfirming(false)}>
            Keep
          </Button>
        </span>
      </div>
    )
  }

  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      onClick={() => setConfirming(true)}
      className={`absolute flex h-7 w-7 items-center justify-center rounded-md text-zinc-600 transition hover:bg-red-500/10 hover:text-red-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-500/50 ${className}`}
    >
      <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round">
        <path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5M7 7v3.5M9 7v3.5" />
      </svg>
    </button>
  )
}

/** A surface: the one container style every screen uses. */
export function Card({ className = '', children }: { className?: string; children: ReactNode }) {
  return (
    <div className={`rounded-xl border border-white/[0.06] bg-zinc-900/60 ${className}`}>{children}</div>
  )
}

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
    error: 'bg-red-500/10 text-red-300 ring-red-500/20',
    warning: 'bg-amber-500/10 text-amber-200 ring-amber-500/20',
    info: 'bg-white/[0.04] text-zinc-300 ring-white/[0.08]',
  }[kind]
  return (
    <div className={`selectable rounded-lg px-3 py-2 text-[13px] leading-relaxed ring-1 ring-inset ${styles}`}>
      {children}
    </div>
  )
}

/** A turning ring with a label. `size="sm"` sits in a line of 11-12px text. */
export function Spinner({ label, size = 'md', className }: { label: string; size?: 'sm' | 'md'; className?: string }) {
  const ring = size === 'sm' ? 'h-3 w-3 border-[1.5px]' : 'h-3.5 w-3.5 border-2'
  const text = className ?? (size === 'sm' ? 'text-xs text-zinc-500' : 'text-sm text-zinc-400')
  return (
    <span role="status" className={`inline-flex min-w-0 items-center gap-2 ${text}`}>
      <span
        aria-hidden="true"
        className={`${ring} shrink-0 animate-spin rounded-full border-zinc-700 border-t-accent-400 motion-reduce:animate-none`}
      />
      <span className="min-w-0 truncate">{label}</span>
    </span>
  )
}

/** A small status dot. */
export function Dot({ tone }: { tone: 'ok' | 'busy' | 'off' }) {
  const color = { ok: 'bg-emerald-400', busy: 'bg-amber-400', off: 'bg-zinc-600' }[tone]
  return (
    <span className="relative inline-flex h-2 w-2">
      {tone === 'ok' ? (
        <span className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-50 ${color}`} />
      ) : null}
      <span className={`relative inline-flex h-2 w-2 rounded-full ${color}`} />
    </span>
  )
}

/** The app mark: a rounded square with a waveform. */
export function Logo({ size = 20 }: { size?: number }) {
  return (
    <span
      className="inline-flex items-center justify-center rounded-md bg-gradient-to-br from-accent-400 to-accent-600 text-white"
      style={{ width: size, height: size }}
    >
      <svg viewBox="0 0 16 16" width={size * 0.6} height={size * 0.6} fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
        <path d="M3 7v2M6 4.5v7M9 6v4M12 3.5v9" />
      </svg>
    </span>
  )
}

/**
 * The title bar of a frameless window: a drag strip with the window controls on the right.
 * `children` sits between the title and the controls, and is clickable.
 */
export function TitleBar({
  children,
  maximizable = true,
}: {
  children?: ReactNode
  maximizable?: boolean
}) {
  const [maximized, setMaximized] = useState(false)
  useEffect(() => window.ms.window.onMaximized(setMaximized), [])

  return (
    <div
      className="flex h-10 shrink-0 select-none items-center justify-between border-b border-white/[0.06] pl-3.5"
      style={drag}
      onDoubleClick={maximizable ? () => window.ms.window.toggleMaximize() : undefined}
    >
      <div className="flex items-center gap-2">
        <Logo size={18} />
        <span className="text-[13px] font-semibold tracking-tight text-zinc-200">meeting-support</span>
      </div>
      <div className="flex h-full items-center" style={noDrag}>
        {children ? <div className="mr-2 flex items-center gap-1.5">{children}</div> : null}
        <WindowButton label="Minimize" onClick={() => window.ms.window.minimize()}>
          <path d="M3 8h10" />
        </WindowButton>
        {maximizable ? (
          <WindowButton
            label={maximized ? 'Restore' : 'Maximize'}
            onClick={() => window.ms.window.toggleMaximize()}
          >
            {maximized ? (
              <>
                <rect x="3" y="5" width="8" height="8" rx="1.2" />
                <path d="M5.5 3h6.3c.66 0 1.2.54 1.2 1.2v6.3" />
              </>
            ) : (
              <rect x="3.5" y="3.5" width="9" height="9" rx="1.5" />
            )}
          </WindowButton>
        ) : null}
        <WindowButton label="Close" danger onClick={() => window.ms.window.close()}>
          <path d="M4 4l8 8M12 4l-8 8" />
        </WindowButton>
      </div>
    </div>
  )
}

function WindowButton({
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
      onDoubleClick={(event) => event.stopPropagation()}
      className={`flex h-full w-11 items-center justify-center text-zinc-400 transition-colors ${
        danger ? 'hover:bg-red-500 hover:text-white' : 'hover:bg-white/[0.08] hover:text-zinc-100'
      }`}
    >
      <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round">
        {children}
      </svg>
    </button>
  )
}

/**
 * `Error` -> something to show. Keeps the server's message when there is one.
 *
 * Empty -- so no banner -- when the server could not be reached at all: that is not shown
 * anywhere in the app. Matched on the message, because an error crossing the context bridge
 * keeps only its message, not its `code` (see `api` in `src/main/api.ts`).
 */
export function messageOf(cause: unknown): string {
  const message = cause instanceof Error ? cause.message : String(cause)
  return message.startsWith(UNREACHABLE) ? '' : message
}

const UNREACHABLE = 'could not reach '
