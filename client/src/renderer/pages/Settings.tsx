/**
 * Settings, in the main window: who you are (Profile), what you are subscribed to (Plan), and
 * the session's keys (Hotkeys).
 *
 * Opened from the gear in the title bar, or from your name beside it, which lands on Profile.
 * It takes the place of the dashboard's two columns rather than covering them, and Back -- or
 * the gear again -- returns to them.
 *
 * Profile changes your name and your password on the server. Changing the password signs the
 * account out everywhere else; this app is handed a fresh token and stays signed in.
 *
 * Plan shows the account's plan -- free, pro or max -- and asks for another. A request waits for
 * an administrator to approve it on the dashboard, like a sign-up does; until then the account
 * stays on its plan. The tab re-reads the account when it opens, so an approval shows up there.
 *
 * Hotkeys are this install's own, stored with its other settings, and registered globally when
 * a session starts -- so a change applies from the next session. Each is recorded by pressing
 * it, refused when another action already has it, and flagged when another app holds it.
 */

import { useEffect, useState } from 'react'

import {
  DEFAULT_HOTKEYS,
  HOTKEY_ACTIONS,
  acceleratorFromKey,
  acceleratorKeys,
  clashWith,
  type HotkeyAction,
  type Hotkeys,
} from '@shared/hotkeys'
import { PLANS, type Account, type Plan } from '@shared/types'

import { Banner, Button, Card, Field, inputStyles, messageOf, platform } from '../ui'

export type SettingsTab = 'profile' | 'plan' | 'hotkeys'

/** The server's one password rule (`MIN_PASSWORD_CHARS` in `server/src/passwords.py`). */
const MIN_PASSWORD_CHARS = 12

export function Settings({
  user,
  tab,
  onTab,
  onClose,
  onUser,
}: {
  user: Account
  tab: SettingsTab
  onTab: (tab: SettingsTab) => void
  onClose: () => void
  onUser: (user: Account) => void
}) {
  return (
    <div className="flex min-h-0 flex-1">
      {/* The tabs, down the left: a settings page grows by tabs, and a column of them has room
          to. */}
      <nav className="flex w-52 shrink-0 flex-col border-r border-white/[0.06] p-3">
        <div className="mb-3 flex items-center gap-1">
          <button
            type="button"
            onClick={onClose}
            aria-label="Back to sessions"
            title="Back to sessions"
            className="flex h-7 w-7 items-center justify-center rounded-md text-zinc-400 transition-colors hover:bg-white/[0.08] hover:text-zinc-100"
          >
            <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M10 3L5 8l5 5" />
            </svg>
          </button>
          <h2 className="text-[15px] font-semibold tracking-tight">Settings</h2>
        </div>
        <div className="flex flex-col gap-0.5" role="tablist" aria-orientation="vertical">
          {TABS.map(({ key, label, icon }) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={tab === key}
              onClick={() => onTab(key)}
              className={`flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-[13px] font-medium transition-colors ${
                tab === key
                  ? 'bg-white/[0.08] text-zinc-100'
                  : 'text-zinc-500 hover:bg-white/[0.03] hover:text-zinc-200'
              }`}
            >
              <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" className={tab === key ? 'text-accent-400' : ''}>
                {icon}
              </svg>
              {label}
            </button>
          ))}
        </div>
      </nav>

      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto w-full max-w-2xl px-6 py-5">
          <h3 className="mb-4 text-[15px] font-semibold tracking-tight">
            {TABS.find(({ key }) => key === tab)?.label}
          </h3>
          {tab === 'profile' ? (
            <ProfileTab user={user} onUser={onUser} />
          ) : tab === 'plan' ? (
            <PlanTab user={user} onUser={onUser} />
          ) : (
            <HotkeysTab />
          )}
        </div>
      </div>
    </div>
  )
}

const TABS: readonly { key: SettingsTab; label: string; icon: React.ReactNode }[] = [
  {
    key: 'profile',
    label: 'Profile',
    // A head and shoulders.
    icon: (
      <>
        <circle cx="8" cy="5.5" r="2.75" />
        <path d="M2.75 13.75c.5-2.6 2.6-4.25 5.25-4.25s4.75 1.65 5.25 4.25" />
      </>
    ),
  },
  {
    key: 'plan',
    label: 'Plan',
    // Three stacked layers.
    icon: (
      <>
        <path d="M8 2.25l5.75 3L8 8.25l-5.75-3L8 2.25z" />
        <path d="M2.25 8.25L8 11.25l5.75-3" />
        <path d="M2.25 11.25L8 14.25l5.75-3" />
      </>
    ),
  },
  {
    key: 'hotkeys',
    label: 'Hotkeys',
    // A keyboard.
    icon: (
      <>
        <rect x="1.75" y="3.75" width="12.5" height="8.5" rx="1.5" />
        <path d="M4.5 6.5h.01M7 6.5h.01M9.5 6.5h.01M12 6.5h.01M5.5 9.5h5" />
      </>
    ),
  },
]

// ---------------------------------------------------------------- Profile

function ProfileTab({ user, onUser }: { user: Account; onUser: (user: Account) => void }) {
  return (
    <div className="space-y-4">
      <Card className="flex items-center gap-3 p-4">
        <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-accent-500/20 text-base font-semibold uppercase text-accent-300">
          {(user.name || user.email).slice(0, 1)}
        </span>
        <div className="min-w-0">
          <p className="truncate text-sm font-medium text-zinc-100">{user.name || user.email}</p>
          <p className="selectable truncate text-xs text-zinc-500">
            {user.email} · {user.role === 'admin' ? 'Administrator' : 'User'}
          </p>
        </div>
      </Card>
      <NameForm user={user} onUser={onUser} />
      <PasswordForm onUser={onUser} />
    </div>
  )
}

function NameForm({ user, onUser }: { user: Account; onUser: (user: Account) => void }) {
  const [name, setName] = useState(user.name)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [saved, setSaved] = useState(false)

  const trimmed = name.trim()
  const changed = trimmed !== user.name

  const save = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!trimmed || !changed) return
    setBusy(true)
    setError(null)
    setSaved(false)
    try {
      const next = await window.ms.auth.updateName(trimmed)
      onUser(next)
      setName(next.name)
      setSaved(true)
    } catch (cause) {
      setError(messageOf(cause) || 'The server could not be reached.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <Card className="p-4">
      <form onSubmit={(event) => void save(event)} className="space-y-3">
        <h3 className="text-sm font-semibold text-zinc-200">Name</h3>
        <Field label="Your name" hint="Shown in the title bar and to an administrator.">
          <input
            className={inputStyles}
            value={name}
            maxLength={200}
            autoComplete="name"
            onChange={(event) => {
              setName(event.target.value)
              setSaved(false)
            }}
          />
        </Field>
        {error ? <Banner kind="error">{error}</Banner> : null}
        <div className="flex items-center gap-3">
          <Button type="submit" variant="primary" disabled={busy || !trimmed || !changed}>
            {busy ? 'Saving…' : 'Save name'}
          </Button>
          {saved ? <span className="text-xs text-emerald-400">Saved</span> : null}
        </div>
      </form>
    </Card>
  )
}

function PasswordForm({ onUser }: { onUser: (user: Account) => void }) {
  const [current, setCurrent] = useState('')
  const [next, setNext] = useState('')
  const [confirm, setConfirm] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [done, setDone] = useState(false)

  // Said as you type, rather than on submit, since each is a fact about what is in the boxes.
  const tooShort = next.length > 0 && next.length < MIN_PASSWORD_CHARS
  const mismatch = confirm.length > 0 && confirm !== next
  const ready = current.length > 0 && next.length >= MIN_PASSWORD_CHARS && confirm === next

  const change = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!ready) return
    setBusy(true)
    setError(null)
    setDone(false)
    try {
      onUser(await window.ms.auth.changePassword(current, next))
      setCurrent('')
      setNext('')
      setConfirm('')
      setDone(true)
    } catch (cause) {
      setError(messageOf(cause) || 'The server could not be reached.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <Card className="p-4">
      <form onSubmit={(event) => void change(event)} className="space-y-3">
        <div>
          <h3 className="text-sm font-semibold text-zinc-200">Password</h3>
          <p className="mt-0.5 text-xs text-zinc-500">
            Changing it signs you out everywhere else. This app stays signed in.
          </p>
        </div>
        <Field label="Current password">
          <input
            className={inputStyles}
            type="password"
            autoComplete="current-password"
            value={current}
            onChange={(event) => setCurrent(event.target.value)}
          />
        </Field>
        <Field
          label="New password"
          hint={
            tooShort ? (
              <span className="text-amber-300">At least {MIN_PASSWORD_CHARS} characters.</span>
            ) : (
              `At least ${MIN_PASSWORD_CHARS} characters.`
            )
          }
        >
          <input
            className={inputStyles}
            type="password"
            autoComplete="new-password"
            value={next}
            onChange={(event) => setNext(event.target.value)}
          />
        </Field>
        <Field
          label="New password again"
          hint={mismatch ? <span className="text-amber-300">The two new passwords differ.</span> : undefined}
        >
          <input
            className={inputStyles}
            type="password"
            autoComplete="new-password"
            value={confirm}
            onChange={(event) => setConfirm(event.target.value)}
          />
        </Field>
        {error ? <Banner kind="error">{error}</Banner> : null}
        {done ? <Banner kind="info">Password changed. Every other device has been signed out.</Banner> : null}
        <Button type="submit" variant="primary" disabled={busy || !ready}>
          {busy ? 'Changing…' : 'Change password'}
        </Button>
      </form>
    </Card>
  )
}

// ---------------------------------------------------------------- Plan

const PLAN_NAMES: Record<Plan, string> = { free: 'Free', pro: 'Pro', max: 'Max' }

function PlanTab({ user, onUser }: { user: Account; onUser: (user: Account) => void }) {
  const [busy, setBusy] = useState<Plan | null>(null)
  const [error, setError] = useState<string | null>(null)

  // What the server says now, not what it said at sign-in: an admin may have approved or
  // rejected a request since. A failure here is not worth a banner; the stored copy stands.
  useEffect(() => {
    void window.ms.auth.refresh().then(onUser, () => undefined)
  }, []) // Once per opening of the tab.

  const plan: Plan = user.plan ?? 'free'
  const requested = user.requested_plan ?? null

  const ask = async (next: Plan) => {
    setBusy(next)
    setError(null)
    try {
      onUser(await window.ms.auth.requestPlan(next))
    } catch (cause) {
      setError(messageOf(cause) || 'The server could not be reached.')
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="space-y-4">
      <p className="text-xs text-zinc-500">
        Choosing a plan sends a request to an administrator. You stay on your current plan until
        they approve it.
      </p>
      {requested ? (
        <Banner kind="info">
          You asked for <span className="font-medium text-zinc-100">{PLAN_NAMES[requested]}</span>.
          It is waiting for an administrator's approval.
        </Banner>
      ) : null}
      <Card className="divide-y divide-white/[0.06]">
        {PLANS.map((option) => {
          const current = option === plan
          const waiting = option === requested
          return (
            <div key={option} className="flex items-center gap-3 px-4 py-3">
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2">
                  <span className="text-sm font-medium text-zinc-100">{PLAN_NAMES[option]}</span>
                  {current ? (
                    <span className="rounded-full bg-accent-500/20 px-2 py-0.5 text-[11px] font-semibold text-accent-300">
                      Current plan
                    </span>
                  ) : null}
                  {waiting ? (
                    <span className="rounded-full bg-amber-500/20 px-2 py-0.5 text-[11px] font-semibold text-amber-300">
                      Waiting for approval
                    </span>
                  ) : null}
                </div>
              </div>
              {current ? null : waiting ? (
                // Asking for the plan you are on is how a request is withdrawn.
                <Button size="sm" variant="subtle" disabled={busy !== null} onClick={() => void ask(plan)}>
                  {busy === plan ? 'Cancelling…' : 'Cancel request'}
                </Button>
              ) : (
                <Button size="sm" variant="ghost" disabled={busy !== null} onClick={() => void ask(option)}>
                  {busy === option ? 'Requesting…' : requested ? 'Request instead' : 'Request'}
                </Button>
              )}
            </div>
          )
        })}
      </Card>
      {error ? <Banner kind="error">{error}</Banner> : null}
    </div>
  )
}

// ---------------------------------------------------------------- Hotkeys

/** What a row says under its key, besides its description. */
type RowNote = { kind: 'error' | 'warning'; text: string }

function HotkeysTab() {
  const [hotkeys, setHotkeys] = useState<Hotkeys | null>(null)
  const [notes, setNotes] = useState<Partial<Record<HotkeyAction, RowNote>>>({})
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    void window.ms.settings.get().then(
      (settings) => setHotkeys(settings.hotkeys),
      (cause) => setError(messageOf(cause)),
    )
  }, [])

  // Taken-by-another-app warnings for what is already set, so a stale one is visible here and
  // not only when a session starts and the key does nothing.
  useEffect(() => {
    if (!hotkeys) return
    let stopped = false
    void Promise.all(
      HOTKEY_ACTIONS.map(async ({ action }) => [action, await window.ms.hotkeys.check(hotkeys[action]).catch(() => 'ok')] as const),
    ).then((results) => {
      if (stopped) return
      setNotes((previous) => {
        const next = { ...previous }
        for (const [action, status] of results) {
          if (next[action]?.kind === 'error') continue
          if (status === 'taken') next[action] = { kind: 'warning', text: TAKEN }
          else delete next[action]
        }
        return next
      })
    })
    return () => {
      stopped = true
    }
  }, [hotkeys])

  const save = async (next: Hotkeys) => {
    try {
      const settings = await window.ms.settings.save({ hotkeys: next })
      setHotkeys(settings.hotkeys)
      setError(null)
    } catch (cause) {
      setError(messageOf(cause) || 'Could not save the hotkeys.')
    }
  }

  const assign = async (action: HotkeyAction, accelerator: string) => {
    if (!hotkeys) return
    const clash = clashWith(hotkeys, action, accelerator)
    if (clash) {
      setNotes((previous) => ({
        ...previous,
        [action]: { kind: 'error', text: `${formatKeys(accelerator)} is already ${labelOf(clash)}.` },
      }))
      return
    }
    const status = await window.ms.hotkeys.check(accelerator).catch(() => 'ok' as const)
    if (status === 'invalid') {
      setNotes((previous) => ({ ...previous, [action]: { kind: 'error', text: 'That key cannot be used for a hotkey.' } }))
      return
    }
    setNotes((previous) => {
      const next = { ...previous }
      delete next[action]
      return next
    })
    await save({ ...hotkeys, [action]: accelerator })
  }

  const resetAll = async () => {
    setNotes({})
    await save({ ...DEFAULT_HOTKEYS })
  }

  if (!hotkeys) {
    return error ? <Banner kind="error">{error}</Banner> : null
  }

  const allDefault = HOTKEY_ACTIONS.every(({ action }) => hotkeys[action] === DEFAULT_HOTKEYS[action])

  return (
    <div className="space-y-3">
      <p className="text-xs leading-relaxed text-zinc-500">
        These work in every app while a session runs, so the meeting can keep the focus. Click a
        key to change it and press the new combination, with Ctrl or Alt. Changes apply from
        the next session.
      </p>
      {error ? <Banner kind="error">{error}</Banner> : null}
      <Card>
        <ul className="divide-y divide-white/[0.04]">
          {HOTKEY_ACTIONS.map(({ action, label, description }) => (
            <li key={action} className="flex items-center justify-between gap-4 px-4 py-3">
              <div className="min-w-0">
                <p className="text-[13px] font-medium text-zinc-200">{label}</p>
                <p className="mt-0.5 text-xs text-zinc-500">{description}</p>
                {notes[action] ? (
                  <p className={`mt-1 text-xs ${notes[action]?.kind === 'error' ? 'text-red-400' : 'text-amber-300'}`}>
                    {notes[action]?.text}
                  </p>
                ) : null}
              </div>
              <HotkeyField
                label={label}
                value={hotkeys[action]}
                isDefault={hotkeys[action] === DEFAULT_HOTKEYS[action]}
                onChange={(accelerator) => void assign(action, accelerator)}
                onReset={() => void assign(action, DEFAULT_HOTKEYS[action])}
              />
            </li>
          ))}
        </ul>
      </Card>
      <div className="flex justify-end">
        <Button variant="subtle" size="sm" onClick={() => void resetAll()} disabled={allDefault}>
          Reset all to defaults
        </Button>
      </div>
    </div>
  )
}

const TAKEN = 'Another app is using this combination right now, so it may not work during a session.'

function labelOf(action: HotkeyAction): string {
  const label = HOTKEY_ACTIONS.find((info) => info.action === action)?.label ?? action
  return `used by ${label}`
}

function formatKeys(accelerator: string): string {
  return acceleratorKeys(accelerator, platform).join('+')
}

/**
 * One hotkey: its keys as chips, a click to record a new one, and clear and reset beside it.
 *
 * Recording listens on the button itself, which has the focus once clicked; Escape or clicking
 * away cancels. The keys are read from the physical key pressed (see `acceleratorFromKey`).
 */
function HotkeyField({
  label,
  value,
  isDefault,
  onChange,
  onReset,
}: {
  label: string
  value: string
  isDefault: boolean
  onChange: (accelerator: string) => void
  onReset: () => void
}) {
  const [recording, setRecording] = useState(false)
  const [hint, setHint] = useState<string | null>(null)

  const stop = () => {
    setRecording(false)
    setHint(null)
  }

  const onKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>) => {
    if (!recording) return
    event.preventDefault()
    event.stopPropagation()
    if (event.key === 'Escape' && !event.ctrlKey && !event.altKey && !event.metaKey && !event.shiftKey) {
      stop()
      return
    }
    const result = acceleratorFromKey(event.nativeEvent, platform)
    if (result.kind === 'pending') return
    if (result.kind === 'invalid') {
      setHint(result.reason)
      return
    }
    stop()
    onChange(result.accelerator)
  }

  const keys = acceleratorKeys(value, platform)

  return (
    <div className="flex shrink-0 items-center gap-1">
      <button
        type="button"
        onClick={() => {
          setHint(null)
          setRecording((previous) => !previous)
        }}
        onKeyDown={onKeyDown}
        onBlur={stop}
        aria-label={`${label}: ${keys.length ? keys.join(' ') : 'no hotkey'}. Click to change.`}
        title={recording ? 'Press the new keys, or Escape to cancel' : 'Click to change'}
        className={`flex h-8 min-w-[9.5rem] items-center justify-center gap-1 rounded-lg border px-2 transition-colors focus-visible:outline-none ${
          recording
            ? 'border-accent-500/70 bg-accent-500/10 ring-4 ring-accent-500/10'
            : 'border-white/[0.08] bg-white/[0.03] hover:border-white/20'
        }`}
      >
        {recording ? (
          <span className="text-xs text-accent-300">{hint ?? 'Press keys…'}</span>
        ) : keys.length ? (
          keys.map((key, index) => (
            <kbd
              key={`${key}-${index}`}
              className="rounded border border-white/10 bg-white/[0.06] px-1.5 py-0.5 font-mono text-[11px] text-zinc-200"
            >
              {key}
            </kbd>
          ))
        ) : (
          <span className="text-xs text-zinc-600">None</span>
        )}
      </button>
      <SmallIconButton label={`Remove the ${label} hotkey`} onClick={() => onChange('')} disabled={!value}>
        <path d="M4.5 4.5l7 7M11.5 4.5l-7 7" />
      </SmallIconButton>
      <SmallIconButton label={`Reset ${label} to its default`} onClick={onReset} disabled={isDefault}>
        <path d="M3 8a5 5 0 1 0 1.46-3.54M3 3v2.5h2.5" />
      </SmallIconButton>
    </div>
  )
}

function SmallIconButton({
  label,
  onClick,
  disabled,
  children,
}: {
  label: string
  onClick: () => void
  disabled?: boolean
  children: React.ReactNode
}) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      onClick={onClick}
      disabled={disabled}
      className="flex h-7 w-7 items-center justify-center rounded-md text-zinc-500 transition-colors hover:bg-white/[0.08] hover:text-zinc-100 disabled:pointer-events-none disabled:opacity-30"
    >
      <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        {children}
      </svg>
    </button>
  )
}
