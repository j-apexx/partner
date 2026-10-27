import { NavLink, Outlet } from 'react-router-dom'

import { useHealth, useUsers } from '../api/hooks'
import type { Health } from '../api/types'
import { useAuth } from '../auth/session'
import { Badge } from './ui'

const NAV = [
  { to: '/sessions', label: 'Sessions' },
  { to: '/users', label: 'Users' },
  { to: '/settings', label: 'Settings' },
]

export default function Layout() {
  const { user, signOut } = useAuth()
  // Sign-ups and plan requests waiting for an admin, counted on the Users tab so they are seen
  // from any page.
  const users = useUsers()
  const pending = (users.data ?? []).filter(
    (account) => !account.approved || account.requested_plan !== null,
  ).length

  return (
    <div className="flex min-h-full flex-col">
      <header className="sticky top-0 z-10 border-b border-zinc-800 bg-zinc-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-2 px-6 py-3">
          <span className="font-semibold tracking-tight">meeting-support</span>
          <nav className="flex items-center gap-1">
            {NAV.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) =>
                  `rounded-md px-3 py-1.5 text-sm font-medium transition ${
                    isActive
                      ? 'bg-zinc-800 text-zinc-100'
                      : 'text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200'
                  }`
                }
              >
                {item.label}
                {item.to === '/users' && pending > 0 ? (
                  <span
                    className="ml-1.5 rounded-full bg-amber-500/20 px-1.5 py-0.5 text-[11px] font-semibold text-amber-300"
                    title={`${pending} waiting for approval`}
                  >
                    {pending}
                  </span>
                ) : null}
              </NavLink>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-3 text-sm">
            <ServerState />
            <span className="hidden text-zinc-400 sm:inline">{user?.email}</span>
            <button type="button" className="btn-ghost" onClick={() => void signOut()}>
              Sign out
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 space-y-6 px-6 py-8">
        <Outlet />
      </main>
    </div>
  )
}

/**
 * What the server itself says, from `/healthz`.
 *
 * Here rather than on a page of its own because it answers the question behind most of the
 * others: whether answers are on at all, and whether the stores this dashboard reads are up.
 */
function ServerState() {
  const { data, isError } = useHealth()
  if (isError) return <Badge tone="bad">server unreachable</Badge>
  if (!data) return null

  const answers = data.answers
  const saving = savingProblem(data)
  return (
    <span className="hidden items-center gap-1.5 md:inline-flex">
      {data.status === 'ok' ? (
        <Badge tone="good" title={data.model ?? undefined}>
          ready
        </Badge>
      ) : (
        <Badge tone="warn" title="the transcription model is still loading">
          loading
        </Badge>
      )}
      {answers ? (
        <Badge tone="info" title={answers}>
          answers on
        </Badge>
      ) : (
        <Badge tone="warn" title="no provider key is usable, so the ask key does nothing">
          answers off
        </Badge>
      )}
      {saving ? (
        <Badge tone="bad" title={saving}>
          not saving
        </Badge>
      ) : null}
    </span>
  )
}

/**
 * Why meetings are not being saved, or null when they are (or when no store is configured).
 * A store can be reachable and still refuse every write, so `recording` is checked as well as
 * the two stores' reachability.
 */
function savingProblem(health: Health): string | null {
  const problems: string[] = []
  for (const [name, value] of [
    ['database', health.database],
    ['transcript store', health.transcript_store],
  ] as const) {
    if (value && value !== 'ok') problems.push(`${name}: ${value}`)
  }
  if (health.recording && health.recording !== 'ok') problems.push(health.recording)
  return problems.length ? `${problems.join('; ')}. The server log has the details.` : null
}
