import { useState } from 'react'
import { Link } from 'react-router-dom'

import { useDeleteSession, useSessions } from '../api/hooks'
import type { Session } from '../api/types'
import { Badge, Confirm, Empty, ErrorNote, PageHeader, Spinner, Time, duration } from '../components/ui'

/**
 * Recorded meetings, newest first.
 *
 * One row per *meeting*, not per connection: a reconnect is a new WebSocket but the same
 * interview, and the count in the Connections column is how many it took. Paging is by the
 * cursor the server hands back, so a meeting starting while you read cannot shift a row off
 * the page you are looking at.
 */
export default function SessionsPage() {
  const sessions = useSessions()
  const [deleting, setDeleting] = useState<Session | null>(null)
  const rows = sessions.data?.pages.flatMap((page) => page.sessions) ?? []

  return (
    <div className="space-y-5">
      <PageHeader
        title="Sessions"
        description="Every meeting this server has recorded. A session spans each reconnect it took; the transcript is ordered by arrival, which is the order the candidate saw."
      />

      <ErrorNote error={sessions.error} />

      <div className="panel overflow-hidden">
        <table className="w-full border-collapse">
          <thead className="border-b border-zinc-800 bg-zinc-900">
            <tr>
              <th className="th">Started</th>
              <th className="th">Session id</th>
              <th className="th">Owner</th>
              <th className="th">Profile</th>
              <th className="th text-right">Turns</th>
              <th className="th text-right">Asks</th>
              <th className="th text-right">Conns</th>
              <th className="th">Duration</th>
              <th className="th sr-only">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/70">
            {rows.map((session) => (
              <tr key={session.id} className="hover:bg-zinc-900/50">
                <td className="td">
                  <div className="flex items-center gap-2">
                    <Link to={`/sessions/${session.id}`} className="btn-link no-underline">
                      <Time at={session.started_at} />
                    </Link>
                    {session.live ? (
                      <Badge tone="warn" title="no connection has closed yet">
                        live
                      </Badge>
                    ) : null}
                  </div>
                </td>
                <td className="td font-mono text-xs text-zinc-400">{session.client_session_id}</td>
                <td className="td text-zinc-400">
                  {session.user?.email ?? <span className="text-zinc-600">—</span>}
                </td>
                <td className="td max-w-[16rem] truncate text-zinc-300" title={session.profile?.title}>
                  {session.profile?.title ?? <span className="text-zinc-600">—</span>}
                </td>
                <td className="td text-right tabular-nums">{session.turn_count}</td>
                <td className="td text-right tabular-nums">{session.asks}</td>
                <td className="td text-right tabular-nums">{session.connections}</td>
                <td className="td text-zinc-400">
                  {duration(session.started_at, session.ended_at)}
                </td>
                <td className="td text-right">
                  <div className="flex justify-end gap-3">
                    <Link to={`/sessions/${session.id}`} className="btn-link">
                      Open
                    </Link>
                    <button
                      type="button"
                      className="btn-link text-red-300 hover:text-red-200"
                      onClick={() => setDeleting(session)}
                    >
                      Delete
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        {sessions.isLoading ? (
          <div className="px-4 py-6">
            <Spinner label="Loading sessions" />
          </div>
        ) : null}
        {!sessions.isLoading && rows.length === 0 ? (
          <Empty>
            Nothing recorded yet. A session appears here as soon as a client connects — or stays
            empty if this server has no database.
          </Empty>
        ) : null}
      </div>

      {sessions.hasNextPage ? (
        <button
          type="button"
          className="btn-ghost"
          onClick={() => void sessions.fetchNextPage()}
          disabled={sessions.isFetchingNextPage}
        >
          {sessions.isFetchingNextPage ? 'Loading…' : 'Load more'}
        </button>
      ) : null}

      {deleting ? (
        <DeleteDialog session={deleting} onClose={() => setDeleting(null)} />
      ) : null}
    </div>
  )
}

function DeleteDialog({ session, onClose }: { session: Session; onClose: () => void }) {
  const remove = useDeleteSession()
  return (
    <Confirm
      title="Delete session"
      confirmLabel="Delete session"
      pending={remove.isPending}
      error={remove.error}
      onConfirm={() => remove.mutate(session.id, { onSuccess: onClose })}
      onClose={onClose}
    >
      <p>
        The transcript ({session.turn_count} turn{session.turn_count === 1 ? '' : 's'}), every
        ask and both answer stages of each will be deleted. This cannot be undone.
      </p>
      {session.live ? (
        <p className="text-amber-200">
          This session has no closed connection yet, so a client may still be streaming into it.
          Deleting it now is allowed; if that client reconnects it will start a new session.
        </p>
      ) : null}
    </Confirm>
  )
}
