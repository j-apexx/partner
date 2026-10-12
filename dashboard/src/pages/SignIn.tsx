import { useState } from 'react'
import { Navigate, useLocation } from 'react-router-dom'

import { ApiError } from '../api/client'
import { useHealth } from '../api/hooks'
import { useAuth } from '../auth/session'
import { ErrorNote, Field } from '../components/ui'

/**
 * The only unauthenticated page.
 *
 * Three failures are distinguished, because they need three different things done about them:
 * a wrong password (try again), a throttled login (wait -- the endpoint is rate limited because
 * argon2 burns a core per attempt on the process that is also transcribing audio), and a server
 * with no database at all (there is nothing to log in to; the server's own message names the
 * commands). The last one is why this page reads `/healthz` before anybody types anything.
 */
export default function SignInPage() {
  const { user, signIn } = useAuth()
  const location = useLocation()
  const health = useHealth()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<unknown>(null)
  const [pending, setPending] = useState(false)

  if (user) {
    const from = (location.state as { from?: string } | null)?.from
    return <Navigate to={from && from !== '/signin' ? from : '/sessions'} replace />
  }

  const throttled = error instanceof ApiError && error.code === 'rate_limited'
  const noDatabase = health.data?.database === null && health.isSuccess

  async function submit(event: React.FormEvent) {
    event.preventDefault()
    setError(null)
    setPending(true)
    try {
      await signIn(email, password)
    } catch (caught) {
      setError(caught)
    } finally {
      setPending(false)
    }
  }

  return (
    <div className="mx-auto flex min-h-full max-w-md flex-col justify-center gap-6 px-6 py-16">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">meeting-support</h1>
        <p className="mt-1 text-sm text-zinc-400">
          Admin sign-in. This console manages accounts, recorded sessions and the answer
          settings.
        </p>
      </div>

      <form onSubmit={submit} className="panel space-y-4 p-5">
        <Field label="Email">
          <input
            className="input"
            type="email"
            name="email"
            autoComplete="username"
            autoFocus
            required
            value={email}
            onChange={(event) => setEmail(event.target.value)}
          />
        </Field>
        <Field label="Password">
          <input
            className="input"
            type="password"
            name="password"
            autoComplete="current-password"
            required
            value={password}
            onChange={(event) => setPassword(event.target.value)}
          />
        </Field>

        <ErrorNote error={error} />
        {throttled && error instanceof ApiError && error.retryAfterS ? (
          <p className="text-xs text-zinc-500">
            Try again in about {error.retryAfterS} seconds. The limit is per account and per
            address, and it protects transcription: each attempt costs real CPU on the server.
          </p>
        ) : null}

        <button type="submit" className="btn-primary w-full" disabled={pending}>
          {pending ? 'Signing in…' : 'Sign in'}
        </button>
      </form>

      {noDatabase ? (
        <p className="text-xs leading-relaxed text-amber-200/80">
          This server has no database configured, so there are no accounts and nothing to sign
          in to. Set <code className="font-mono">MS_DATABASE_URL</code>, run{' '}
          <code className="font-mono">uv run alembic -c server/alembic.ini upgrade head</code>,
          then create the first admin with{' '}
          <code className="font-mono">uv run python server/src/adduser.py</code>.
        </p>
      ) : null}
      {health.isError ? (
        <p className="text-xs text-zinc-500">
          The API is not answering on this origin. In development, start the server on port 8000
          — the dev server proxies to it.
        </p>
      ) : null}
    </div>
  )
}
