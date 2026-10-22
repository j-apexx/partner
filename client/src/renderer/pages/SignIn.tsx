/**
 * Sign in, or sign up. The server is fixed (`shared/server.ts`), so there is no address to enter.
 *
 * The sign-up tab is offered only when `/healthz` says `signup: true`. That is a server setting
 * (`MS_SIGNUP_ENABLED`), and reading it up front is the difference between not offering a tab
 * and offering one that 403s after somebody has typed their password into it.
 *
 * When the server has an admin approve new accounts, signing up does not sign you in: the page
 * says the account is waiting and goes back to the sign-in tab, where signing in before the
 * approval says so too (the server's `pending_approval` message, shown as it is).
 *
 * "Remember me", unticked by default, is what keeps you signed in across launches. Without it
 * the sign-in lasts until the app quits, and the next launch comes back here.
 */

import { useEffect, useState } from 'react'

import type { Account, Health } from '@shared/types'

import { Banner, Button, Dot, Field, Logo, Spinner, TitleBar, inputStyles, messageOf } from '../ui'

type Tab = 'signin' | 'signup'

export function SignIn({ onSignedIn }: { onSignedIn: (user: Account) => void }) {
  const [tab, setTab] = useState<Tab>('signin')
  const [email, setEmail] = useState('')
  const [name, setName] = useState('')
  const [password, setPassword] = useState('')
  const [remember, setRemember] = useState(false)
  const [health, setHealth] = useState<Health | null>(null)
  // Only for the status line: a failed health check gets no banner.
  const [healthFailed, setHealthFailed] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // Set after a sign-up that has to be approved before it can sign in.
  const [pending, setPending] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    let cancelled = false
    void window.ms.health().then(
      (next) => {
        if (!cancelled) {
          setHealth(next)
          setHealthFailed(false)
        }
      },
      () => {
        if (!cancelled) setHealthFailed(true)
      },
    )
    return () => {
      cancelled = true
    }
  }, [])

  const submit = async (event: React.FormEvent) => {
    event.preventDefault()
    setBusy(true)
    setError(null)
    setPending(null)
    try {
      if (tab === 'signin') {
        onSignedIn(await window.ms.auth.signIn(email, password, remember))
        return
      }
      const result = await window.ms.auth.signUp(email, name, password, remember)
      if (!result.approvalRequired) {
        onSignedIn(result.user)
        return
      }
      setPending(result.user.email)
      setTab('signin')
      setPassword('')
    } catch (cause) {
      setError(messageOf(cause))
    } finally {
      setBusy(false)
    }
  }

  const signupOffered = health?.signup !== false

  return (
    <div className="flex h-full flex-col">
      <TitleBar />
      <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-y-auto p-8">
        {/* A soft glow behind the form; decoration only. */}
        <div className="pointer-events-none absolute left-1/2 top-1/3 h-72 w-72 -translate-x-1/2 -translate-y-1/2 rounded-full bg-accent-500/10 blur-3xl" />

        <form onSubmit={submit} className="relative w-full max-w-sm space-y-6">
          <header className="flex flex-col items-center text-center">
            <Logo size={44} />
            <h1 className="mt-4 text-xl font-semibold tracking-tight">
              {tab === 'signin' ? 'Welcome back' : 'Create your account'}
            </h1>
            <p className="mt-1.5 text-sm text-zinc-400">
              Live transcription of your meeting, and an answer when you ask for one.
            </p>
          </header>

          {signupOffered ? (
            <div className="grid grid-cols-2 rounded-lg bg-white/[0.04] p-1 ring-1 ring-inset ring-white/[0.06]">
              {(['signin', 'signup'] as Tab[]).map((candidate) => (
                <button
                  key={candidate}
                  type="button"
                  onClick={() => {
                    setTab(candidate)
                    setError(null)
                    setPending(null)
                  }}
                  className={`h-8 rounded-md text-[13px] font-medium transition-colors ${
                    tab === candidate
                      ? 'bg-white/[0.1] text-zinc-100 shadow-sm'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  {candidate === 'signin' ? 'Sign in' : 'Sign up'}
                </button>
              ))}
            </div>
          ) : null}

          <div className="space-y-4">
            <Field label="Email">
              <input
                className={inputStyles}
                type="email"
                autoComplete="username"
                placeholder="you@company.com"
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                required
                autoFocus
              />
            </Field>

            {tab === 'signup' ? (
              <Field label="Name">
                <input
                  className={inputStyles}
                  placeholder="Your name"
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  required
                />
              </Field>
            ) : null}

            <Field label="Password" hint={tab === 'signup' ? 'At least 12 characters.' : undefined}>
              <input
                className={inputStyles}
                type="password"
                autoComplete={tab === 'signin' ? 'current-password' : 'new-password'}
                placeholder="••••••••••••"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                required
              />
            </Field>

            <label className="flex cursor-pointer select-none items-center gap-2.5 text-[13px] text-zinc-300">
              <input
                type="checkbox"
                checked={remember}
                onChange={(event) => setRemember(event.target.checked)}
                className="peer sr-only"
              />
              {/* Drawn rather than the native box, which ignores the dark theme. */}
              <span
                aria-hidden="true"
                className="flex h-4 w-4 shrink-0 items-center justify-center rounded border border-white/15 bg-white/[0.03] text-white transition-colors peer-checked:border-accent-500 peer-checked:bg-accent-500 peer-focus-visible:ring-2 peer-focus-visible:ring-accent-500/60"
              >
                {remember ? (
                  <svg viewBox="0 0 16 16" width="11" height="11" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M3.5 8.5l3 3 6-7" />
                  </svg>
                ) : null}
              </span>
              Remember me
              <span className="text-xs text-zinc-500">· stay signed in when the app restarts</span>
            </label>
          </div>

          {pending ? (
            <Banner kind="info">
              Your account <span className="font-medium text-zinc-100">{pending}</span> has been
              created. An administrator has to approve it before you can sign in.
            </Banner>
          ) : null}
          {error ? <Banner kind="error">{error}</Banner> : null}
          {tab === 'signup' && health?.signup_approval ? (
            <p className="text-center text-xs text-zinc-500">
              New accounts are approved by an administrator before they can sign in.
            </p>
          ) : null}
          {!signupOffered ? (
            <Banner kind="info">
              Sign-ups are closed. Ask an administrator to create an account for you.
            </Banner>
          ) : null}

          <Button type="submit" variant="primary" size="lg" className="w-full" disabled={busy}>
            {busy ? <Spinner label="" /> : null}
            {tab === 'signin' ? 'Sign in' : 'Create account'}
          </Button>

          <p className="flex items-center justify-center gap-2 text-xs text-zinc-500">
            <Dot tone={health ? (health.status === 'ok' ? 'ok' : 'busy') : healthFailed ? 'off' : 'busy'} />
            {health
              ? health.status === 'ok'
                ? 'Server ready'
                : 'Server is loading the model'
              : healthFailed
                ? 'Server unreachable'
                : 'Connecting…'}
          </p>
        </form>
      </div>
    </div>
  )
}
