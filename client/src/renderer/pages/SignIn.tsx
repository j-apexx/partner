/**
 * Sign in, or sign up. The server is fixed (`shared/server.ts`), so there is no address to enter.
 *
 * The sign-up tab is offered only when `/healthz` says `signup: true`. That is a server setting
 * (`MS_SIGNUP_ENABLED`), and reading it up front is the difference between not offering a tab
 * and offering one that 403s after somebody has typed their password into it.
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
  const [health, setHealth] = useState<Health | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    let cancelled = false
    void window.ms.health().then(
      (next) => {
        if (!cancelled) {
          setHealth(next)
          setHealthError(null)
        }
      },
      (cause) => {
        if (!cancelled) setHealthError(messageOf(cause))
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
    try {
      const user =
        tab === 'signin'
          ? await window.ms.auth.signIn(email, password)
          : await window.ms.auth.signUp(email, name, password)
      onSignedIn(user)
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
          </div>

          {error ? <Banner kind="error">{error}</Banner> : null}
          {healthError ? <Banner kind="warning">{healthError}</Banner> : null}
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
            <Dot tone={health ? (health.status === 'ok' ? 'ok' : 'busy') : healthError ? 'off' : 'busy'} />
            {health
              ? health.status === 'ok'
                ? 'Server ready'
                : 'Server is loading the model'
              : healthError
                ? 'Server unreachable'
                : 'Connecting…'}
          </p>
        </form>
      </div>
    </div>
  )
}
