/**
 * Sign in, or sign up, against a server whose URL is also on this screen.
 *
 * The server URL belongs here rather than in a settings page: it is the first thing a new
 * install has to get right, and "could not reach http://127.0.0.1:8000" is only actionable next
 * to the field that says where it looked.
 *
 * The sign-up tab is offered only when `/healthz` says `signup: true`. That is a server setting
 * (`MS_SIGNUP_ENABLED`), and reading it up front is the difference between not offering a tab
 * and offering one that 403s after somebody has typed their password into it.
 */

import { useEffect, useState } from 'react'

import type { Account, Health } from '@shared/types'

import { Banner, Button, Field, Spinner, inputStyles, messageOf } from '../ui'

type Tab = 'signin' | 'signup'

export function SignIn({ onSignedIn }: { onSignedIn: (user: Account) => void }) {
  const [tab, setTab] = useState<Tab>('signin')
  const [serverUrl, setServerUrl] = useState('')
  const [email, setEmail] = useState('')
  const [name, setName] = useState('')
  const [password, setPassword] = useState('')
  const [health, setHealth] = useState<Health | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    void window.ms.settings.get().then((settings) => setServerUrl(settings.serverUrl))
  }, [])

  // Re-probed whenever the URL settles, so the capability line and the sign-up tab describe the
  // server actually being signed into.
  useEffect(() => {
    if (!serverUrl) return
    let cancelled = false
    const timer = setTimeout(() => {
      void window.ms.settings
        .save({ serverUrl })
        .then(() => window.ms.health())
        .then(
          (next) => {
            if (!cancelled) {
              setHealth(next)
              setHealthError(null)
            }
          },
          (cause) => {
            if (!cancelled) {
              setHealth(null)
              setHealthError(messageOf(cause))
            }
          },
        )
    }, 400)
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [serverUrl])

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
    <div className="flex h-full items-center justify-center p-8">
      <form onSubmit={submit} className="w-full max-w-md space-y-5">
        <header>
          <h1 className="text-xl font-semibold">meeting-support</h1>
          <p className="mt-1 text-sm text-slate-400">
            Live transcription of both sides of your meeting, and an answer when you ask for one.
          </p>
        </header>

        <Field
          label="Server"
          hint="The API this client talks to. The dashboard and the server's own docs call it MS_HOST / MS_PORT."
        >
          <input
            className={inputStyles}
            value={serverUrl}
            onChange={(event) => setServerUrl(event.target.value)}
            placeholder="http://127.0.0.1:8000"
            spellCheck={false}
          />
        </Field>

        {healthError ? <Banner kind="warning">{healthError}</Banner> : null}
        {health ? (
          <p className="font-mono text-xs text-slate-500">
            {health.status === 'ok' ? 'ready' : 'loading the model'} · {health.model ?? 'no model'} ·
            answers={health.answers ?? 'off'} · captions={health.captions ?? 'off'}
          </p>
        ) : null}

        <div className="flex gap-2 border-b border-slate-800">
          {(['signin', 'signup'] as Tab[])
            .filter((candidate) => candidate === 'signin' || signupOffered)
            .map((candidate) => (
              <button
                key={candidate}
                type="button"
                onClick={() => {
                  setTab(candidate)
                  setError(null)
                }}
                className={`-mb-px border-b-2 px-3 py-2 text-sm ${
                  tab === candidate
                    ? 'border-emerald-500 text-slate-100'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                {candidate === 'signin' ? 'Sign in' : 'Create an account'}
              </button>
            ))}
        </div>

        {!signupOffered ? (
          <Banner kind="info">
            This server does not accept sign-ups. An administrator creates accounts on the
            dashboard, under Users.
          </Banner>
        ) : null}

        <Field label="Email">
          <input
            className={inputStyles}
            type="email"
            autoComplete="username"
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            required
          />
        </Field>

        {tab === 'signup' ? (
          <Field label="Name">
            <input
              className={inputStyles}
              value={name}
              onChange={(event) => setName(event.target.value)}
              required
            />
          </Field>
        ) : null}

        <Field
          label="Password"
          hint={tab === 'signup' ? 'At least 12 characters, which is the server’s rule.' : undefined}
        >
          <input
            className={inputStyles}
            type="password"
            autoComplete={tab === 'signin' ? 'current-password' : 'new-password'}
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            required
          />
        </Field>

        {error ? <Banner kind="error">{error}</Banner> : null}

        <div className="flex items-center gap-3">
          <Button type="submit" variant="primary" disabled={busy}>
            {tab === 'signin' ? 'Sign in' : 'Create account'}
          </Button>
          {busy ? <Spinner label="talking to the server" /> : null}
        </div>
      </form>
    </div>
  )
}
