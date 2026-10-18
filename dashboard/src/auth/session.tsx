/**
 * Who is signed in, for as long as the tab is open and the token is good.
 *
 * The session lives in `localStorage`, which is a deliberate trade and not a default: a refresh
 * or a second tab keeps you signed in, at the cost of a token readable by any script that gets
 * onto this origin. The alternatives were worse here -- `sessionStorage` logs you out on every
 * refresh of a console you keep open next to a terminal, and an httpOnly cookie means the server
 * growing a cookie session and a CSRF story for an API that is otherwise driven by `curl`.
 *
 * `expires_at` is stored with it and checked on load, so a token the server would reject is
 * never presented: the dashboard knows it is signed out before it asks. It is not a security
 * boundary -- the server decides, every request -- it is what stops the first page load of the
 * morning being four 401s.
 */

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react'
import { Navigate, useLocation } from 'react-router-dom'

import { setBearer, setUnauthorizedHandler, signIn, signOut } from '../api/client'
import type { Account, LoginResponse } from '../api/types'

const STORAGE_KEY = 'ms.dashboard.session'

interface Session {
  token: string
  expiresAt: string
  user: Account
}

interface AuthValue {
  session: Session | null
  user: Account | null
  signIn: (email: string, password: string) => Promise<void>
  signOut: () => Promise<void>
}

const AuthContext = createContext<AuthValue | null>(null)

function load(): Session | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return null
    const session = JSON.parse(raw) as Session
    if (!session?.token || !session.user) return null
    // An expired token authenticates nobody; presenting it would just be a 401.
    if (new Date(session.expiresAt).getTime() <= Date.now()) return null
    return session
  } catch {
    // Unparseable, from an older build or a half-written value. Signed out is the safe read.
    return null
  }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(load)

  // The token the API client presents, kept in step with the state rather than passed into
  // every call. Set during render, not in an effect: child effects run before this
  // component's, so the pages' first queries on a refresh would go out without a token, come
  // back 401, and the 401 handler would then throw away a perfectly good stored session.
  setBearer(session?.token ?? null)

  // Any 401 ends the session: the server revokes tokens on logout, on a password change, on a
  // demotion and when an account is deleted, so the first request to find out is the one that
  // has to act on it.
  useEffect(() => {
    setUnauthorizedHandler(() => {
      localStorage.removeItem(STORAGE_KEY)
      setSession(null)
    })
    return () => setUnauthorizedHandler(null)
  }, [])

  // Another tab signing out signs this one out too -- the token is shared, so pretending
  // otherwise would just mean a 401 on the next click.
  useEffect(() => {
    const onStorage = (event: StorageEvent) => {
      if (event.key === STORAGE_KEY) setSession(load())
    }
    window.addEventListener('storage', onStorage)
    return () => window.removeEventListener('storage', onStorage)
  }, [])

  const begin = useCallback(async (email: string, password: string) => {
    const response: LoginResponse = await signIn(email, password)
    const next: Session = {
      token: response.token,
      expiresAt: response.expires_at,
      user: response.user,
    }
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next))
    setBearer(next.token)
    setSession(next)
  }, [])

  const end = useCallback(async () => {
    const token = session?.token
    localStorage.removeItem(STORAGE_KEY)
    setBearer(null)
    setSession(null)
    // After clearing, so a failing request cannot leave the UI signed in. Revoking server-side
    // is the point of the button: a second window stays logged in, this token stops working.
    if (token) await signOut(token)
  }, [session])

  const value = useMemo<AuthValue>(
    () => ({ session, user: session?.user ?? null, signIn: begin, signOut: end }),
    [session, begin, end],
  )
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth(): AuthValue {
  const value = useContext(AuthContext)
  if (!value) throw new Error('useAuth outside AuthProvider')
  return value
}

/**
 * The route guard. Cosmetic by design: it decides what to *render*, while the server decides
 * what may be done -- every route this app calls is behind `require_admin`.
 */
export function RequireAdmin({ children }: { children: ReactNode }) {
  const { user } = useAuth()
  const location = useLocation()
  if (!user) {
    // `from` so a deep link survives the sign-in it triggered.
    return <Navigate to="/signin" replace state={{ from: location.pathname }} />
  }
  return <>{children}</>
}
