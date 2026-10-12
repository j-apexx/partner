/**
 * The one place this app talks to the server.
 *
 * Three things live here rather than in the pages, because each is a rule that must hold for
 * every request:
 *
 * **The server's error shape is preserved.** Everything it refuses comes back as
 * `{"detail": {"code", "message"}}` -- the same pair the WebSocket protocol uses -- and those
 * messages are written to be read by whoever caused them: `UNAVAILABLE_HELP` in `auth.py` names
 * the exact command to run on a server with no database. So :class:`ApiError` carries the code
 * and the message through unchanged, and the pages display the message rather than inventing
 * one.
 *
 * **A 401 ends the session everywhere at once.** Tokens are revoked server-side (a logout, a
 * password change, a demotion, an admin deleting the account), so any request can be the one
 * that discovers it. Handling that per page would mean every page handling it slightly
 * differently.
 *
 * **Requests are same-origin and relative.** No base URL and no `VITE_API_BASE`: in development
 * Vite proxies `/v1`, and in production the server serves this bundle itself. A configurable
 * origin would add CORS, a preflight per write, and a cross-site bearer token.
 */

import type { LoginResponse } from './types'

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    /** From `Retry-After` on a 429, which the login throttle sets. */
    readonly retryAfterS?: number,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

/** The token every request carries, kept here so pages and hooks never pass it around. */
let bearer: string | null = null
let onUnauthorized: (() => void) | null = null

export function setBearer(token: string | null): void {
  bearer = token
}

/** Called once per 401, by `AuthProvider`, to drop the stored session. */
export function setUnauthorizedHandler(handler: (() => void) | null): void {
  onUnauthorized = handler
}

interface Options {
  method?: 'GET' | 'POST' | 'PATCH' | 'DELETE'
  body?: unknown
  /** A specific token, for the two calls made before a session exists. See `signIn`. */
  token?: string | null
  /** Opts out of the global 401 handler, so a sign-in failure does not look like a logout. */
  anonymous?: boolean
}

export async function api<T>(path: string, options: Options = {}): Promise<T> {
  const { method = 'GET', body, token, anonymous = false } = options
  const headers: Record<string, string> = {}
  const presented = token !== undefined ? token : bearer
  if (presented) headers.authorization = `Bearer ${presented}`
  if (body !== undefined) headers['content-type'] = 'application/json'

  const response = await fetch(path, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  })

  if (response.status === 401 && !anonymous) onUnauthorized?.()
  if (!response.ok) throw await asError(response)
  // 204 from the deletes and from logout.
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

async function asError(response: Response): Promise<ApiError> {
  const retryAfter = Number(response.headers.get('retry-after'))
  let code = `http_${response.status}`
  let message = response.statusText || 'the request failed'
  try {
    const detail = (await response.json())?.detail
    if (typeof detail === 'string') {
      message = detail
    } else if (detail && typeof detail === 'object') {
      code = detail.code ?? code
      message = detail.message ?? message
    }
  } catch {
    // A response with no JSON body at all -- a proxy error, or the server being down. The
    // status line is all there is, and it is better than "unexpected token < in JSON".
  }
  return new ApiError(
    response.status,
    code,
    message,
    Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : undefined,
  )
}

/**
 * Exchange a password for a token, and refuse anything that is not an admin.
 *
 * The refusal is here, in the client, *and* on every route this dashboard calls: the server
 * lets any account read the answer configuration (`routes/config.py`), so a non-admin login is
 * answered with a perfectly good token. Keeping it would mean a dashboard that signs somebody
 * in and then 403s on every page, so the token is revoked immediately -- not merely dropped,
 * which would leave it live until its TTL ran out.
 */
export async function signIn(email: string, password: string): Promise<LoginResponse> {
  const session = await api<LoginResponse>('/v1/auth/login', {
    method: 'POST',
    body: { email, password },
    token: null,
    anonymous: true,
  })
  if (session.user.role !== 'admin') {
    await api('/v1/auth/logout', { method: 'POST', token: session.token, anonymous: true }).catch(
      () => undefined,
    )
    throw new ApiError(
      403,
      'not_admin',
      'this dashboard is for admin accounts. Your account can read the answer settings over ' +
        'the API, but not sign in here.',
    )
  }
  return session
}

export async function signOut(token: string): Promise<void> {
  // Best effort: the local session is dropped either way, and a token that outlives a failed
  // logout expires on its own.
  await api('/v1/auth/logout', { method: 'POST', token, anonymous: true }).catch(() => undefined)
}
