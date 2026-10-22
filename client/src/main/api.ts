/**
 * The one place this app talks to the server over HTTP -- and it is in the main process.
 *
 * **Why not in the renderer, like the dashboard does it.** The dashboard is served *by* the API,
 * so its requests are same-origin and relative, which is what keeps CORS, a preflight per write
 * and a cross-site bearer token out of that design (see `dashboard/src/api/client.ts`). This
 * app is loaded from a dev server or from `file://`, so every request would be cross-origin: it
 * would need CORS middleware on a server that deliberately has none. Node's `fetch` has no such
 * check. The bearer token then never enters the web context either, which is the second reason.
 *
 * Three rules hold for every request, exactly as they do in the dashboard's client:
 *
 * * the server's `{"detail": {code, message}}` is preserved -- those messages are written to be
 *   read by whoever caused them (`UNAVAILABLE_HELP` in `server/src/auth.py` names the command
 *   to run), so the UI displays the message rather than inventing one;
 * * any 401 ends the session everywhere at once, because tokens are revoked server-side (a
 *   logout, a password change, a demotion, a deleted account) and any request can be the one
 *   that finds out;
 * * the token is attached here, so no call site passes it.
 */

import { SERVER_URL } from '@shared/server'
import type { ApiErrorShape } from '@shared/types'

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

  /** IPC flattens an Error to its message, so it crosses as a plain object instead. */
  toShape(): ApiErrorShape {
    return { status: this.status, code: this.code, message: this.message, retryAfterS: this.retryAfterS }
  }
}

interface Options {
  method?: 'GET' | 'POST' | 'PATCH' | 'DELETE'
  body?: unknown
  /** A specific token, for the calls made before a session exists. */
  token?: string | null
  /** Opts out of the global 401 handler, so a failed sign-in does not look like a logout. */
  anonymous?: boolean
}

// Trailing slashes would double up in every path below.
const origin = SERVER_URL.replace(/\/+$/, '')
let bearer: string | null = null
let onUnauthorized: (() => void) | null = null

export function getOrigin(): string {
  return origin
}

export function setBearer(token: string | null): void {
  bearer = token
}

export function setUnauthorizedHandler(handler: (() => void) | null): void {
  onUnauthorized = handler
}

export async function api<T>(path: string, options: Options = {}): Promise<T> {
  const { method = 'GET', body, token, anonymous = false } = options
  const headers: Record<string, string> = {}
  const presented = token !== undefined ? token : bearer
  if (presented) headers.authorization = `Bearer ${presented}`
  if (body !== undefined) headers['content-type'] = 'application/json'

  let response: Response
  try {
    response = await fetch(`${origin}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch (cause) {
    // A server that is not running, a wrong URL, a laptop with no network. The most common
    // failure of the first launch, so it says where it was looking.
    throw new ApiError(0, 'unreachable', `could not reach ${origin}: ${(cause as Error).message}`)
  }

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
    // No JSON body at all -- a proxy error, or something that is not this server. The status
    // line is all there is, and it beats "unexpected token < in JSON".
  }
  return new ApiError(
    response.status,
    code,
    message,
    Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : undefined,
  )
}

/** `http://host:8000` -> `ws://host:8000/v1/stream`, one of the two URLs the renderer gets. */
export function streamUrlFor(url: string = origin, path = '/v1/stream'): string {
  const parsed = new URL(url)
  parsed.protocol = parsed.protocol === 'https:' ? 'wss:' : 'ws:'
  parsed.pathname = path
  parsed.search = ''
  return parsed.toString()
}

/** `ws://host:8000/v1/join`, where a guest joins a shared session. */
export function joinUrlFor(url: string = origin): string {
  return streamUrlFor(url, '/v1/join')
}
