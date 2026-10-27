/**
 * A coach run, kept live: read once, then every event folded in as the socket delivers it.
 *
 * The socket starts from the first event, so the activity feed has the run's whole history and
 * not just what happened while the page was open. Folding is idempotent for everything the
 * fetched run already holds (see `reduce`), so starting from zero costs nothing but the replay.
 */

import { useCallback, useEffect, useRef, useState } from 'react'

import { initialView, reduce, ready, type CoachView } from '@shared/coach'
import type { CoachCommand } from '@shared/protocol'
import type { CoachRun } from '@shared/types'

import { messageOf } from '../ui'
import { CoachSocket } from './socket'

export interface CoachRunHandle {
  view: CoachView | null
  /** Why the run could not be loaded or watched. */
  error: string | null
  connection: 'connecting' | 'open' | 'closed'
  /** Send a command; resolves to an error message, or null when it was taken. */
  send: (command: CoachCommand) => Promise<string | null>
  /** Carry on an interrupted or failed run. */
  resume: () => Promise<string | null>
}

export function useCoachRun(runId: string): CoachRunHandle {
  const [view, setView] = useState<CoachView | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [connection, setConnection] = useState<'connecting' | 'open' | 'closed'>('connecting')
  const socketRef = useRef<CoachSocket | null>(null)

  useEffect(() => {
    let stopped = false

    void (async () => {
      try {
        const [run, config] = await Promise.all([window.ms.coach.get(runId), window.ms.coach.streamConfig()])
        if (stopped) return
        setView(initialView(run))
        if (!config.token) {
          setError('Sign in again to watch this run live.')
          return
        }
        const socket = new CoachSocket(config.url, config.token, runId, {
          ready: (active) => setView((current) => (current ? ready(current, active) : current)),
          event: (frame) => setView((current) => (current ? reduce(current, frame) : current)),
          connection: setConnection,
          refused: (message) => setError(message),
        })
        socketRef.current = socket
        socket.start()
      } catch (cause) {
        if (!stopped) setError(messageOf(cause) || 'The server could not be reached.')
      }
    })()

    return () => {
      stopped = true
      socketRef.current?.stop()
      socketRef.current = null
    }
  }, [runId])

  const send = useCallback(
    async (command: CoachCommand) => {
      try {
        await window.ms.coach.command(runId, command)
        return null
      } catch (cause) {
        return messageOf(cause) || 'The server could not be reached.'
      }
    },
    [runId],
  )

  const resume = useCallback(async () => {
    try {
      const run: CoachRun = await window.ms.coach.resume(runId)
      setView((current) => (current ? ready({ ...current, run: { ...current.run, status: run.status } }, true) : current))
      return null
    } catch (cause) {
      return messageOf(cause) || 'The server could not be reached.'
    }
  }, [runId])

  return { view, error, connection, send, resume }
}
