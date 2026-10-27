/**
 * Starting a coach run: who you were (a profile), what was said (the transcript), and which prompt
 * set to tune.
 *
 * The transcript has to say who spoke each line as "They:" (the interviewer) or "You:". One
 * exported from a meeting tool names people instead, so the speakers are found and each is mapped
 * here; a recorded session is already in that shape.
 *
 * Opened from a finished session (`sessionId`), the form starts filled in from it: its transcript,
 * and the profile it was started with, as it was then. The run is then started with the session's
 * id too, so the run and the session point at each other.
 */

import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'

import { applySpeakers, detectSpeakers, isLabelled, transcriptFromTurns, type SpeakerRole } from '@shared/coach'
import type { CoachRunSummary, Profile, PromptSet, SessionRow, TranscriptTurn } from '@shared/types'

import { Banner, Button, Card, Spinner, inputStyles, messageOf } from '../../ui'
import { formatDate } from '../SessionView'
import { BackButton } from './parts'

/** The server's limits: `MAX_TRANSCRIPT_CHARS`, `PROFILE_TITLE_MAX`, `PROFILE_CONTENT_MAX`. */
const TRANSCRIPT_MAX = 200_000
const TITLE_MAX = 120
const PROFILE_MAX = 20_000

/** A native select, drawn like the rest of the app's: its own chevron, clear of the edge. */
function Select({
  value,
  onChange,
  label,
  disabled,
  className = '',
  children,
}: {
  value: string
  onChange: (value: string) => void
  label: string
  disabled?: boolean
  className?: string
  children: ReactNode
}) {
  return (
    <div className={`relative min-w-0 ${className}`}>
      <select
        className={`${inputStyles} cursor-pointer appearance-none truncate pr-9`}
        value={value}
        disabled={disabled}
        aria-label={label}
        onChange={(event) => onChange(event.target.value)}
      >
        {children}
      </select>
      <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-zinc-500">
        <path d="M4 6l4 4 4-4" />
      </svg>
    </div>
  )
}

export function NewRun({
  onCancel,
  onStarted,
  onOpenRun,
  sessionId,
  backLabel = 'Back to runs',
}: {
  onCancel: () => void
  onStarted: (id: string) => void
  onOpenRun: (id: string) => void
  /** A finished session to start from. */
  sessionId?: string
  backLabel?: string
}) {
  const [sets, setSets] = useState<PromptSet[] | null>(null)
  const [profiles, setProfiles] = useState<Profile[] | null>(null)
  const [sessions, setSessions] = useState<SessionRow[] | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)

  const [setId, setSetId] = useState('')
  const [profileMode, setProfileMode] = useState<'saved' | 'inline'>('saved')
  const [profileId, setProfileId] = useState('')
  const [profileTitle, setProfileTitle] = useState('')
  const [profileText, setProfileText] = useState('')
  const [raw, setRaw] = useState('')
  const [source, setSource] = useState<string | null>(null)
  /** The session the transcript was loaded from, while it is still that session's. */
  const [fromSessionId, setFromSessionId] = useState<string | null>(null)
  const [roles, setRoles] = useState<Record<string, SpeakerRole>>({})
  const [autoRun, setAutoRun] = useState(false)

  const [busy, setBusy] = useState(false)
  const [loadingSession, setLoadingSession] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [activeRun, setActiveRun] = useState<CoachRunSummary | null>(null)

  useEffect(() => {
    let stopped = false
    void (async () => {
      try {
        const [setRows, profileRows, sessionPage, settings] = await Promise.all([
          window.ms.promptSets.list(),
          window.ms.profiles.list(),
          window.ms.sessions.list(null).catch(() => ({ sessions: [] as SessionRow[], next_cursor: null })),
          window.ms.settings.get(),
        ])
        if (stopped) return
        setSets(setRows)
        setProfiles(profileRows)
        setSessions(sessionPage.sessions.filter((row) => !row.live && row.turn_count > 0))
        setSetId(setRows.find((set) => set.id === settings.promptSetId)?.id ?? setRows[0]?.id ?? '')
        const profile = profileRows.find((row) => row.id === settings.profileId) ?? profileRows[0]
        setProfileId(profile?.id ?? '')
        if (!profileRows.length) setProfileMode('inline')
      } catch (cause) {
        if (!stopped) setLoadError(messageOf(cause) || 'The server could not be reached.')
      }
    })()
    return () => {
      stopped = true
    }
  }, [])

  const speakers = useMemo(() => detectSpeakers(raw), [raw])
  const labelled = isLabelled(speakers)
  const speakerKeys = speakers.map((s) => s.key).join('\n')

  // A new set of speakers starts from the guesses; one the user already mapped keeps its role.
  useEffect(() => {
    setRoles((current) => {
      const next: Record<string, SpeakerRole> = {}
      for (const speaker of speakers) next[speaker.key] = current[speaker.key] ?? speaker.guess
      return next
    })
  }, [speakerKeys]) // eslint-disable-line react-hooks/exhaustive-deps

  const transcript = useMemo(() => (labelled ? raw.trim() : applySpeakers(raw, roles)), [labelled, raw, roles])
  const mapped = Object.values(roles)
  const turns = transcript ? transcript.split('\n').filter((line) => /^(They|You):/i.test(line)).length : 0

  const transcriptProblem = !raw.trim()
    ? 'Paste or import the interview transcript.'
    : speakers.length === 0
      ? 'No speakers found. Each turn needs to start with who said it, like "They:" or "Sarah:".'
      : !labelled && (!mapped.includes('They') || !mapped.includes('You'))
        ? 'Map at least one speaker to They (the interviewer) and one to You.'
        : transcript.length > TRANSCRIPT_MAX
          ? `The transcript is longer than ${TRANSCRIPT_MAX.toLocaleString()} characters.`
          : null
  const profileProblem =
    profileMode === 'saved'
      ? profileId
        ? null
        : 'Pick a profile.'
      : !profileTitle.trim() || !profileText.trim()
        ? 'Give the profile a title and the text.'
        : null
  const canStart = Boolean(setId) && !transcriptProblem && !profileProblem && !busy

  const importInto = async (title: string, apply: (name: string, text: string) => void) => {
    setError(null)
    try {
      const file = await window.ms.coach.importFile(title)
      if (file) apply(file.name, file.text)
    } catch (cause) {
      setError(messageOf(cause))
    }
  }

  const fromSession = async (id: string) => {
    if (!id) return
    setLoadingSession(true)
    setError(null)
    try {
      const turns: TranscriptTurn[] = []
      let after: number | null = null
      const detail = window.ms.sessions.get(id)
      detail.catch(() => undefined) // read below; an early failure is not unhandled
      do {
        const page = await window.ms.sessions.transcript(id, after)
        turns.push(...page.turns)
        after = page.next_after_turn_no
      } while (after !== null)
      const { session } = await detail
      const text = transcriptFromTurns(turns)
      if (!text) throw new Error('That session has no transcript.')
      setRaw(text)
      setFromSessionId(id)
      setSource(`Your session of ${formatDate(session.started_at)}`)
      // Grade it against what the session knew about you: the profile as it was when the
      // session started. The saved one when it is unchanged, its copy otherwise.
      const snapshot = session.profile
      if (snapshot) {
        const saved = snapshot.id ? profiles?.find((p) => p.id === snapshot.id) : undefined
        if (saved && saved.content.trim() === snapshot.content.trim()) {
          setProfileMode('saved')
          setProfileId(saved.id)
        } else if (snapshot.content.trim()) {
          setProfileMode('inline')
          setProfileTitle(snapshot.title.slice(0, TITLE_MAX))
          setProfileText(snapshot.content.slice(0, PROFILE_MAX))
        }
      }
    } catch (cause) {
      setError(messageOf(cause) || 'The server could not be reached.')
    } finally {
      setLoadingSession(false)
    }
  }

  // Opened from a session: fill the form from it once the profiles are in.
  const prefilled = useRef(false)
  useEffect(() => {
    if (!sessionId || !profiles || prefilled.current) return
    prefilled.current = true
    void fromSession(sessionId)
  }, [sessionId, profiles]) // eslint-disable-line react-hooks/exhaustive-deps

  const start = async () => {
    if (!canStart) return
    setBusy(true)
    setError(null)
    setActiveRun(null)
    try {
      const run = await window.ms.coach.create({
        prompt_set_id: setId,
        transcript,
        ...(fromSessionId ? { session_id: fromSessionId } : {}),
        ...(profileMode === 'saved'
          ? { profile_id: profileId }
          : { profile: { title: profileTitle.trim(), content: profileText.trim() } }),
        auto_run: autoRun,
      })
      onStarted(run.id)
    } catch (cause) {
      const message = messageOf(cause) || 'The server could not be reached.'
      setError(message)
      setBusy(false)
      // Only one run at a time: offer the one in the way.
      if (/already have a coach run/i.test(message)) {
        const runs = await window.ms.coach.list().catch(() => [])
        setActiveRun(runs.find((r) => ['queued', 'running', 'waiting', 'paused'].includes(r.status)) ?? null)
      }
    }
  }

  if (loadError) {
    return (
      <Shell onCancel={onCancel} backLabel={backLabel}>
        <Banner kind="error">{loadError}</Banner>
      </Shell>
    )
  }
  if (!sets || !profiles) {
    return (
      <Shell onCancel={onCancel} backLabel={backLabel}>
        <Spinner label="Loading" />
      </Shell>
    )
  }

  return (
    <Shell onCancel={onCancel} backLabel={backLabel}>
      <div className="space-y-4">
        <Card className="space-y-3 px-4 py-4">
          <StepTitle n={1} title="Prompt set to tune" />
          {sets.length === 0 ? (
            <Banner kind="info">
              The coach tunes one of your own prompt sets. Create one from the dashboard first (Prompt set → New).
            </Banner>
          ) : (
            <Select value={setId} onChange={setSetId} label="Prompt set">
              {sets.map((set) => (
                <option key={set.id} value={set.id}>
                  {set.tag}
                </option>
              ))}
            </Select>
          )}
        </Card>

        <Card className="space-y-3 px-4 py-4">
          <div className="flex items-center justify-between gap-2">
            <StepTitle n={2} title="Profile" hint="Who you are and the role you are going for" />
            <Segmented
              value={profileMode}
              onChange={setProfileMode}
              options={[
                { value: 'saved', label: 'Saved profile', disabled: !profiles.length },
                { value: 'inline', label: 'Paste or import' },
              ]}
            />
          </div>
          {profileMode === 'saved' ? (
            <Select value={profileId} onChange={setProfileId} label="Profile">
              {profiles.map((profile) => (
                <option key={profile.id} value={profile.id}>
                  {profile.title}
                </option>
              ))}
            </Select>
          ) : (
            <div className="space-y-2">
              <div className="flex gap-2">
                <input
                  className={inputStyles}
                  placeholder="Title, e.g. Senior backend, payments"
                  value={profileTitle}
                  maxLength={TITLE_MAX}
                  onChange={(e) => setProfileTitle(e.target.value)}
                />
                <Button
                  onClick={() =>
                    void importInto('Import a profile', (name, text) => {
                      setProfileText(text.slice(0, PROFILE_MAX))
                      if (!profileTitle.trim()) setProfileTitle(name.replace(/\.[^.]+$/, '').slice(0, TITLE_MAX))
                    })
                  }
                >
                  <FileIcon />
                  Import
                </Button>
              </div>
              <textarea
                className={`${inputStyles} min-h-[120px] resize-y text-[13px] leading-relaxed`}
                placeholder="Who you are, the role, and how you want questions answered."
                value={profileText}
                maxLength={PROFILE_MAX}
                onChange={(e) => setProfileText(e.target.value)}
              />
            </div>
          )}
        </Card>

        <Card className="space-y-3 px-4 py-4">
          <div className="flex items-center justify-between gap-2">
            <StepTitle n={3} title="The interview" hint={source ?? 'Every turn starts with who said it.'} />
            <div className="flex items-center gap-2">
              {sessions && sessions.length ? (
                <Select
                  className="w-56 [&>select]:h-8 [&>select]:py-0 [&>select]:text-xs"
                  value=""
                  disabled={loadingSession}
                  label="Use a recorded session"
                  onChange={(id) => void fromSession(id)}
                >
                  <option value="">{loadingSession ? 'Loading…' : 'Use a recorded session…'}</option>
                  {sessions.map((row) => (
                    <option key={row.id} value={row.id}>
                      {formatDate(row.started_at)}
                      {row.profile ? ` · ${row.profile.title}` : ''} · {row.turn_count} lines
                    </option>
                  ))}
                </Select>
              ) : null}
              <Button
                onClick={() =>
                  void importInto('Import an interview transcript', (name, text) => {
                    setRaw(text)
                    setSource(name)
                    setFromSessionId(null)
                  })
                }
              >
                <FileIcon />
                Import
              </Button>
            </div>
          </div>
          <textarea
            className={`${inputStyles} min-h-[200px] resize-y font-mono text-[12px] leading-relaxed`}
            placeholder={'They: Thanks for joining. Can you walk me through your background?\nYou: Sure. I’m a backend engineer…'}
            value={raw}
            spellCheck={false}
            onChange={(e) => {
              setRaw(e.target.value)
              if (!e.target.value) setSource(null)
            }}
          />
          {speakers.length && !labelled ? (
            <SpeakerMap speakers={speakers} roles={roles} onChange={(key, role) => setRoles((r) => ({ ...r, [key]: role }))} />
          ) : null}
          {raw.trim() ? (
            transcriptProblem ? (
              <p className="text-xs text-amber-300">{transcriptProblem}</p>
            ) : (
              <p className="text-xs text-zinc-500">
                {turns} turns · {transcript.length.toLocaleString()} characters
                {labelled ? ' · labelled They / You' : ''}
              </p>
            )
          ) : null}
        </Card>

        <Card className="px-4 py-3.5">
          <label className="flex cursor-pointer items-start gap-3">
            <input
              type="checkbox"
              className="mt-0.5 h-4 w-4 accent-accent-500"
              checked={autoRun}
              onChange={(e) => setAutoRun(e.target.checked)}
            />
            <span>
              <span className="block text-[13px] font-medium text-zinc-200">Run straight through</span>
              <span className="block text-xs text-zinc-500">
                Skip checking the questions and reviewing the grades, and start the first rewrite on every question. It
                still waits for you after that round, and before changing your prompt set.
              </span>
            </span>
          </label>
        </Card>

        {error ? (
          <Banner kind="error">
            {error}
            {activeRun ? (
              <Button size="sm" className="ml-2" onClick={() => onOpenRun(activeRun.id)}>
                Open it
              </Button>
            ) : null}
          </Banner>
        ) : null}

        <div className="flex items-center justify-between gap-3">
          <p className="text-xs text-zinc-500">
            A run takes a few minutes and makes many model calls on the server. It counts toward your daily limit.
          </p>
          <div className="flex shrink-0 gap-2">
            <Button variant="subtle" onClick={onCancel}>
              Cancel
            </Button>
            <Button variant="primary" disabled={!canStart} onClick={() => void start()}>
              {busy ? 'Starting…' : 'Start'}
            </Button>
          </div>
        </div>
      </div>
    </Shell>
  )
}

function Shell({ onCancel, backLabel, children }: { onCancel: () => void; backLabel: string; children: ReactNode }) {
  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="w-full px-5 py-5">
        <div className="mb-4 flex items-center gap-1.5">
          <BackButton label={backLabel} onClick={onCancel} />
          <h2 className="text-[15px] font-semibold tracking-tight">New coach run</h2>
        </div>
        {children}
      </div>
    </div>
  )
}

function StepTitle({ n, title, hint }: { n: number; title: string; hint?: string }) {
  return (
    <div className="flex min-w-0 flex-1 items-baseline gap-2">
      <span className="flex h-5 w-5 shrink-0 items-center justify-center self-center rounded-full bg-accent-500/20 text-[11px] font-semibold text-accent-300">
        {n}
      </span>
      <h3 className="shrink-0 whitespace-nowrap text-[14px] font-semibold tracking-tight text-zinc-100">{title}</h3>
      {hint ? <span className="min-w-0 truncate text-xs text-zinc-500">{hint}</span> : null}
    </div>
  )
}

function SpeakerMap({
  speakers,
  roles,
  onChange,
}: {
  speakers: ReturnType<typeof detectSpeakers>
  roles: Record<string, SpeakerRole>
  onChange: (key: string, role: SpeakerRole) => void
}) {
  return (
    <div className="rounded-lg bg-white/[0.03] px-3 py-2.5 ring-1 ring-inset ring-white/[0.06]">
      <p className="mb-2 text-xs text-zinc-400">Who is who? The coach needs the interviewer as They and you as You.</p>
      <div className="space-y-1.5">
        {speakers.map((speaker) => (
          <div key={speaker.key} className="flex items-center gap-3">
            <span className="min-w-0 flex-1 truncate text-[13px] text-zinc-200">
              {speaker.name}
              <span className="ml-2 text-xs text-zinc-500">
                {speaker.lines} line{speaker.lines === 1 ? '' : 's'}
              </span>
            </span>
            <Segmented
              value={roles[speaker.key] ?? speaker.guess}
              onChange={(role) => onChange(speaker.key, role)}
              options={[
                { value: 'They', label: 'They' },
                { value: 'You', label: 'You' },
                { value: 'text', label: 'Not a speaker' },
              ]}
            />
          </div>
        ))}
      </div>
    </div>
  )
}

function Segmented<T extends string>({
  value,
  onChange,
  options,
}: {
  value: T
  onChange: (value: T) => void
  options: { value: T; label: string; disabled?: boolean }[]
}) {
  return (
    <div className="inline-flex shrink-0 rounded-lg bg-white/[0.04] p-0.5 ring-1 ring-inset ring-white/[0.06]">
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          disabled={option.disabled}
          onClick={() => onChange(option.value)}
          className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors disabled:opacity-40 ${
            value === option.value ? 'bg-white/[0.1] text-zinc-100' : 'text-zinc-500 hover:text-zinc-200'
          }`}
        >
          {option.label}
        </button>
      ))}
    </div>
  )
}

function FileIcon() {
  return (
    <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M9 2H4.5A1.5 1.5 0 0 0 3 3.5v9A1.5 1.5 0 0 0 4.5 14h7a1.5 1.5 0 0 0 1.5-1.5V6L9 2z" />
      <path d="M9 2v4h4M8 8.5v3.5M6.3 10.3L8 12l1.7-1.7" />
    </svg>
  )
}

