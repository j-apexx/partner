/**
 * Profiles: the role prompts a session starts with.
 *
 * A profile is a title and a prompt -- who you are and what you are interviewing for. They are
 * stored on the server, per account, so they follow you to another machine. Pick one, press
 * Start, and every ask of that session carries its prompt. The session also records which one
 * it was, as it was then, which is what the session view's Profile tab shows.
 *
 * Two pieces: the list you pick from (`ProfileList`), and the editor that opens over the
 * dashboard to create or change one (`ProfileEditor`).
 */

import { useEffect, useRef, useState } from 'react'

import type { Profile, ProfileInput } from '@shared/types'

import { Banner, Button, Card, Field, RowDelete, Spinner, inputStyles, messageOf } from '../ui'

/** The same limits the server enforces (`PROFILE_TITLE_MAX`, `PROFILE_CONTENT_MAX`). */
const TITLE_MAX = 120
const CONTENT_MAX = 20000

export function ProfileList({
  profiles,
  error,
  selectedId,
  onSelect,
  onNew,
  onEdit,
  onDelete,
}: {
  /** `null` while loading. */
  profiles: Profile[] | null
  error: string | null
  selectedId: string
  onSelect: (id: string) => void
  onNew: () => void
  onEdit: (profile: Profile) => void
  onDelete: (id: string) => Promise<void>
}) {
  const [query, setQuery] = useState('')
  const needle = query.trim().toLowerCase()
  const shown = needle
    ? (profiles ?? []).filter(
        (profile) =>
          profile.title.toLowerCase().includes(needle) || profile.content.toLowerCase().includes(needle),
      )
    : (profiles ?? [])

  return (
    <Card className="flex min-h-0 flex-1 flex-col">
      <div className="flex items-start justify-between gap-2 px-4 pb-2 pt-4">
        <div>
          <h2 className="text-[15px] font-semibold tracking-tight">Profiles</h2>
          <p className="text-xs text-zinc-500">Who you are and the role you are going for</p>
        </div>
        <Button variant="subtle" size="sm" onClick={onNew}>
          <PlusIcon />
          New
        </Button>
      </div>

      {error ? (
        <div className="px-4 pb-2">
          <Banner kind="warning">{error}</Banner>
        </div>
      ) : null}

      {profiles && profiles.length > 0 ? (
        <div className="px-4 pb-2">
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Escape') setQuery('')
            }}
            placeholder="Search profiles"
            aria-label="Search profiles"
            className={`${inputStyles} py-1.5 text-[13px]`}
          />
        </div>
      ) : null}

      <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
        {profiles === null ? (
          <div className="p-3">
            <Spinner label="Loading profiles" />
          </div>
        ) : profiles.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center px-6 py-8 text-center">
            <p className="text-sm font-medium text-zinc-300">No profiles yet</p>
            <p className="mt-1 max-w-[16rem] text-xs text-zinc-500">
              A profile tells the assistant who you are and what the interview is for. Create one
              to start a session.
            </p>
            <Button variant="primary" size="sm" className="mt-4" onClick={onNew}>
              Create profile
            </Button>
          </div>
        ) : shown.length === 0 ? (
          <p className="px-3 py-6 text-center text-xs text-zinc-500">No profiles match “{query.trim()}”</p>
        ) : (
          <ul className="space-y-1" role="radiogroup" aria-label="Profiles">
            {shown.map((profile) => {
              const selected = profile.id === selectedId
              return (
                <li key={profile.id} className="relative">
                  <button
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    onClick={() => onSelect(profile.id)}
                    onDoubleClick={() => onEdit(profile)}
                    className={`flex w-full items-start gap-3 rounded-lg px-3 py-2.5 pr-[4.75rem] text-left transition-colors ${
                      selected
                        ? 'bg-accent-500/10 ring-1 ring-inset ring-accent-500/40'
                        : 'hover:bg-white/[0.04]'
                    }`}
                  >
                    <span
                      className={`mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full border ${
                        selected ? 'border-accent-400 bg-accent-500' : 'border-zinc-600'
                      }`}
                    >
                      {selected ? <span className="h-1.5 w-1.5 rounded-full bg-white" /> : null}
                    </span>
                    <span className="min-w-0">
                      <span className="block truncate text-sm font-medium text-zinc-100">{profile.title}</span>
                      <span className="mt-0.5 line-clamp-2 text-xs leading-relaxed text-zinc-500">
                        {profile.content}
                      </span>
                    </span>
                  </button>
                  <button
                    type="button"
                    title="Edit profile"
                    aria-label={`Edit ${profile.title}`}
                    onClick={() => onEdit(profile)}
                    className="absolute right-2 top-2 flex h-7 w-7 items-center justify-center rounded-md text-zinc-600 transition hover:bg-white/[0.08] hover:text-zinc-100"
                  >
                    <PencilIcon />
                  </button>
                  <RowDelete
                    label={`Delete ${profile.title}`}
                    prompt="Delete this profile?"
                    onConfirm={() => onDelete(profile.id)}
                    className="right-10 top-2"
                  />
                </li>
              )
            })}
          </ul>
        )}
      </div>
    </Card>
  )
}

/**
 * Create or edit a profile, over the dashboard.
 *
 * Starts below the title bar rather than covering it: Electron computes the window's drag
 * region from `-webkit-app-region` regardless of what is stacked on top, so an overlay across
 * the title bar would drag the window when you meant to click it.
 */
export function ProfileEditor({
  profile,
  starter,
  onSaved,
  onDeleted,
  onClose,
}: {
  /** `null` to create a new one. */
  profile: Profile | null
  /** The text a new profile starts with. */
  starter: string
  onSaved: (profile: Profile) => void
  onDeleted: (id: string) => void
  onClose: () => void
}) {
  const [title, setTitle] = useState(profile?.title ?? '')
  const [content, setContent] = useState(profile?.content ?? starter)
  const [busy, setBusy] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const titleInput = useRef<HTMLInputElement | null>(null)

  useEffect(() => titleInput.current?.focus(), [])

  const valid = title.trim().length > 0 && content.trim().length > 0
  const dirty = profile === null || title !== profile.title || content !== profile.content

  const save = async () => {
    if (!valid || busy) return
    setBusy(true)
    setError(null)
    try {
      const input: ProfileInput = { title: title.trim(), content }
      const saved = profile
        ? await window.ms.profiles.update(profile.id, input)
        : await window.ms.profiles.create(input)
      onSaved(saved)
    } catch (cause) {
      setError(messageOf(cause))
      setBusy(false)
    }
  }

  const remove = async () => {
    if (!profile || busy) return
    setBusy(true)
    setError(null)
    try {
      await window.ms.profiles.remove(profile.id)
      onDeleted(profile.id)
    } catch (cause) {
      setError(messageOf(cause))
      setBusy(false)
    }
  }

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
      if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
        event.preventDefault()
        void save()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  return (
    <div
      className="fixed inset-x-0 bottom-0 top-10 z-20 flex items-center justify-center bg-black/60 p-6"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose()
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={profile ? 'Edit profile' : 'New profile'}
        className="flex max-h-full w-full max-w-2xl flex-col rounded-xl border border-white/[0.08] bg-zinc-900 shadow-2xl shadow-black/50"
      >
        <div className="border-b border-white/[0.06] px-5 py-3.5">
          <h2 className="text-[15px] font-semibold tracking-tight">{profile ? 'Edit profile' : 'New profile'}</h2>
          <p className="text-xs text-zinc-500">
            {profile
              ? 'Changes apply to sessions you start from now on. Past sessions keep the version they used.'
              : 'The prompt is sent with every question you ask during a session.'}
          </p>
        </div>

        <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto px-5 py-4">
          <Field label="Title">
            <input
              ref={titleInput}
              className={inputStyles}
              value={title}
              maxLength={TITLE_MAX}
              placeholder="e.g. Senior Cloud Network Engineer at Acme"
              onChange={(event) => setTitle(event.target.value)}
            />
          </Field>
          <label className="flex min-h-0 flex-1 flex-col">
            <span className="mb-1.5 flex items-baseline justify-between text-[13px] font-medium text-zinc-300">
              Prompt
              <span className="font-mono text-[11px] font-normal text-zinc-600">
                {content.length.toLocaleString()} / {CONTENT_MAX.toLocaleString()}
              </span>
            </span>
            <textarea
              className={`${inputStyles} min-h-[260px] flex-1 resize-none text-[13px] leading-relaxed`}
              value={content}
              maxLength={CONTENT_MAX}
              spellCheck={false}
              placeholder="Who you are, the role, and how you want questions answered."
              onChange={(event) => setContent(event.target.value)}
            />
          </label>
          {error ? <Banner kind="error">{error}</Banner> : null}
        </div>

        <div className="flex items-center justify-between gap-2 border-t border-white/[0.06] px-5 py-3">
          <div>
            {profile ? (
              confirmDelete ? (
                <span className="flex items-center gap-2 text-xs text-zinc-400">
                  Delete this profile?
                  <Button variant="danger" size="sm" onClick={() => void remove()} disabled={busy}>
                    Delete
                  </Button>
                  <Button variant="subtle" size="sm" onClick={() => setConfirmDelete(false)}>
                    Keep
                  </Button>
                </span>
              ) : (
                <Button variant="danger" size="sm" onClick={() => setConfirmDelete(true)} disabled={busy}>
                  Delete
                </Button>
              )
            ) : null}
          </div>
          <div className="flex items-center gap-2">
            <Button variant="subtle" onClick={onClose}>
              Cancel
            </Button>
            <Button variant="primary" onClick={() => void save()} disabled={!valid || !dirty || busy}>
              {busy ? 'Saving…' : profile ? 'Save' : 'Create'}
            </Button>
          </div>
        </div>
      </div>
    </div>
  )
}

function PlusIcon() {
  return (
    <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
      <path d="M8 3v10M3 8h10" />
    </svg>
  )
}

function PencilIcon() {
  return (
    <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round">
      <path d="M10.5 3.5l2 2L6 12H4v-2l6.5-6.5z" />
    </svg>
  )
}
