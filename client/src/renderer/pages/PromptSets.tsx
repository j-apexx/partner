/**
 * Prompt sets: your own answer prompts, on the Pro and Max plans.
 *
 * The server writes every answer under two prompts of its own: one for the full answer and one
 * for the quick answer shown first. On Pro and Max you can keep several sets of your own, each
 * under a tag name, and pick one before starting a session; that session is then answered under
 * the set's prompts instead. "Server prompts" leaves the server's in charge. On Free none of this
 * is shown, and the server's prompts are always used.
 *
 * Two pieces, like profiles: the picker on the dashboard (`PromptSetPicker`), and the editor
 * that opens over it (`PromptSetEditor`). A new set starts from the server's two prompts.
 *
 * Every change to a set is kept as a version -- yours, and the Interview Coach's -- and the
 * editor lists them, so any earlier one can be restored. A restore is a version too.
 */

import { useEffect, useRef, useState } from 'react'

import type { PromptSet, PromptSetInput, PromptSetVersion } from '@shared/types'

import { Banner, Button, Card, Field, inputStyles, messageOf } from '../ui'
import { formatDate } from './SessionView'

/** The same limits the server enforces (`PROMPT_SET_TAG_MAX`, `PROMPT_SET_CONTRACT_MAX`). */
const TAG_MAX = 80
const CONTRACT_MAX = 20000

export function PromptSetPicker({
  sets,
  error,
  selectedId,
  onSelect,
  onNew,
  onEdit,
}: {
  /** `null` while loading. */
  sets: PromptSet[] | null
  error: string | null
  /** Empty for the server's prompts. */
  selectedId: string
  onSelect: (id: string) => void
  onNew: () => void
  onEdit: (set: PromptSet) => void
}) {
  const selected = sets?.find((set) => set.id === selectedId) ?? null
  return (
    <Card className="px-4 py-3.5">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h2 className="text-[15px] font-semibold tracking-tight">Prompt set</h2>
          <p className="text-xs text-zinc-500">The prompts your answers are written under</p>
        </div>
        <Button variant="subtle" size="sm" onClick={onNew}>
          <PlusIcon />
          New
        </Button>
      </div>
      <div className="mt-2.5 flex items-center gap-2">
        <div className="relative min-w-0 flex-1">
          {/* The native arrow hugs the right edge whatever the padding, so draw our own. */}
          <select
            className={`${inputStyles} cursor-pointer appearance-none truncate pr-9 disabled:cursor-default`}
            aria-label="Prompt set"
            value={selected ? selected.id : ''}
            disabled={sets === null}
            onChange={(event) => onSelect(event.target.value)}
          >
            <option value="">Server prompts</option>
            {(sets ?? []).map((set) => (
              <option key={set.id} value={set.id}>
                {set.tag}
              </option>
            ))}
          </select>
          <ChevronDownIcon />
        </div>
        <Button
          size="md"
          variant="ghost"
          disabled={!selected}
          onClick={() => selected && onEdit(selected)}
          title={selected ? `Edit ${selected.tag}` : 'Pick one of your sets to edit it'}
          aria-label={selected ? `Edit ${selected.tag}` : 'Edit prompt set'}
        >
          <PencilIcon />
        </Button>
      </div>
      {error ? (
        <div className="mt-2.5">
          <Banner kind="warning">{error}</Banner>
        </div>
      ) : null}
    </Card>
  )
}

/**
 * Create or edit a prompt set, over the dashboard. Starts below the title bar for the reason
 * `ProfileEditor` gives.
 */
export function PromptSetEditor({
  set,
  starter,
  onSaved,
  onDeleted,
  onClose,
}: {
  /** `null` to create a new one. */
  set: PromptSet | null
  /** What a new set starts with: the server's two prompts. */
  starter: Pick<PromptSet, 'answer_contract' | 'quick_contract'>
  onSaved: (set: PromptSet) => void
  onDeleted: (id: string) => void
  onClose: () => void
}) {
  const [tag, setTag] = useState(set?.tag ?? '')
  const [answer, setAnswer] = useState(set?.answer_contract ?? starter.answer_contract)
  const [quick, setQuick] = useState(set?.quick_contract ?? starter.quick_contract)
  const [busy, setBusy] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const tagInput = useRef<HTMLInputElement | null>(null)

  useEffect(() => tagInput.current?.focus(), [])

  const valid = tag.trim().length > 0 && answer.trim().length > 0 && quick.trim().length > 0
  const dirty =
    set === null || tag !== set.tag || answer !== set.answer_contract || quick !== set.quick_contract

  const save = async () => {
    if (!valid || busy) return
    setBusy(true)
    setError(null)
    try {
      const input: PromptSetInput = { tag: tag.trim(), answer_contract: answer, quick_contract: quick }
      const saved = set
        ? await window.ms.promptSets.update(set.id, input)
        : await window.ms.promptSets.create(input)
      onSaved(saved)
    } catch (cause) {
      setError(messageOf(cause))
      setBusy(false)
    }
  }

  const remove = async () => {
    if (!set || busy) return
    setBusy(true)
    setError(null)
    try {
      await window.ms.promptSets.remove(set.id)
      onDeleted(set.id)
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
        aria-label={set ? 'Edit prompt set' : 'New prompt set'}
        className="flex max-h-full w-full max-w-3xl flex-col rounded-xl border border-white/[0.08] bg-zinc-900 shadow-2xl shadow-black/50"
      >
        <div className="border-b border-white/[0.06] px-5 py-3.5">
          <h2 className="text-[15px] font-semibold tracking-tight">
            {set ? 'Edit prompt set' : 'New prompt set'}
          </h2>
          <p className="text-xs text-zinc-500">
            {set
              ? 'Changes apply to sessions you start from now on.'
              : 'Starts from the server’s prompts. Edit them to change how your answers are written.'}
          </p>
        </div>

        <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto px-5 py-4">
          <Field label="Tag name">
            <input
              ref={tagInput}
              className={inputStyles}
              value={tag}
              maxLength={TAG_MAX}
              placeholder="e.g. Short and direct"
              onChange={(event) => setTag(event.target.value)}
            />
          </Field>
          <PromptField
            label="Answer prompt"
            hint="How the full answer is written."
            value={answer}
            onChange={setAnswer}
          />
          <PromptField
            label="Quick answer prompt"
            hint="How the short answer shown first is written."
            value={quick}
            onChange={setQuick}
          />
          {set ? <VersionHistory set={set} disabled={busy} onRestored={onSaved} /> : null}
          {error ? <Banner kind="error">{error}</Banner> : null}
        </div>

        <div className="flex items-center justify-between gap-2 border-t border-white/[0.06] px-5 py-3">
          <div>
            {set ? (
              confirmDelete ? (
                <span className="flex items-center gap-2 text-xs text-zinc-400">
                  Delete this prompt set?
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
              {busy ? 'Saving…' : set ? 'Save' : 'Create'}
            </Button>
          </div>
        </div>
      </div>
    </div>
  )
}

const SOURCE_TEXT: Record<PromptSetVersion['source'], string> = {
  initial: 'Before the first change',
  manual: 'Edited by you',
  coach: 'Interview Coach',
  restore: 'Restored',
}

/** The set's saved versions, newest first, each restorable. Read when first opened. */
function VersionHistory({
  set,
  disabled,
  onRestored,
}: {
  set: PromptSet
  disabled: boolean
  onRestored: (set: PromptSet) => void
}) {
  const [open, setOpen] = useState(false)
  const [versions, setVersions] = useState<PromptSetVersion[] | null>(null)
  const [viewing, setViewing] = useState<string | null>(null)
  const [confirming, setConfirming] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!open || versions) return
    window.ms.promptSets.versions(set.id).then(setVersions, (cause) => {
      setVersions([])
      setError(messageOf(cause) || 'The server could not be reached.')
    })
  }, [open, versions, set.id])

  const restore = async (version: PromptSetVersion) => {
    setBusy(true)
    setError(null)
    try {
      onRestored(await window.ms.promptSets.restore(set.id, version.id))
    } catch (cause) {
      setError(messageOf(cause))
      setBusy(false)
    }
  }

  // The newest version is the set as it is now: nothing to restore.
  const current = versions?.[0]?.id

  return (
    <div>
      <button
        type="button"
        onClick={() => setOpen((on) => !on)}
        className="flex items-center gap-1.5 text-[13px] font-medium text-zinc-300 hover:text-zinc-100"
      >
        <svg viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" className={`transition-transform ${open ? 'rotate-90' : ''}`}>
          <path d="M6 4l4 4-4 4" />
        </svg>
        History
        <span className="text-xs font-normal text-zinc-500">every saved version, restorable</span>
      </button>
      {open ? (
        <div className="mt-2 rounded-lg ring-1 ring-inset ring-white/[0.06]">
          {versions === null ? (
            <p className="px-3 py-2 text-xs text-zinc-500">Loading…</p>
          ) : versions.length === 0 ? (
            <p className="px-3 py-2 text-xs text-zinc-500">No versions yet: the first change to this set starts its history.</p>
          ) : (
            <ul className="divide-y divide-white/[0.04]">
              {versions.map((version) => (
                <li key={version.id} className="px-3 py-2">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-[11px] text-zinc-500">v{version.version_no}</span>
                    <span className="text-[12.5px] text-zinc-200">{SOURCE_TEXT[version.source]}</span>
                    <span className="text-xs text-zinc-500">{formatDate(version.created_at)}</span>
                    {version.tag !== set.tag ? <span className="truncate text-xs text-zinc-500">· “{version.tag}”</span> : null}
                    <span className="ml-auto flex shrink-0 items-center gap-1">
                      <Button size="sm" variant="subtle" onClick={() => setViewing(viewing === version.id ? null : version.id)}>
                        {viewing === version.id ? 'Hide' : 'View'}
                      </Button>
                      {version.id === current ? (
                        <span className="px-2 text-[11px] text-zinc-500">Current</span>
                      ) : confirming === version.id ? (
                        <>
                          <Button size="sm" variant="primary" disabled={busy || disabled} onClick={() => void restore(version)}>
                            {busy ? 'Restoring…' : 'Restore'}
                          </Button>
                          <Button size="sm" variant="subtle" onClick={() => setConfirming(null)}>
                            Keep
                          </Button>
                        </>
                      ) : (
                        <Button size="sm" disabled={disabled} onClick={() => setConfirming(version.id)}>
                          Restore…
                        </Button>
                      )}
                    </span>
                  </div>
                  {viewing === version.id ? (
                    <div className="mt-2 grid gap-2 md:grid-cols-2">
                      {[
                        ['Answer prompt', version.answer_contract],
                        ['Quick answer prompt', version.quick_contract],
                      ].map(([label, text]) => (
                        <div key={label}>
                          <p className="mb-1 text-[11px] text-zinc-500">{label}</p>
                          <pre className="selectable max-h-48 overflow-auto whitespace-pre-wrap rounded-md bg-black/20 p-2 font-mono text-[11px] leading-relaxed text-zinc-300">
                            {text}
                          </pre>
                        </div>
                      ))}
                    </div>
                  ) : null}
                </li>
              ))}
            </ul>
          )}
          {error ? (
            <div className="px-3 pb-2">
              <Banner kind="error">{error}</Banner>
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}

function PromptField({
  label,
  hint,
  value,
  onChange,
}: {
  label: string
  hint: string
  value: string
  onChange: (value: string) => void
}) {
  return (
    <label className="flex flex-col">
      <span className="mb-1.5 flex items-baseline justify-between text-[13px] font-medium text-zinc-300">
        <span>
          {label}
          <span className="ml-2 text-xs font-normal text-zinc-500">{hint}</span>
        </span>
        <span className="font-mono text-[11px] font-normal text-zinc-600">
          {value.length.toLocaleString()} / {CONTRACT_MAX.toLocaleString()}
        </span>
      </span>
      <textarea
        className={`${inputStyles} min-h-[200px] resize-y font-mono text-[12px] leading-relaxed`}
        value={value}
        maxLength={CONTRACT_MAX}
        spellCheck={false}
        onChange={(event) => onChange(event.target.value)}
      />
    </label>
  )
}

function PlusIcon() {
  return (
    <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
      <path d="M8 3v10M3 8h10" />
    </svg>
  )
}

function ChevronDownIcon() {
  return (
    <svg
      viewBox="0 0 16 16"
      width="14"
      height="14"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-zinc-500"
    >
      <path d="M4 6l4 4 4-4" />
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
