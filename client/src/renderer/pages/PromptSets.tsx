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
 */

import { useEffect, useRef, useState } from 'react'

import type { PromptSet, PromptSetInput } from '@shared/types'

import { Banner, Button, Card, Field, inputStyles, messageOf } from '../ui'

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
