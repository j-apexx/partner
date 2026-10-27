import { useMemo, useState } from 'react'

import {
  useAddKey,
  useClearCooldown,
  useConfig,
  useDeleteKey,
  usePatchConfig,
  useResetField,
} from '../api/hooks'
import type { ConfigSnapshot, FieldDescriptor, KeyHealth } from '../api/types'
import {
  Badge,
  Confirm,
  ErrorNote,
  Field,
  Modal,
  PageHeader,
  Spinner,
  Time,
  Warnings,
  type Tone,
} from '../components/ui'
import { WhisperSettings } from './WhisperSettings'

/**
 * The answer settings, and the provider keys they run on.
 *
 * Every control here is a thin shell over `/v1/config/llm`, and deliberately so: that API owns
 * the rules (what is editable, what a blank means, which values a provider accepts) and a form
 * that re-implemented any of them would be the copy that goes stale. The inputs are generated
 * from the `fields` descriptor the server sends with every response, so a setting added to
 * `LlmSettings` appears here with the right control and no edit to this file.
 *
 * Two behaviours are worth knowing while reading this:
 *
 * **A change takes effect on the next ask**, mid-meeting, with no restart and no reconnect.
 * Which is also why `warnings` is rendered at the top of the page rather than inside the form:
 * a configuration can turn answers *off* without being invalid -- a provider with no key is the
 * obvious one -- and finding that out mid-interview is the failure that list exists to prevent.
 *
 * **Keys are write-only.** The server returns a fingerprint and, to an admin, the key's last five
 * characters -- never the whole key -- so there is no edit control for a key: you add one, or you
 * delete the one that keeps failing.
 *
 * The two output contracts are settings like any other here, and are the only ones that are
 * *prose* -- the instructions the model gets about how to shape an answer, appended after the
 * role prompt the client sends. They arrive flagged `multiline` and get a textarea; blanking
 * one means the server appends nothing, and Reset restores the built-in text.
 */
export default function SettingsPage() {
  const config = useConfig()

  if (config.isLoading) return <Spinner label="Loading settings" />
  if (config.error) return <ErrorNote error={config.error} />
  if (!config.data) return null

  return (
    <div className="space-y-6">
      <PageHeader
        title="Settings"
        description="How the server transcribes, and what it does when somebody presses the ask key. Stored in the database and applied without a restart."
      />

      <WhisperSettings />

      <h2 className="pt-2 text-sm font-semibold uppercase tracking-wide text-zinc-400">Answers</h2>

      <Warnings warnings={config.data.warnings} />
      <Engines snapshot={config.data} />
      <SettingsForm snapshot={config.data} />
      <Keys snapshot={config.data} />
    </div>
  )
}

function Engines({ snapshot }: { snapshot: ConfigSnapshot }) {
  return (
    <dl className="panel grid grid-cols-1 gap-x-6 gap-y-4 p-5 text-sm sm:grid-cols-3 lg:grid-cols-5">
      <div>
        <dt className="label">Answers</dt>
        <dd className="mt-1 font-mono text-xs text-zinc-300">
          {snapshot.engines.answers ?? <span className="text-amber-300">off</span>}
        </dd>
      </div>
      <div>
        <dt className="label">Pre-answer</dt>
        <dd className="mt-1 font-mono text-xs text-zinc-300">
          {snapshot.engines.answers_quick ?? <span className="text-zinc-500">off</span>}
        </dd>
      </div>
      <div>
        <dt className="label">Fallback</dt>
        <dd className="mt-1 font-mono text-xs text-zinc-300">
          {snapshot.engines.answers_fallback ?? <span className="text-zinc-500">off</span>}
        </dd>
      </div>
      <div>
        <dt className="label">Last changed</dt>
        <dd className="mt-1 text-zinc-300">
          <Time at={snapshot.updated_at} relative />
          {snapshot.updated_by ? (
            <span className="ml-1 text-zinc-500">by {snapshot.updated_by}</span>
          ) : null}
        </dd>
      </div>
      <div>
        <dt className="label">Revision</dt>
        <dd className="mt-1 tabular-nums text-zinc-300" title="how many times this process has rebuilt its answer engines">
          {snapshot.revision}
        </dd>
      </div>
    </dl>
  )
}

/** Settings are grouped by what they configure, which is readable off the field name. */
function groupOf(name: string): string {
  if (name.startsWith('answer_quick_')) return 'Pre-answer stage'
  if (name.startsWith('answer_fallback_')) return 'Answer fallback'
  if (name.startsWith('answer_')) return 'Answer stage'
  if (name.startsWith('screen_')) return 'Screen analysis'
  if (name.startsWith('coach_')) return 'Interview Coach'
  return 'Shared'
}

const GROUP_ORDER = [
  'Answer stage',
  'Answer fallback',
  'Pre-answer stage',
  'Screen analysis',
  'Interview Coach',
  'Shared',
]

function SettingsForm({ snapshot }: { snapshot: ConfigSnapshot }) {
  const patch = usePatchConfig()
  const reset = useResetField()
  // Edits held locally until saved, so one PATCH carries them all: the server applies a patch
  // atomically and answers with the resulting state.
  const [edits, setEdits] = useState<Record<string, unknown>>({})

  const groups = useMemo(() => {
    const editable = Object.entries(snapshot.fields).filter(([, field]) => field.editable)
    const byGroup = new Map<string, [string, FieldDescriptor][]>()
    for (const entry of editable) {
      const group = groupOf(entry[0])
      byGroup.set(group, [...(byGroup.get(group) ?? []), entry])
    }
    return GROUP_ORDER.filter((group) => byGroup.has(group)).map(
      (group) => [group, byGroup.get(group)!] as const,
    )
  }, [snapshot.fields])

  // A half-typed number is a blank input, and blank is not a value for anything but the two
  // nullable caps -- so it is held locally (you have to be able to clear a field to retype it)
  // and dropped on the way out, rather than sent as `""` for the server to refuse.
  const body = useMemo(() => payload(edits, snapshot.fields), [edits, snapshot.fields])
  const dirty = Object.keys(body)

  return (
    <form
      className="space-y-6"
      onSubmit={(event) => {
        event.preventDefault()
        patch.mutate(body, { onSuccess: () => setEdits({}) })
      }}
    >
      {groups.map(([group, fields]) => (
        <section key={group} className="panel overflow-hidden">
          <h2 className="border-b border-zinc-800 bg-zinc-900 px-5 py-2.5 text-sm font-semibold">
            {group}
          </h2>
          <div className="divide-y divide-zinc-800/60">
            {fields.map(([name, field]) => (
              <SettingRow
                key={name}
                name={name}
                field={field}
                source={snapshot.sources[name] ?? 'default'}
                value={name in edits ? edits[name] : snapshot.effective[name]}
                changed={name in edits}
                onChange={(value) =>
                  setEdits((current) =>
                    // Back to the stored value means there is nothing to send for this field.
                    sameValue(value, snapshot.effective[name])
                      ? withoutKey(current, name)
                      : { ...current, [name]: value },
                  )
                }
                onReset={() => {
                  setEdits((current) => withoutKey(current, name))
                  reset.mutate(name)
                }}
                resetting={reset.isPending}
              />
            ))}
          </div>
        </section>
      ))}

      <ErrorNote error={patch.error ?? reset.error} />

      <div className="sticky bottom-4 flex items-center gap-3">
        <button type="submit" className="btn-primary" disabled={patch.isPending || !dirty.length}>
          {patch.isPending ? 'Applying…' : `Apply ${dirty.length || 'no'} change${dirty.length === 1 ? '' : 's'}`}
        </button>
        {dirty.length ? (
          <button type="button" className="btn-ghost" onClick={() => setEdits({})}>
            Discard
          </button>
        ) : null}
        {dirty.length ? (
          <span className="text-xs text-zinc-500">
            Applies to the next ask: {dirty.join(', ')}
          </span>
        ) : null}
      </div>
    </form>
  )
}

function SettingRow({
  name,
  field,
  source,
  value,
  changed,
  onChange,
  onReset,
  resetting,
}: {
  name: string
  field: FieldDescriptor
  source: 'db' | 'default'
  value: unknown
  changed: boolean
  onChange: (value: unknown) => void
  onReset: () => void
  resetting: boolean
}) {
  return (
    <div className="flex flex-wrap items-center gap-3 px-5 py-3">
      <div className="min-w-0 flex-1">
        <label htmlFor={name} className="font-mono text-[13px] text-zinc-200">
          {name}
        </label>
        <div className="mt-0.5 flex items-center gap-2 text-xs text-zinc-500">
          <Badge tone={source === 'db' ? 'info' : 'neutral'}>
            {source === 'db' ? 'stored' : 'default'}
          </Badge>
          <span>
            {/* A contract's default is a page of prose, so it is described rather than
                printed -- Reset is how you get it back, and that is what this is telling you. */}
            default:{' '}
            {field.multiline ? (
              <span>the built-in contract, {size(field.default)} characters</span>
            ) : (
              <code className="font-mono">{format(field.default)}</code>
            )}
          </span>
          {changed ? <Badge tone="warn">unsaved</Badge> : null}
        </div>
      </div>

      {/* `order-last` puts a textarea on its own line below the label and the Reset link,
          where the one-line controls sit beside them. */}
      <div className={field.multiline ? 'order-last w-full' : 'w-full sm:w-64'}>
        <Input id={name} field={field} value={value} onChange={onChange} />
      </div>

      <button
        type="button"
        className="btn-link"
        onClick={onReset}
        disabled={source !== 'db' || resetting}
        title={
          source === 'db'
            ? 'Drop the stored value, restoring the default'
            : 'Already the default'
        }
      >
        Reset
      </button>
    </div>
  )
}

function Input({
  id,
  field,
  value,
  onChange,
}: {
  id: string
  field: FieldDescriptor
  value: unknown
  onChange: (value: unknown) => void
}) {
  if (field.enum) {
    return (
      <select
        id={id}
        className="input"
        value={String(value ?? '')}
        onChange={(event) => onChange(event.target.value)}
      >
        {field.enum.map((option) => (
          <option key={option} value={option}>
            {option}
          </option>
        ))}
      </select>
    )
  }

  if (field.type === 'boolean') {
    return (
      <label className="flex items-center gap-2 text-sm text-zinc-300">
        <input
          id={id}
          type="checkbox"
          className="h-4 w-4 rounded border-zinc-600 bg-zinc-950"
          checked={Boolean(value)}
          onChange={(event) => onChange(event.target.checked)}
        />
        {String(Boolean(value))}
      </label>
    )
  }

  if (field.type === 'integer' || field.type === 'number') {
    return (
      <input
        id={id}
        className="input"
        type="number"
        step={field.type === 'integer' ? 1 : 'any'}
        // Blank is not empty: for the two token caps it is the server's own spelling of "no
        // cap", which is a real value and not an absence. Hence null rather than "".
        placeholder={field.nullable ? 'no cap' : undefined}
        value={value === null || value === undefined ? '' : String(value)}
        onChange={(event) => {
          const raw = event.target.value
          // Blank: for a nullable cap that *is* the value ("no cap"); for everything else it
          // is a field mid-retype, kept so typing works and dropped by `payload` on submit.
          if (raw === '') return onChange(field.nullable ? null : '')
          onChange(field.type === 'integer' ? Number.parseInt(raw, 10) : Number(raw))
        }}
      />
    )
  }

  // Prose, not a value: the two output contracts are a couple of thousand characters of
  // instructions to the model, so they get a box you can actually read a paragraph in. Blank
  // is a real value here too -- the server appends nothing -- so there is no placeholder
  // pretending otherwise, and Reset is what restores the built-in text.
  if (field.multiline) {
    return (
      <textarea
        id={id}
        className="input h-96 resize-y font-mono text-xs leading-relaxed"
        spellCheck={false}
        value={String(value ?? '')}
        onChange={(event) => onChange(event.target.value)}
      />
    )
  }

  return (
    <input
      id={id}
      className="input font-mono text-xs"
      value={String(value ?? '')}
      onChange={(event) => onChange(event.target.value)}
    />
  )
}

// ------------------------------------------------------------------ keys

const KEY_TONES: Record<string, Tone> = {
  ok: 'good',
  live: 'good',
  rate_limited: 'warn',
  cooling: 'warn',
  rejected: 'bad',
  out_of_quota: 'bad',
}

function Keys({ snapshot }: { snapshot: ConfigSnapshot }) {
  const [adding, setAdding] = useState<string | null>(null)
  const [deleting, setDeleting] = useState<{ provider: string; key: KeyHealth } | null>(null)
  const cooldown = useClearCooldown()

  return (
    <section className="space-y-3">
      <div>
        <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-400">
          Provider keys
        </h2>
        <p className="mt-1 max-w-3xl text-sm text-zinc-400">
          Several keys per provider are rotated over, one per ask. A key that comes back rate
          limited or rejected sits out a cooldown and the ask is retried on the next one. Keys
          are shown by their last five characters — the server never returns a whole key.
        </p>
      </div>

      <ErrorNote error={cooldown.error} />

      <div className="grid gap-4 lg:grid-cols-2">
        {Object.entries(snapshot.keys).map(([provider, keys]) => (
          <div key={provider} className="panel space-y-3 p-4">
            <div className="flex items-center justify-between">
              <h3 className="font-mono text-sm text-zinc-200">{provider}</h3>
              <button type="button" className="btn-ghost" onClick={() => setAdding(provider)}>
                Add key
              </button>
            </div>

            {keys.length === 0 ? (
              <p className="text-sm text-zinc-500">No keys. Any stage pointed here is off.</p>
            ) : (
              <ul className="space-y-2">
                {keys.map((key) => (
                  <li
                    key={key.fingerprint}
                    className="flex flex-wrap items-center gap-2 rounded-md border border-zinc-800 bg-zinc-950/60 px-3 py-2"
                  >
                    <span
                      className="font-mono text-xs text-zinc-300"
                      title={`fingerprint ${key.fingerprint}`}
                    >
                      {keyLabel(key)}
                    </span>
                    <Badge tone={KEY_TONES[key.state] ?? 'neutral'} title={key.last_error ?? undefined}>
                      {key.state}
                    </Badge>
                    {key.failures > 0 ? (
                      <span className="text-xs text-zinc-500">{key.failures} failure(s)</span>
                    ) : null}
                    {key.cooling_for_s ? (
                      <button
                        type="button"
                        className="btn-link"
                        onClick={() =>
                          cooldown.mutate({ provider, fingerprint: key.fingerprint })
                        }
                        title="Put it back in rotation now — for when the billing is fixed and you would rather not wait out the cooldown"
                      >
                        cooling {Math.ceil(key.cooling_for_s)}s · use now
                      </button>
                    ) : null}
                    <button
                      type="button"
                      className="btn-link ml-auto text-red-300 hover:text-red-200"
                      onClick={() => setDeleting({ provider, key })}
                    >
                      Remove
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        ))}
      </div>

      {adding ? <AddKeyDialog provider={adding} onClose={() => setAdding(null)} /> : null}
      {deleting ? (
        <DeleteKeyDialog
          provider={deleting.provider}
          fingerprint={deleting.key.fingerprint}
          label={keyLabel(deleting.key)}
          onClose={() => setDeleting(null)}
        />
      ) : null}
    </section>
  )
}

function AddKeyDialog({ provider, onClose }: { provider: string; onClose: () => void }) {
  const add = useAddKey()
  const [key, setKey] = useState('')
  return (
    <Modal title={`Add a ${provider} key`} onClose={onClose}>
      <form
        className="space-y-4"
        onSubmit={(event) => {
          event.preventDefault()
          add.mutate({ provider, key }, { onSuccess: onClose })
        }}
      >
        <Field
          label="API key"
          hint="Added to the rotation already in force, so an existing key is never dropped by this. Stored in the database in plaintext — see the server README."
        >
          <input
            className="input font-mono text-xs"
            type="password"
            autoFocus
            minLength={8}
            required
            value={key}
            onChange={(event) => setKey(event.target.value)}
          />
        </Field>
        <ErrorNote error={add.error} />
        <div className="flex justify-end gap-2">
          <button type="button" className="btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button type="submit" className="btn-primary" disabled={add.isPending}>
            {add.isPending ? 'Storing…' : 'Add key'}
          </button>
        </div>
      </form>
    </Modal>
  )
}

/** How a key is shown: its last five characters when the server sent them, else its fingerprint. */
function keyLabel(key: KeyHealth): string {
  return key.ending ? `…${key.ending}` : key.fingerprint
}

function DeleteKeyDialog({
  provider,
  fingerprint,
  label,
  onClose,
}: {
  provider: string
  fingerprint: string
  label: string
  onClose: () => void
}) {
  const remove = useDeleteKey()
  return (
    <Confirm
      title="Remove key"
      confirmLabel="Remove key"
      pending={remove.isPending}
      error={remove.error}
      onConfirm={() => remove.mutate({ provider, fingerprint }, { onSuccess: onClose })}
      onClose={onClose}
    >
      <p>
        <span className="font-mono">{label}</span> will be removed from {provider}&apos;s
        rotation on the next ask.
      </p>
      <p className="text-zinc-400">
        If it is the last key for a provider a stage is pointed at, that stage turns off — the
        response will say so.
      </p>
    </Confirm>
  )
}

// ------------------------------------------------------------------ helpers

/** The edits as the PATCH body: everything typed, minus the numeric fields left blank. */
function payload(
  edits: Record<string, unknown>,
  fields: Record<string, FieldDescriptor>,
): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const [name, value] of Object.entries(edits)) {
    const numeric = fields[name]?.type === 'integer' || fields[name]?.type === 'number'
    // An empty *string* field is a real value -- `answer_model: ""` means "the provider's
    // default" -- so only the numbers are dropped.
    if (numeric && (value === '' || value === undefined || Number.isNaN(value))) continue
    out[name] = value
  }
  return out
}

/** A long string's length, for a row that describes its default instead of printing it. */
function size(value: unknown): string {
  return (typeof value === 'string' ? value.length : 0).toLocaleString()
}

function format(value: unknown): string {
  if (value === null || value === undefined) return 'none'
  if (Array.isArray(value)) return value.length ? value.join(', ') : 'none'
  return String(value)
}

function sameValue(a: unknown, b: unknown): boolean {
  if (a === b) return true
  // `3` typed into a number input against a stored `3.0`, and null against undefined.
  if (a === null || a === undefined) return b === null || b === undefined
  if (typeof a === 'number' && typeof b === 'number') return a === b
  return String(a) === String(b)
}

function withoutKey(values: Record<string, unknown>, name: string): Record<string, unknown> {
  const { [name]: _dropped, ...rest } = values
  return rest
}
