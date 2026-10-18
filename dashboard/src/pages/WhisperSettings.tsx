import { useState } from 'react'

import { usePatchWhisper, useResetWhisper, useWhisperConfig } from '../api/hooks'
import type { WhisperSnapshot, WhisperValues } from '../api/types'
import { Badge, ErrorNote, Spinner, Time } from '../components/ui'

/**
 * The Whisper settings -- the `MS_WHISPER_*` variables -- edited from the dashboard.
 *
 * The environment gives the starting values; a value saved here overrides it and survives a
 * restart. A change loads the new model in the background while the current one keeps
 * transcribing, then swaps it in, so a running meeting moves to it at its next utterance.
 */

type Name = keyof WhisperValues

const DEVICES = ['cpu', 'cuda', 'auto']
const COMPUTE_TYPES = [
  'int8',
  'int8_float32',
  'int8_float16',
  'int8_bfloat16',
  'float16',
  'bfloat16',
  'float32',
  'default',
]

const ROWS: { name: Name; label: string; hint: string }[] = [
  {
    name: 'whisper_model',
    label: 'Model',
    hint: 'Bigger is more accurate and slower. base or small for a CPU; the .en models are English-only.',
  },
  { name: 'whisper_device', label: 'Device', hint: 'cuda needs an NVIDIA GPU and its libraries.' },
  {
    name: 'whisper_compute_type',
    label: 'Compute type',
    hint: 'int8 for a CPU; float16 for a GPU.',
  },
  { name: 'whisper_cpu_threads', label: 'CPU threads', hint: '0 lets the runtime pick.' },
  {
    name: 'whisper_num_workers',
    label: 'Workers',
    hint: 'Utterances transcribed at once. One meeting needs 2 (you and them).',
  },
]

export function WhisperSettings() {
  const config = useWhisperConfig()

  return (
    <section className="space-y-3">
      <div>
        <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-400">
          Transcription
        </h2>
        <p className="mt-1 max-w-3xl text-sm text-zinc-400">
          The Whisper model that writes the transcript. A change loads the new model in the
          background; the current one keeps working until it is ready, so meetings already
          running switch over without reconnecting.
        </p>
      </div>
      {config.isLoading ? <Spinner label="Loading Whisper settings" /> : null}
      <ErrorNote error={config.error} />
      {config.data ? <WhisperForm snapshot={config.data} /> : null}
    </section>
  )
}

function WhisperForm({ snapshot }: { snapshot: WhisperSnapshot }) {
  const patch = usePatchWhisper()
  const reset = useResetWhisper()
  const [edits, setEdits] = useState<Partial<Record<Name, string | number>>>({})

  // Blank numbers are a field being retyped, not a value, so they are not sent.
  const body = Object.fromEntries(
    Object.entries(edits).filter(([, value]) => value !== '' && !Number.isNaN(value)),
  )
  const dirty = Object.keys(body)

  return (
    <form
      className="panel overflow-hidden"
      onSubmit={(event) => {
        event.preventDefault()
        patch.mutate(body, { onSuccess: () => setEdits({}) })
      }}
    >
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2 border-b border-zinc-800 bg-zinc-900 px-5 py-3 text-sm">
        <span>
          <span className="label mr-2">Running</span>
          <span className="font-mono text-xs text-zinc-200">{snapshot.active}</span>
        </span>
        {snapshot.loading ? (
          <span className="flex items-center gap-2 text-amber-300">
            <span className="h-2 w-2 animate-pulse rounded-full bg-amber-400" />
            <span className="text-xs">
              loading <span className="font-mono">{snapshot.loading}</span>…
            </span>
          </span>
        ) : null}
        <span className="ml-auto text-xs text-zinc-500">
          Last changed <Time at={snapshot.updated_at} relative />
          {snapshot.updated_by ? ` by ${snapshot.updated_by}` : ''}
        </span>
      </div>

      {snapshot.error ? (
        <div className="border-b border-zinc-800 bg-red-500/5 px-5 py-2.5 text-xs text-red-300">
          The last change did not load, so the previous model is still running: {snapshot.error}
        </div>
      ) : null}

      <div className="divide-y divide-zinc-800/60">
        {ROWS.map(({ name, label, hint }) => {
          const value = name in edits ? edits[name] : snapshot.effective[name]
          const stored = snapshot.sources[name] === 'db'
          return (
            <div key={name} className="flex flex-wrap items-center gap-3 px-5 py-3">
              <div className="min-w-0 flex-1">
                <label htmlFor={name} className="text-[13px] font-medium text-zinc-200">
                  {label}
                  <span className="ml-2 font-mono text-[11px] font-normal text-zinc-500">
                    MS_{name.toUpperCase()}
                  </span>
                </label>
                <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-zinc-500">
                  <Badge tone={stored ? 'info' : 'neutral'}>{stored ? 'stored' : 'environment'}</Badge>
                  <span>{hint}</span>
                  {name in edits ? <Badge tone="warn">unsaved</Badge> : null}
                </div>
              </div>
              <div className="w-full sm:w-64">
                <Control
                  name={name}
                  value={value}
                  models={snapshot.models}
                  onChange={(next) =>
                    setEdits((current) => {
                      const { [name]: _dropped, ...rest } = current
                      return String(next) === String(snapshot.effective[name])
                        ? rest
                        : { ...rest, [name]: next }
                    })
                  }
                />
              </div>
              <button
                type="button"
                className="btn-link"
                disabled={!stored || reset.isPending}
                title={
                  stored
                    ? `Go back to the environment's value: ${snapshot.defaults[name]}`
                    : 'Already the environment value'
                }
                onClick={() => {
                  setEdits(({ [name]: _dropped, ...rest }) => rest)
                  reset.mutate(name)
                }}
              >
                Reset
              </button>
            </div>
          )
        })}
      </div>

      <div className="flex items-center gap-3 border-t border-zinc-800 px-5 py-3">
        <button type="submit" className="btn-primary" disabled={patch.isPending || !dirty.length}>
          {patch.isPending ? 'Applying…' : 'Apply'}
        </button>
        {dirty.length ? (
          <button type="button" className="btn-ghost" onClick={() => setEdits({})}>
            Discard
          </button>
        ) : null}
        <ErrorNote error={patch.error ?? reset.error} />
      </div>
    </form>
  )
}

function Control({
  name,
  value,
  models,
  onChange,
}: {
  name: Name
  value: string | number | undefined
  models: string[]
  onChange: (value: string | number) => void
}) {
  if (name === 'whisper_device' || name === 'whisper_compute_type') {
    const options = name === 'whisper_device' ? DEVICES : COMPUTE_TYPES
    const current = String(value ?? '')
    return (
      <select
        id={name}
        className="input"
        value={current}
        onChange={(event) => onChange(event.target.value)}
      >
        {/* An environment value outside the list is still shown as what it is. */}
        {options.includes(current) ? null : <option value={current}>{current}</option>}
        {options.map((option) => (
          <option key={option} value={option}>
            {option}
          </option>
        ))}
      </select>
    )
  }
  if (name === 'whisper_cpu_threads' || name === 'whisper_num_workers') {
    return (
      <input
        id={name}
        className="input"
        type="number"
        step={1}
        min={name === 'whisper_num_workers' ? 1 : 0}
        max={name === 'whisper_num_workers' ? 16 : 128}
        value={value === '' || value === undefined ? '' : String(value)}
        onChange={(event) =>
          onChange(event.target.value === '' ? '' : Number.parseInt(event.target.value, 10))
        }
      />
    )
  }
  // Free text with suggestions: a path or a Hugging Face repo id is a valid model too.
  return (
    <>
      <input
        id={name}
        className="input font-mono text-xs"
        list="whisper-models"
        value={String(value ?? '')}
        onChange={(event) => onChange(event.target.value)}
      />
      <datalist id="whisper-models">
        {models.map((model) => (
          <option key={model} value={model} />
        ))}
      </datalist>
    </>
  )
}
