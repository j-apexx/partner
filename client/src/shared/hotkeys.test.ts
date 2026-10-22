import { describe, expect, it } from 'vitest'

import {
  DEFAULT_HOTKEYS,
  HOTKEY_ACTIONS,
  acceleratorFromKey,
  acceleratorKeys,
  clashWith,
  withDefaults,
} from './hotkeys'

const press = (code: string, mods: Partial<{ ctrl: boolean; alt: boolean; shift: boolean; meta: boolean }> = {}) => ({
  code,
  ctrlKey: Boolean(mods.ctrl),
  altKey: Boolean(mods.alt),
  shiftKey: Boolean(mods.shift),
  metaKey: Boolean(mods.meta),
})

describe('recording a hotkey', () => {
  it('reads the physical key with its modifiers, in Electron order', () => {
    expect(acceleratorFromKey(press('KeyQ', { ctrl: true, alt: true }))).toEqual({
      kind: 'done',
      accelerator: 'Control+Alt+Q',
    })
    expect(acceleratorFromKey(press('Space', { ctrl: true, shift: true }))).toEqual({
      kind: 'done',
      accelerator: 'Control+Shift+Space',
    })
    expect(acceleratorFromKey(press('Equal', { ctrl: true, alt: true }))).toEqual({
      kind: 'done',
      accelerator: 'Control+Alt+=',
    })
    expect(acceleratorFromKey(press('Digit3', { alt: true }))).toEqual({ kind: 'done', accelerator: 'Alt+3' })
    expect(acceleratorFromKey(press('KeyK', { meta: true }), 'darwin')).toEqual({
      kind: 'done',
      accelerator: 'Command+K',
    })
  })

  it('waits while only modifiers are down', () => {
    expect(acceleratorFromKey(press('ControlLeft', { ctrl: true }))).toEqual({ kind: 'pending' })
    expect(acceleratorFromKey(press('ShiftRight', { ctrl: true, shift: true }))).toEqual({ kind: 'pending' })
  })

  it('refuses a key that would stop typing in every app, but takes a bare function key', () => {
    expect(acceleratorFromKey(press('KeyA')).kind).toBe('invalid')
    expect(acceleratorFromKey(press('KeyA', { shift: true })).kind).toBe('invalid')
    expect(acceleratorFromKey(press('F9'))).toEqual({ kind: 'done', accelerator: 'F9' })
    expect(acceleratorFromKey(press('IntlRo', { ctrl: true })).kind).toBe('invalid')
  })
})

describe('the hotkey table', () => {
  it('has a distinct default for every action', () => {
    const values = HOTKEY_ACTIONS.map(({ action }) => DEFAULT_HOTKEYS[action])
    expect(values.every(Boolean)).toBe(true)
    expect(new Set(values).size).toBe(values.length)
  })

  it('fills in what a stored table is missing, and keeps a cleared one cleared', () => {
    const hotkeys = withDefaults({ ask: 'F8', captions: '' })
    expect(hotkeys.ask).toBe('F8')
    expect(hotkeys.captions).toBe('')
    expect(hotkeys.capture).toBe(DEFAULT_HOTKEYS.capture)
  })

  it('finds another action holding the same keys', () => {
    expect(clashWith(DEFAULT_HOTKEYS, 'captions', 'control+space')).toBe('ask')
    expect(clashWith(DEFAULT_HOTKEYS, 'ask', 'Control+Space')).toBeNull()
    expect(clashWith(DEFAULT_HOTKEYS, 'ask', '')).toBeNull()
  })

  it('shows an accelerator as keys', () => {
    expect(acceleratorKeys('Control+Alt+=')).toEqual(['Ctrl', 'Alt', '='])
    expect(acceleratorKeys('Super+Up')).toEqual(['Win', '↑'])
    expect(acceleratorKeys('Command+Alt+K', 'darwin')).toEqual(['⌘', '⌥', 'K'])
    expect(acceleratorKeys('')).toEqual([])
  })
})
