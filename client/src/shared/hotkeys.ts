/**
 * The session's hotkeys: what each one does, its default, and turning a key press into the
 * Electron accelerator it is stored as.
 *
 * All of them are registered **globally** while a session runs, because during the interview
 * the focused window is the meeting app, not this one. That is why every default holds Control
 * and another modifier: a global binding takes the key away from every other app, so it has to
 * be one nothing else wants. An empty accelerator means the action has no hotkey.
 */

export type HotkeyAction =
  | 'ask'
  | 'askScreen'
  | 'askQuestion'
  | 'capture'
  | 'fontLarger'
  | 'fontSmaller'
  | 'captions'
  | 'collapse'
  | 'hideFromSharing'

export type Hotkeys = Record<HotkeyAction, string>

export interface HotkeyInfo {
  action: HotkeyAction
  label: string
  description: string
}

/** In the order the settings page lists them. */
export const HOTKEY_ACTIONS: readonly HotkeyInfo[] = [
  { action: 'ask', label: 'Ask', description: 'Answer what the interviewer just asked, or what is typed in the question box.' },
  {
    action: 'askQuestion',
    label: 'Ask with a question',
    description: 'Bring the session window forward with the cursor in its question box, to type a question and press Enter.',
  },
  {
    action: 'askScreen',
    label: 'Answer from the screen',
    description: 'Ask with the captured screenshots, or with the screen as it is now when none are waiting.',
  },
  { action: 'capture', label: 'Capture the screen', description: 'Add the screen to the queue the next screen answer reads.' },
  { action: 'fontLarger', label: 'Larger text', description: "Make the answers' text one size bigger." },
  { action: 'fontSmaller', label: 'Smaller text', description: "Make the answers' text one size smaller." },
  { action: 'captions', label: 'Live captions', description: 'Open or close the live caption window.' },
  { action: 'collapse', label: 'Minimize the session window', description: 'Shrink the session window to its header, or open it back up.' },
  {
    action: 'hideFromSharing',
    label: 'Hide from screen sharing',
    description: 'Keep the session and caption windows out of screen shares and recordings, or show them again.',
  },
]

export const DEFAULT_HOTKEYS: Hotkeys = {
  ask: 'Control+Space',
  askScreen: 'Control+Shift+Space',
  capture: 'Control+Alt+Space',
  askQuestion: 'Control+Alt+Q',
  fontLarger: 'Control+Alt+=',
  fontSmaller: 'Control+Alt+-',
  captions: 'Control+Alt+C',
  collapse: 'Control+Alt+M',
  hideFromSharing: 'Control+Alt+H',
}

/** Every action, with any missing from `stored` filled in from the defaults. */
export function withDefaults(stored: Partial<Hotkeys> | undefined | null): Hotkeys {
  const hotkeys = { ...DEFAULT_HOTKEYS }
  for (const { action } of HOTKEY_ACTIONS) {
    const value = stored?.[action]
    if (typeof value === 'string') hotkeys[action] = value
  }
  return hotkeys
}

/** The other action already using `accelerator`, if any. Compared without regard to case. */
export function clashWith(hotkeys: Hotkeys, action: HotkeyAction, accelerator: string): HotkeyAction | null {
  if (!accelerator) return null
  const wanted = accelerator.toLowerCase()
  for (const { action: other } of HOTKEY_ACTIONS) {
    if (other !== action && hotkeys[other].toLowerCase() === wanted) return other
  }
  return null
}

/** `KeyboardEvent.code` -> the accelerator's key, for the keys that are not letters or digits. */
const NAMED_KEYS: Record<string, string> = {
  Space: 'Space',
  Enter: 'Enter',
  NumpadEnter: 'Enter',
  Tab: 'Tab',
  Backspace: 'Backspace',
  Delete: 'Delete',
  Insert: 'Insert',
  Home: 'Home',
  End: 'End',
  PageUp: 'PageUp',
  PageDown: 'PageDown',
  ArrowUp: 'Up',
  ArrowDown: 'Down',
  ArrowLeft: 'Left',
  ArrowRight: 'Right',
  Minus: '-',
  Equal: '=',
  BracketLeft: '[',
  BracketRight: ']',
  Backslash: '\\',
  Semicolon: ';',
  Quote: "'",
  Comma: ',',
  Period: '.',
  Slash: '/',
  Backquote: '`',
  NumpadAdd: 'numadd',
  NumpadSubtract: 'numsub',
  NumpadMultiply: 'nummult',
  NumpadDivide: 'numdiv',
  NumpadDecimal: 'numdec',
}

const MODIFIER_CODES = new Set([
  'ControlLeft',
  'ControlRight',
  'ShiftLeft',
  'ShiftRight',
  'AltLeft',
  'AltRight',
  'MetaLeft',
  'MetaRight',
  'OSLeft',
  'OSRight',
])

export interface KeyPress {
  code: string
  ctrlKey: boolean
  altKey: boolean
  shiftKey: boolean
  metaKey: boolean
}

export type RecordResult =
  | { kind: 'pending' }
  | { kind: 'done'; accelerator: string }
  | { kind: 'invalid'; reason: string }

/**
 * A key press as an accelerator. Read from `code`, the physical key, so a hotkey means the same
 * key whatever the keyboard layout and whichever modifiers are held. `pending` while only
 * modifiers are down. Without Control, Alt or the Windows/Command key it is refused, since a
 * global hotkey on a bare key or Shift+key would stop that key typing anywhere -- except the
 * function keys, which nothing types with.
 */
export function acceleratorFromKey(press: KeyPress, platform: string = 'win32'): RecordResult {
  if (MODIFIER_CODES.has(press.code)) return { kind: 'pending' }
  const key = keyName(press.code)
  if (!key) return { kind: 'invalid', reason: 'That key cannot be used for a hotkey.' }
  const modifiers: string[] = []
  if (press.ctrlKey) modifiers.push('Control')
  if (press.metaKey) modifiers.push(platform === 'darwin' ? 'Command' : 'Super')
  if (press.altKey) modifiers.push('Alt')
  if (press.shiftKey) modifiers.push('Shift')
  const functionKey = /^F\d+$/.test(key)
  if (!functionKey && !press.ctrlKey && !press.altKey && !press.metaKey) {
    return { kind: 'invalid', reason: 'Hold Ctrl or Alt with the key: a hotkey works in every app.' }
  }
  return { kind: 'done', accelerator: [...modifiers, key].join('+') }
}

function keyName(code: string): string | null {
  if (/^Key[A-Z]$/.test(code)) return code.slice(3)
  if (/^Digit\d$/.test(code)) return code.slice(5)
  if (/^Numpad\d$/.test(code)) return `num${code.slice(6)}`
  if (/^F([1-9]|1\d|2[0-4])$/.test(code)) return code
  return NAMED_KEYS[code] ?? null
}

/** An accelerator as the keys to show, one per chip: `Control+Alt+=` -> `Ctrl`, `Alt`, `=`. */
export function acceleratorKeys(accelerator: string, platform: string = 'win32'): string[] {
  if (!accelerator) return []
  // The key is never "+" itself: Electron spells that one `Plus`.
  return accelerator.split('+').map((part) => {
    switch (part) {
      case 'Control':
      case 'Ctrl':
      case 'CommandOrControl':
      case 'CmdOrCtrl':
        return platform === 'darwin' && part.startsWith('Command') ? '⌘' : 'Ctrl'
      case 'Command':
      case 'Cmd':
        return '⌘'
      case 'Super':
      case 'Meta':
        return platform === 'darwin' ? '⌘' : platform === 'win32' ? 'Win' : 'Super'
      case 'Alt':
      case 'Option':
        return platform === 'darwin' ? '⌥' : 'Alt'
      case 'Up':
        return '↑'
      case 'Down':
        return '↓'
      case 'Left':
        return '←'
      case 'Right':
        return '→'
      default:
        return part.startsWith('num') && part.length > 3 ? `Num ${part.slice(3)}` : part
    }
  })
}

/** An accelerator for a tooltip: `Ctrl+Alt+=`. */
export function formatAccelerator(accelerator: string, platform: string = 'win32'): string {
  return acceleratorKeys(accelerator, platform).join('+')
}
