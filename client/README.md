# client

The desktop client: Electron + React + TypeScript + Tailwind. Three screens.

```
sign in / sign up  ->  dashboard  ->  session overlay
                       your sessions (open one: its profile and transcript, as tabs)
                       your profiles
                       [Start session]
```

Starting a session **closes the other windows** and leaves one small frameless panel on top of
your meeting. That panel shows the streaming answers and nothing else -- no transcript. The
transcript is for the model: reading it costs exactly the attention that is supposed to be on
the other person, and it pushes the answer you are trying to read aloud off the screen.

`client_cli/` is unchanged and still the right tool for development and for a headless box. The
differences that matter:

| | `client_cli` | this |
| - | - | - |
| needs | Python, a terminal, 66 MB of site-packages | an installed app |
| accounts | none | sign in / sign up; sessions are **yours** |
| system prompt | a constant you edit in `config.py` | profiles: saved on the server, pick one per session |
| on screen | transcript, captions, answers | answers |
| asking | `?` in the focused terminal | a global shortcut, from inside your meeting app |

## Running it

Needs **Node >= 20.19** (electron-vite's floor; the dashboard is happy on 18).

```bash
npm install          # ~100 MB: Electron's own binary
npm run dev          # the app, with hot reload
npm run typecheck
npm run test         # vitest, over src/shared
npm run build        # out/{main,preload,renderer}
npm run package:portable   # one portable .exe for Windows -- see below
npm run package      # electron-builder's default target for the host platform
```

Or `make run-client` from the repository root, which is the same thing with the dependencies
checked first. The server is fixed at `http://209.209.8.121:8000`; to point the client somewhere
else, change `SERVER_URL` in `src/shared/server.ts` and rebuild.

## Shipping it: one portable .exe

```bash
npm run package:portable       # -> dist/meeting-support-<version>-portable.exe, ~95 MB
```

`scripts/build-portable.mjs`: typecheck, bundle, then electron-builder's `portable` target —
**a single self-extracting exe**, no installer, no UAC prompt, no uninstall entry. Copy it to a
USB stick and run it. That shape is chosen for the person who needs it: somebody about to sit an
interview on a laptop they may not administer, under time pressure.

What it still writes, because it has to, is `%APPDATA%\meeting-support\client.json` — the server
URL, the last profile you used and the bearer token, the last of which goes through DPAPI (see
`src/main/store.ts`). *Portable* here means no install, not no trace: sign out before handing
the machine back, which revokes the token server-side rather than merely forgetting it.

Two things to know before giving the file to somebody else:

* **It cross-builds, but it cannot be signed off Windows.** electron-builder ships a native
  `makensis`, so the exe above was in fact built on headless Linux. Authenticode signing is the
  part that needs Windows (or `osslsigncode` and a certificate), and an unsigned exe gets a
  "Windows protected your PC — unknown publisher" dialog from SmartScreen. The script says so
  on every non-Windows build rather than letting it be discovered by whoever double-clicks it.
* **There is no icon and no publisher yet.** electron-builder logs `default Electron icon is
  used` and `author is missed in package.json`; drop a 256×256 `build/icon.ico` in and set
  `author` when this is something you hand out rather than something you run.

The packaged app is six files — `out/{main,preload,renderer}` and a `package.json` — because
React is a devDependency (the renderer bundle already contains it) and `!out/**/*.map` keeps the
1.1 MB renderer sourcemap out of the exe while leaving it in `out/` for local debugging.
`--skip-build` repackages what is already there; `--max-compression` is measured at 0.4% off 95
MB, since almost all of that is Electron's own binaries.

## How it is put together

```
src/
├── shared/     no Electron, no DOM. Imported by all three sides, and unit-tested.
│   ├── protocol.ts    the 8-byte frame header, and the JSON message types
│   ├── transcript.ts  a port of client_cli/src/transcript.py
│   ├── answers.ts     the two-stage answer state machine and its labels
│   └── prompt.ts      the prompt a first profile starts with
├── main/       the Node side: windows, IPC, HTTP, the store, the global hotkeys
├── preload/    one `contextBridge` surface, five groups of functions
└── renderer/   React: three pages, the audio pipeline, the WebSocket
```

At launch a small splash window (`main/splash.ts`, a static page with no bundle) opens at once,
while the main window loads hidden behind it. The main window replaces it once sign-in or the
dashboard has rendered, or after twelve seconds whatever it shows.

Three decisions are worth knowing before reading it.

**HTTP goes through the main process; the WebSocket does not.** A `fetch` from the renderer
would be cross-origin -- this app is loaded from a dev server or `file://`, not served by the API
-- so it would need CORS middleware on a server that deliberately has none (see
`dashboard/src/api/client.ts` for why that server is same-origin only). Node's `fetch` in the
main process has no such check, and the bearer token then never enters the web context. A
WebSocket is exempt from CORS, so the audio path needs nothing and stays where the audio is.

**The protocol exists twice in this repository, and that is the cost of a third language.**
`protocol/` is an installed Python package precisely so the two Python sides cannot drift; a
TypeScript renderer cannot import it. `src/shared/protocol.ts` is the copy, and
`protocol.test.ts` pins the same bytes `protocol/tests/test_frames.py` pins, so a change to the
header breaks two test suites rather than one client at runtime.

**The window layout is the feature.** The overlay is `frame: false`, always on top at the
`floating` level, parked top-right, dragged by its header. A normal window would sit behind
Teams the moment you clicked back into it, which is every moment that matters.

Its toolbar is icon buttons, with no hover tooltips (each is named for screen readers):
- **Ask**, the spark.
- **Answer from the screen**, the viewfinder. It sends the captured screenshots when there are
  any, and a fresh one when there are none.
- **Capture the screen**, the camera (`Ctrl+Alt+Space`). It adds a screenshot to a queue kept
  in this window, up to 8, counted on the camera's badge, for the next screen answer; the ×
  beside it clears the queue.
- **Captions**, the CC box.
- **Hide from screen sharing**, the monitor. It hides this window, the caption window and the chat window from
  screen shares and, on Windows, the taskbar. It never hides the main window. It is struck through while on, and remembered between sessions.
- **Collapse** to the header, and **End session**.
- **Copy the session ID**, the chain link, for someone to join with (signed in only). While
  anyone is joined, a **people icon** beside it counts them; clicking it names them.
- **Chat**, the speech bubble (`Ctrl+Alt+T`), on a shared session (the host's and every guest's). It opens a
  chat window with everyone in the session, beside the overlay, or closes it. The session window
  keeps the socket and relays for it (`main/chat.ts`). A message that arrives while the chat
  window is closed counts on the bubble's badge and shows as a notice for a few seconds. Enter
  sends; Shift+Enter starts a new line. Everyone is shown by their account name, never their
  email: an account with no name (made by `adduser` without `--name`) shows the part of its email
  before the @.

### Sharing a session

A signed-in host's session can be joined by another signed-in client: press **Join session**
under **Start session** on the dashboard and paste the copied ID. The guest's session window looks the same and
streams no audio. It shows the host's captions (in its own caption window) and every answer
as it is written, including the ones from before it joined. **Ask**, **Answer from the
screen**, **Capture**, its **×**, **larger/smaller text** and **Hide from screen sharing** are
handed to the host's window, which does them as if they were pressed there: the answer comes
from the host's transcript, profile and screen, the text size is the host's, the monitor button
hides or shows the *host's* windows and shows their state, and both windows show the result. An
answer a guest asked for says who asked. The caption window and **Collapse** stay the guest's
own, and the guest's **X** leaves without ending anything. **Chat** is the room's own rather
than the host's to do: the server keeps the session's last 200 messages, shows them to a guest
who joins late, sends the host what it missed while reconnecting, and forgets them when the
session ends. A guest can chat while the host is reconnecting. When the
host's connection drops, the guest waits for it to come back for up to two minutes; when the
host ends the session, the guest is told. The server side is `server/src/rooms.py`.

## Audio

```
getUserMedia({ audio })               -> source 0 (mic)      "You:"
getDisplayMedia({ audio: 'loopback' }) -> source 1 (speaker)  "They:"
        |
   AudioContext({ sampleRate: 16000 })   the browser's own resampler
        |
   AudioWorklet: downmix to mono, float32 -> int16, 20 ms frames
        |
   one WebSocket: 8-byte header + PCM, both sources, tagged
```

The context runs at 16 kHz, so the resampling is the browser's rather than the hand-written
polyphase filter in `client_cli/src/audio/resample.py`. That is the single biggest reason this
capture layer is a tenth of the size.

**Meeting audio is a Windows capability.** `audio: 'loopback'` is answered by the main process
(`serveLoopbackAudio`) and is the system output -- the same thing WASAPI loopback gives the CLI.
Elsewhere the request succeeds with no audio track, and the client degrades to mic-only and says
so in the status line, exactly as the server degrades when a caption model is missing. Echo
cancellation is left **on** for the microphone: on laptop speakers your mic also hears the other
participants, and removing that at the source beats suppressing it server-side afterwards.

### Replaying a WAV instead

The GUI equivalent of `--wav-mic/--wav-speaker`, and the only way to exercise this app on a
machine with no microphone and no loopback -- a CI box, or the headless host it was written on.
`npm run dev` shows a file picker for it under the profiles. It plays through an
`AudioBufferSourceNode`, so the frames arrive at the same cadence a device produces them and the
server's VAD sees silences of real length; the file must be 16-bit PCM (any rate, any channel
count).

### Or with no window at all

```bash
make run-backend                                   # the API
make test-wire WAV=/path/to/16k-mono-16bit.wav     # scripts/wire-test.mjs
```

That signs up, opens `/v1/stream` with the token in the hello, replays the WAV through this
app's own `encodeAudioFrame`, asks, and checks that the answer arrives, that the meeting is in
*that* account's session list, that another account can see neither it nor its transcript, and
that a stale token closes the socket. It is the check that no unit test can make, and it needs
no display.

## What the server needs to be

* **An account.** `POST /v1/auth/signup` creates one, which is on unless the operator sets
  `MS_SIGNUP_ENABLED=false`; the sign-up tab is hidden when `/healthz` says so. Otherwise an
  admin makes you one on the dashboard.
* **Postgres**, for the session list to exist at all. Without it the client still runs a session
  perfectly well -- it simply is not recorded, and the list says so.
* **A provider key**, for answers. Without one the status line reads `answers=off` and the
  overlay says so on connect, rather than at the moment you needed it.
