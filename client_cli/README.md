# client_cli

Captures your microphone and your system output, streams both to the server, and prints the
transcript as it arrives.

```bash
uv run python client_cli/src/main.py                      # both sources, live provisional text
uv run python client_cli/src/main.py --list-devices       # what can be captured
uv run python client_cli/src/main.py --no-mic             # only the other participants
uv run python client_cli/src/main.py --plain > out.txt    # one line per final, pipe-friendly
```

`You:` is your microphone. `They:` is everything coming out of your speakers.

Live captions appear in a region at the bottom of the terminal within about a quarter of a
second, word by word as someone speaks, and scroll up as settled lines once the accurate
transcription lands.
Within a caption, text the server has committed is shown normally and the provisional tail
dimmer — only the dim part can still be rewritten.

`--plain` prints finals only, one per line, so it stays useful for piping to a file.

## Capture backends

| backend       | `--backend` | when                                                       |
| ------------- | ----------- | ---------------------------------------------------------- |
| soundcard     | `soundcard` | first choice on Windows                                    |
| pyaudiowpatch | `portaudio` | tried automatically when soundcard cannot open the device  |
| WAV replay    | `wav`       | testing, any platform; selected automatically by `--wav-*` |

`--backend auto` (the default) tries soundcard and falls back to PortAudio **per source**, so a
machine where only one of them can open a given device still works without you diagnosing it.
Both ship on Windows; pass `--backend` explicitly to pin one.

soundcard is tried first because it opens the WASAPI stream with `AUTOCONVERTPCM` and
`RATEADJUST`, so the driver does the 48 kHz → 16 kHz resample and the channel downmix for us.
It also synthesises silence when the render endpoint is idle, which matters more than it
sounds: without silence reaching the server's VAD, the last utterance before a pause never gets
closed. PortAudio does neither, so that backend resamples in-process and manufactures the
silence itself.

Its limitation is that it asserts the device's mix format is extensible float32, which a
fair number of USB headsets are not — that is the main reason the fallback exists.

`sounddevice` is not an option — its bundled PortAudio has no loopback support at all.

Both hardware backends poll every 2 seconds for a default-device change (unplugging headphones,
switching output), since neither library offers notifications. On a change the source is
reopened and the server is told to restart that stream.

soundcard initialises COM once, at module import, so it only covers the thread that
imported it. Each source runs on its own thread, so the backend initialises COM per thread
itself; without that the second source fails with `CO_E_NOTINITIALIZED` (`0x800401F0`).

soundcard initialises COM once, at module import, so it only covers the thread that imported
it. Each source runs on its own thread, so the backend initialises COM per thread itself;
without that the second source fails with `CO_E_NOTINITIALIZED` (`0x800401F0`).

## Options worth knowing

| flag                        | effect                                                       |
| --------------------------- | ------------------------------------------------------------ |
| `--server URL`              | default `ws://127.0.0.1:8000/v1/stream` (or `$MS_SERVER`)     |
| `--language en` / `auto`    | pinning a language is faster and more stable (or `$MS_LANGUAGE`) |
| `--mic-device`, `--speaker-device` | device name, substring match                          |
| `--wav-mic`, `--wav-speaker` | replay files in real time instead of capturing               |
| `--mic-delay`, `--mic-gain` | offset / attenuate the replayed mic (simulates echo)          |
| `--record-raw DIR`          | also write the captured 16 kHz mono audio, for replay later   |
| `--plain`                   | finals only; also chosen automatically when stdout is a pipe  |
| `--ask-key KEY` / `none`    | key that asks what to say, default `?`                        |
| `--ask-after SECONDS`       | fire one ask on a timer, for runs with no terminal            |
| `-v`                        | debug logging, plus finals/captions/asks/drops and the network round-trip |

Two of them can be made sticky for a shell session instead of retyped: `MS_SERVER` and
`MS_LANGUAGE`. A flag always beats the environment.

```powershell
# PowerShell — the usual shell for this client
$env:MS_SERVER = "ws://192.168.1.10:8000/v1/stream"
$env:MS_LANGUAGE = "en"
uv run python client_cli/src/main.py
```

```bat
:: cmd.exe
set MS_SERVER=ws://192.168.1.10:8000/v1/stream
uv run python client_cli\src\main.py
```

```bash
# bash / zsh
export MS_SERVER=ws://192.168.1.10:8000/v1/stream
uv run python client_cli/src/main.py
```

To keep `MS_SERVER` across PowerShell sessions rather than just the current one:

```powershell
[Environment]::SetEnvironmentVariable("MS_SERVER", "ws://192.168.1.10:8000/v1/stream", "User")
```

`.env.example` lists both variables with their rationale, but **the client does not read a
`.env` file itself** — it has no pydantic-settings and no dotenv dependency, by choice, to
keep the laptop install small. On bash or zsh you can source it with
`set -a; . ./client_cli/.env; set +a`. **That does not work on Windows:** `set -a` is a POSIX
shell builtin, and in PowerShell `set` is an alias for `Set-Variable` (which rejects `-a`)
while in cmd.exe `set` is unrelated. With only two variables, setting them directly as above
is less trouble than parsing a file, which is why no loader ships here.

The server has its own, separate `.env`, and that one *is* read automatically — the API key
for answers lives there, not here.

## Asking what to say

Press `?` and the server answers the question you were just asked, streaming the text back.
`SYSTEM_PROMPT` in `src/config.py` says who you are and what shape of answer you want — edit it
for the role you are interviewing for. It is a plain constant, not a setting: a prompt is a
paragraph of prose that wants editing and re-reading, and a typo in it fails silently, as a
worse answer, rather than as an error.

The transcript lives here, in `transcript.py`, not on the server: the server builds a fresh
session per socket, so a reconnect would wipe the interview context. It holds the finals plus
the caption that is still being spoken, which is the part that matters — an accurate final
lands ~4 s after someone stops talking, so at the moment you press the key the question usually
exists only as a live caption.

The hotkey needs a terminal on `stdin`. Under piped input or a WAV replay run it is reported as
off, and `--ask-after SECONDS` is how the feature gets exercised there.

While streaming, finished lines of the answer are printed above the live region so they land in
real scrollback; only the unfinished last line stays in the live region, which is clipped to the
terminal height. The key is read in cbreak mode rather than raw, so Ctrl-C still raises `SIGINT`
and the terminal is restored on every exit path, including an unhandled exception.

## Behaviour under failure

- **No loopback device** (no output device, or Windows reports no counterpart): the client says
  so and carries on with the microphone alone.
- **Device held in exclusive mode**: loopback cannot see it; the error names that cause.
- **Server restart**: reconnect with exponential backoff and jitter, capped at 30 s. Devices
  stay open across the outage.
- **Disconnected**: audio is kept in a 2-second ring and then dropped oldest-first, and the
  count is reported at exit. Buffering a whole outage would both grow without bound and
  deliver minutes of worthless stale audio on reconnect.
- **Ctrl-C**: stops capturing, then waits for the transcripts already in the model.
- **Ask with nothing transcribed yet**: refused here, before any request is sent.
- **Ask while an answer is streaming**: the new one supersedes it; the old stream reports
  `superseded` and its late deltas are discarded by `ask_id`.
- **Disconnected mid-answer**: the half-answer is closed out rather than left frozen on screen.
  The transcript is kept, so the next ask still has the whole interview.

## Notes

Each source runs on its own thread, because host audio APIs are blocking. Everything is behind
the `AudioSource` protocol in `audio/base.py` — `open()`, `read()`, `close()` — so the only
code that cannot be tested on Linux is the ~80 lines per hardware backend that open a device
and push bytes.

`stdout` is reconfigured to UTF-8 at startup. Whisper emits curly quotes and em dashes, and the
Windows console defaults to cp1252, where printing those raises `UnicodeEncodeError` and would
take the render loop down mid-meeting.
