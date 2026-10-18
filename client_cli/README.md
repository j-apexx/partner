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
| `--server URL`              | default `ws://127.0.0.1:8000/v1/stream`                       |
| `--language en` / `auto`    | pinning a language is faster and more stable                  |
| `--mic-device`, `--speaker-device` | device name, substring match                          |
| `--wav-mic`, `--wav-speaker` | replay files in real time instead of capturing               |
| `--mic-delay`, `--mic-gain` | offset / attenuate the replayed mic (simulates echo)          |
| `--record-raw DIR`          | also write the captured 16 kHz mono audio, for replay later   |
| `--plain`                   | finals only; also chosen automatically when stdout is a pipe  |
| `--ask-key KEY` / `none`    | key that asks what to say, default `?`                        |
| `--ask-after SECONDS`       | fire one ask on a timer, for runs with no terminal            |
| `-v`                        | debug logging, plus finals/captions/asks/drops and the network round-trip |

## Configuration

Flags for one run; constants in `src/config.py` to change a default for good. **The client
reads no environment variables and loads no `.env`** — there are few enough settings that
each already has a flag, and an ambient value that silently fails to apply is worse than one
typed in full.

| constant             | what it sets                                                      |
| -------------------- | ----------------------------------------------------------------- |
| `DEFAULT_SERVER`     | where the server is, when `--server` is not given                 |
| `DEFAULT_LANGUAGE`   | transcription language, when `--language` is not given            |
| `SYSTEM_PROMPT`      | who you are — **edit this for the role you are going for**         |
| `ASK_CONTEXT_CHARS`  | transcript sent with an ask, oldest turns dropped past it          |

So pointing the client at a server on another machine is either:

```powershell
uv run python client_cli/src/main.py --server ws://192.168.1.10:8000/v1/stream
```

or a one-word edit to `DEFAULT_SERVER` in `src/config.py` if it is always that host.

The *server* is configured the other way round — `MS_`-prefixed variables and a `.env` it
reads automatically — because it has dozens of settings and one real secret. The API key for
answers lives there, not here. See `server/.env.example`.

## Asking what to say

Press `?` and the server answers the question you were just asked, streaming the text back.
`SYSTEM_PROMPT` in `src/config.py` says what is particular to this interview — edit it for the
role, and add the company, the job description or your background if you have them. How to
answer is the server's job (its brief and output contracts), so leave that out. It is a plain constant, not a setting: a prompt is a paragraph of prose that
wants editing and re-reading, and a typo in it fails silently, as a worse answer, rather than
as an error.

Say nothing about formatting there. The answer comes back as plain speakable sentences, one
per line, with no markdown, tables, lists or emoji — because you are reading it aloud with
somebody waiting. That is the server's output contract (`answer_output_contract`, a setting on
its settings page; the shipped text is in `server/src/contracts.py`), appended after your prompt
and winning any disagreement with it. So change the answer's *shape* there and its *content*
here.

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
