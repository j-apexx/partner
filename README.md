# meeting-support

A meeting assistant that runs on your own machines. The first feature is live transcription of
**both sides** of a meeting: your microphone and the audio coming out of your speakers.

```
$ uv run python client_cli/src/main.py
[capturing mic: Headset Microphone]
[capturing loopback: Headphones]
[connected: small on cpu (int8), language=en]
They: so the migration is scheduled for next Tuesday
You: can we push that to Thursday
They: that works, I'll update the ticket
```

The client runs on your Windows laptop and captures audio. The server transcribes it
locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — no audio leaves your
machines, and no cloud API is involved.

## Layout

This is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) of three
projects:

```
meeting-support/
├── pyproject.toml          workspace + shared ruff config
├── protocol/               the one installed package
│   ├── pyproject.toml
│   ├── meeting_protocol/   frames.py, messages.py
│   └── tests/
├── server/
│   ├── pyproject.toml      dependencies only
│   ├── src/                app.py, config.py, session.py, segmenter.py, ...
│   └── tests/
└── client_cli/
    ├── pyproject.toml      dependencies only
    ├── src/                cli.py, stream.py, render.py, audio/
    └── tests/
```

`server/` and `client_cli/` are **applications, not libraries**: nothing installs them. Each
`src/` is a plain source directory that lands on `sys.path` because `main.py` lives in it, so
its modules import each other by bare name:

```python
from session import Session  # server/src/session.py
from audio import make_source  # client_cli/src/audio/
```

Both are marked `package = false`, so `uv sync` installs their dependencies and nothing else.
That also keeps the two dependency sets apart — a laptop running only the client never pulls
CTranslate2, onnxruntime or faster-whisper (66 MB of site-packages against 464 MB).

`protocol/` is the exception: it is a real installed package, because it is a library both
sides import rather than an application either one runs. Keeping it installed instead of
copied is what stops the wire format from drifting between the two.

## Quick start

```bash
uv sync --all-packages

# terminal 1 -- the server (first run downloads ~480 MB of model weights)
uv run python server/src/main.py --port 8000

# terminal 2 -- the client
uv run python client_cli/src/main.py --server ws://127.0.0.1:8000/v1/stream
```

`GET /healthz` returns 503 until the model has finished loading, so you can wait for a usable
server rather than guessing.

## Trying it without a microphone

Any machine can replay WAV files as if they were live capture devices, in real time. This is
how the whole pipeline is tested on a headless Linux box:

```bash
uv run python client_cli/src/main.py \
  --wav-speaker they.wav \
  --wav-mic you.wav \
  --mic-delay 2.0 --plain
```

The files must be 16-bit PCM WAV; any sample rate and channel count works (they are downmixed
and resampled like real device audio).

## How it works

```
  Windows laptop                                  server
┌─────────────────────┐                      ┌───────────────────────────────┐
│ mic ───────┐        │   one WebSocket      │ ┌─ VAD segmenter (mic)        │
│            ├─ 16kHz ├─────────────────────►│ ├─ VAD segmenter (speaker)    │
│ speaker ───┘  mono  │   PCM frames +       │ │                             │
│ (WASAPI loopback)   │   JSON transcripts   │ └► faster-whisper (shared)    │
└─────────────────────┘                      └───────────────────────────────┘
```

Both sources travel over a **single** connection, tagged by a source byte. That keeps one
session object per client, which is what makes echo suppression possible: it has to correlate
the two channels.

Transcription runs at two speeds at once, which is what makes it feel live:

* a **caption pass** re-transcribes the utterance in progress every ~1 s with a small model,
  so text appears while someone is still talking;
* a **final pass** transcribes each completed utterance with the accurate model and replaces
  the caption.

Utterances are cut by [webrtcvad] after 600 ms of silence. A long monologue is cut at the next
short pause past 4.5 s, and hard-cut at 7 s, so output never stalls behind someone who does not
stop talking.

[webrtcvad]: https://github.com/wiseman/py-webrtcvad

### Latency, measured

On an 8-vCPU AVX2 machine with no GPU (`uv run python server/src/bench.py`):

| audio in | `small` | `tiny` |
| -------- | ------- | ------ |
| 2 s      | 3.73 s  | 0.55 s |
| 5 s      | 3.85 s  | 0.57 s |
| 10 s     | 4.24 s  | 0.57 s |

The number that matters is how flat those columns are. Whisper always pads its encoder input to
a 30-second window, so **utterance length barely affects cost** — a 2-second "sounds good" is
nearly as expensive as a 10-second sentence. Everything below follows from that.

End to end, against the same recording:

| | time to first text | new text every |
| - | - | - |
| captions (`tiny`) | **0.5 s** | ~0.95 s |
| finals (`small`)  | 4.0–4.8 s after the speaker stops | per utterance |

~0.5 s is the floor for a whisper-based caption pass: it is one `tiny` inference, and that
fixed 30-second encoder window is paid on every update. Going lower means a genuinely streaming
architecture (an RNN-T/Zipformer transducer, which is what Teams and Meet use) rather than
re-running an offline model.

Design consequences:

- Beam size defaults to 1 and the temperature fallback ladder is disabled. Whisper's default
  ladder re-decodes a difficult clip up to six times, which is the worst tail-latency risk in
  the system.
- The caption model must stay small. Pointing `MS_PARTIAL_MODEL` at `small` would cost ~4 s per
  update — slower than just waiting for the final.
- A caption pass alone would make text visibly rewrite itself, because each pass is an
  independent guess (`"Like your cut"` → `"What your country can do?"`). `src/stabilizer.py`
  applies LocalAgreement-2: a word is committed once two consecutive passes agree on it, and
  committed words never change again. Partials carry that prefix as `committed`, and the client
  renders it as settled text with a dimmer provisional tail.
- Captions cost CPU continuously — roughly one `tiny` inference per second per source. Turn
  them off with `MS_ENABLE_PARTIALS=false` on a weaker host and you are back to finals only.

Measure your own host before trusting the defaults — `int8` is only the fastest choice on some
CPUs:

```bash
uv run python server/src/bench.py --audio meeting.wav
```

On this machine `int8` and `int8_float32` tied and `float32` was 35 % slower, but a CPU without
VNNI can invert that.

## Use headphones

On laptop speakers your microphone also hears the other participants, so the same sentence is
transcribed twice — once as `They:` and once as `You:`. The server detects and suppresses most
of it (a mic line is dropped when it overlaps known speaker speech *and* its words match a
nearby `They:` line) and warns you once. Headphones are the real fix.

## Development

```bash
uv run ruff check .
uv run ruff format .

# One project at a time: both apps have a src/ on sys.path, and `main.py` and `config.py`
# exist in each, so a single combined run would import the wrong one.
uv run --directory protocol   pytest
uv run --directory server     pytest
uv run --directory client_cli pytest
```

The test suite injects a fake transcriber, so everything except the Windows capture backends is
covered without downloading a model. See `server/README.md` for configuration and
`client_cli/README.md` for the capture backends.
