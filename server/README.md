# server

FastAPI server that segments incoming audio with a VAD and transcribes each utterance locally
with faster-whisper.

```bash
uv run python server/src/main.py --port 8000     # --host, --log-level, --reload
uv run python server/src/bench.py --audio speech.wav   # tune whisper for this host
```

Always a single process: each worker would load its own copy of the model, so `--workers` is
not exposed.

## Endpoints

- `GET /healthz` — `200` once the model is loaded, `503` with `{"status": "loading"}` before.
- `WS /v1/stream` — the transcription session. See `protocol/README.md` for the frame format.

## Configuration

Every setting is an environment variable prefixed `MS_` (also read from a `.env` file). The
ones worth touching:

| variable                   | default | notes                                                      |
| -------------------------- | ------- | ---------------------------------------------------------- |
| `MS_WHISPER_MODEL`         | `small` | `tiny`/`base`/`small`/`medium`/`large-v3`                   |
| `MS_WHISPER_DEVICE`        | `cpu`   | `cuda` if you have a GPU                                    |
| `MS_WHISPER_COMPUTE_TYPE`  | `int8`  | measure with `src/bench.py`; `int8_float32`, `float32`, `float16` |
| `MS_WHISPER_CPU_THREADS`   | `0`     | 0 lets CTranslate2 decide (maps to `intra_threads`)         |
| `MS_WHISPER_NUM_WORKERS`   | `2`     | concurrent transcriptions; one client already needs 2       |
| `MS_LANGUAGE`              | `en`    | `auto` detects, at the cost of an extra encoder pass per utterance |
| `MS_BEAM_SIZE`             | `1`     | 5 is more accurate and roughly twice as slow                |
| `MS_ENABLE_PARTIALS`       | `true`  | live captions; set false to save CPU and show finals only   |
| `MS_PARTIAL_MODEL`         | `tiny`  | caption model; must stay small (runs ~1x/s/source)          |
| `MS_PARTIAL_INTERVAL_MS`   | `400`   | sleep between caption updates, plus ~0.55s of inference     |
| `MS_HANGOVER_MS`           | `600`   | trailing silence that ends an utterance                     |
| `MS_MAX_UTTERANCE_MS`      | `7000`  | hard cut, bounds latency during a monologue                 |
| `MS_ECHO_SUPPRESSION`      | `true`  | drop mic lines that duplicate the speaker channel           |
| `MS_PENDING_PER_SOURCE`    | `3`     | queued utterances before the oldest is dropped (with a warning) |

`MS_WHISPER_LOCAL_FILES_ONLY=true` and `MS_WHISPER_DOWNLOAD_ROOT=/path` are available for
air-gapped or pre-seeded deployments.

## Module map

All paths below are under `src/`.

| file            | responsibility                                                          |
| --------------- | ----------------------------------------------------------------------- |
| `main.py`       | entry point; pins OpenBLAS to one thread *before* numpy is imported     |
| `config.py`     | `Settings`, every knob with its rationale                               |
| `transcriber.py`| faster-whisper wrapper and thread pool                                  |
| `segmenter.py`  | `VadSegmenter` — pure, synchronous, fully unit-tested                    |
| `stabilizer.py` | LocalAgreement-2, so caption text stops rewriting itself                 |
| `session.py`    | one session per connection, holding both sources                        |
| `echo.py`       | correlates the two channels to catch speaker-to-mic bleed               |
| `filters.py`    | text normalisation and the hallucination filter                         |
| `routes/stream.py` | the WebSocket endpoint: receive loop, single writer task             |
| `bench.py`      | latency sweep used to pick the defaults above                           |

## Things that look like details but are not

**`transcribe()` returns a lazy generator.** Only feature extraction happens when you call it;
the encoder and decoder run while you iterate. `transcriber.py` drains it with `list(...)`
*inside* the thread pool. If that iteration ever moves back to the event loop, the server
blocks for seconds per utterance and WebSocket pings start timing out.
`test_generator_is_drained_off_the_event_loop` guards this.

**Concurrent `transcribe()` on one model is safe — but never pass `chunk_length`.** CTranslate2
is built for concurrency and releases the GIL, and `WhisperModel` keeps no per-call state. The
exception is the shared `FeatureExtractor`, which mutates itself when `chunk_length` is set.

**Audio must be scaled to float32.** Handing whisper raw int16 produces log-mel garbage and
confident-sounding gibberish rather than an error.

**Shutdown waits for in-flight work.** An utterance already popped from the queue is in the
model; waiting only for the queue to drain cancels the last sentence of the meeting.

**Readiness does not wait for the caption model.** `/healthz` goes green once the
transcription model is loaded; the caption model loads behind it and, if it fails, is dropped
so the server keeps producing finals instead of dying. The caption loop skips while it is
still loading.

**The route closes the socket explicitly.** Starlette does not close it when the handler
returns, so a client that keeps reading would wait forever.

**Audio frames are not compressed.** uvicorn and the `websockets` client both enable
permessage-deflate by default; zlib-compressing PCM 25 times a second burns the CPU the model
needs for ~8 % savings. Both ends disable it.
