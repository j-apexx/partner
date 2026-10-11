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
  Also reports `captions`, `answers` and `answers_quick`, which are `null` when those are
  unavailable.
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
| `MS_CAPTION_ENGINE`        | `streaming` | `streaming` / `whisper` / `off` — see below             |
| `MS_CAPTION_MODEL_DIR`     | `models` | where `fetch_models.py` puts the streaming model          |
| `MS_CAPTION_NUM_THREADS`   | `2`     | intra-op threads; 4 is measurably *slower*                  |
| `MS_PARTIAL_MODEL`         | `tiny`  | only used by the `whisper` caption engine                   |
| `MS_HANGOVER_MS`           | `600`   | trailing silence that ends an utterance                     |
| `MS_MAX_UTTERANCE_MS`      | `7000`  | hard cut, bounds latency during a monologue                 |
| `MS_ECHO_SUPPRESSION`      | `true`  | drop mic lines that duplicate the speaker channel           |
| `MS_PENDING_PER_SOURCE`    | `3`     | queued utterances before the oldest is dropped (with a warning) |
| `MS_ANSWER_PROVIDER`       | `groq`  | `groq` / `openrouter` / `gemini` / `off` — see below        |
| `MS_GROQ_API_KEY`          | unset   | plain `GROQ_API_KEY` works too; no key means answers are off |
| `MS_ANSWER_MODEL`          | unset   | empty means the provider's default                          |
| `MS_ANSWER_MAX_TOKENS`     | unset   | omitted from the request, so the model's own ceiling applies; set it only to bound spend |
| `MS_ANSWER_STALL_TIMEOUT_S`| `25`    | per-read on the stream, so this is the stall detector — and thinking is silence on it |
| `MS_ANSWER_TOTAL_TIMEOUT_S`| `120`   | wall clock for one answer; a backstop, not a patience budget |
| `MS_ANSWER_QUICK_PROVIDER` | `groq`  | the ~2s pre-answer; `off` for one answer only — see below   |
| `MS_ANSWER_QUICK_MODEL`    | unset   | empty means `openai/gpt-oss-20b` on groq                      |
| `MS_ANSWER_QUICK_MAX_TOKENS`| `384`  | a real cap, unlike the answer's: this stage must stay short  |
| `MS_ANSWER_QUICK_REASONING_EFFORT`| `low` | the default model reasons; unbounded it thinks instead of answering |
| `MS_ANSWER_QUICK_TOTAL_TIMEOUT_S`| `3` | also how long the full answer may be held back behind the bridge |
| `MS_ANSWER_QUICK_CONTEXT_CHARS`| `2000` | how much transcript the bridge is sent, from the end; 0 sends all of it |
| `MS_ANSWER_QUICK_CAN_FINISH`| `true` | let a bridge that reports it finished cancel the full answer (small talk, single facts) |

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
| `captions.py`   | the caption engines: streaming transducer, and the whisper fallback      |
| `answers.py`    | "what should I say?": SSE decoding, one engine for all three providers, and the two output contracts |
| `fetch_models.py` | downloads the streaming caption model                                 |
| `stabilizer.py` | LocalAgreement-2; needed only by the whisper caption engine              |
| `session.py`    | one session per connection, holding both sources                        |
| `echo.py`       | correlates the two channels to catch speaker-to-mic bleed               |
| `filters.py`    | text normalisation and the hallucination filter                         |
| `routes/stream.py` | the WebSocket endpoint: receive loop, single writer task             |
| `bench.py`      | latency sweep used to pick the defaults above                           |

## Caption engines

`MS_CAPTION_ENGINE=streaming` (default) runs a streaming Zipformer transducer via sherpa-onnx:
stateful per source, emitting words as audio arrives at ~0.24 s. Download it once with
`python src/fetch_models.py`; without it the server logs a warning and shows finals only.

`whisper` re-transcribes the live utterance with `MS_PARTIAL_MODEL` about once a second. No
download, but ~0.5 s latency, text in clumps, and ~1.5x the CPU of the streaming engine.

`off` shows only the accurate finals.

Segmentation stays with `webrtcvad` either way. sherpa's own endpoint detection is
decoder-driven and is deliberately disabled: two segmentation authorities would disagree, and
caption lines would stop lining up with the finals that replace them.

## Answers

`ask` arrives on the same WebSocket as the audio and carries both its own system prompt and its
own transcript, so **the server holds no conversation state.** That is deliberate: there is no
session registry, a reconnect builds a fresh `Session`, and a transcript kept here would be
wiped mid-interview. The client already receives every final and partial, so it accumulates one
that survives the socket. See `client_cli/src/transcript.py`.

The prompt is two layers, and the split is the point. The client's text says *what* to answer —
the role, the seniority, the domain. `OUTPUT_CONTRACT` in `answers.py` says *how*: plain
speakable sentences, no markdown, tables, lists or emoji. Shape belongs here rather than to the
caller because it is a property of the medium — text read off a terminal and spoken aloud
seconds later — and because a guardrail a client can opt out of is not one.

`compose_system_prompt` appends the contract **after** the role prompt: the closing instruction
is the one a model weights most, so a client asking for bullet points loses to it instead of
fighting it. Composition happens in `Session._run_ask`, not inside the engine, because it is
policy rather than transport — every engine inherits it, and a test can read the prompt that
was actually sent rather than assume the guardrail was applied.

A prompt is guidance, not a guarantee, so the client never trusts it: answer text reaches the
terminal through `rich.text.Text`, never as a markup string. Otherwise `console.print` reads
square brackets as style tags, which silently deleted `[p90]` from an answer and raised
`MarkupError` on `[/]` — taking the receive loop with it.

Groq, OpenRouter and Gemini all speak the OpenAI chat-completions dialect, so
`OpenAICompatibleAnswerEngine` drives all three and the provider is a base URL plus a model
name. `MS_ANSWER_BASE_URL` overrides the base URL, for an OpenAI-compatible proxy or a local
stand-in during testing.

### Two stages, sometimes one

A good answer takes about five seconds to be worth reading, and the candidate has to start
talking within two. So each ask fires **two** requests in parallel: a small, fast *pre-answer*
(`MS_ANSWER_QUICK_*`, groq by default) and the answer proper. The pre-answer's two or three
sentences are a bridge to start speaking from; the answer streams in underneath it.

Each stage composes its own contract from the *same* client role prompt —
`compose_quick_system_prompt` and `QUICK_OUTPUT_CONTRACT` for the bridge. That contract
inverts two of `OUTPUT_CONTRACT`'s decisions on purpose: it names a length, and it asks for
less than the model would volunteer. A token cap cannot do that job, because the provider cuts
the stream wherever the budget runs out and mid-sentence is unreadable aloud —
`MS_ANSWER_QUICK_MAX_TOKENS` bounds spend, and the prompt is what keeps the bridge short. The
bridge is also forbidden from promising what comes next: whatever it says has been spoken by
the time the full answer exists, so it must not commit the candidate to a shape that answer
never agreed to.

The bridge is also sent **less**: `recent_transcript` trims the client's transcript to
`MS_ANSWER_QUICK_CONTEXT_CHARS` from the end, whole turns at a time. It is answering the last
turn, so every character beyond that is paid for in time to first token — while the answer
proper, which reasons over the interview, still gets all of it.

Each delta is tagged `stage: "quick"` or `stage: "primary"` (absent means `primary`), and the
stages never interleave: the answer's deltas are **held** until the pre-answer stage is
finished, so the candidate reads one region top to bottom instead of watching two answers
race. Holding costs the answer nothing — its request was in flight the whole time — and is
bounded by `MS_ANSWER_QUICK_TOTAL_TIMEOUT_S`, which is therefore a display deadline as much as
a request one.

**Sometimes the bridge is the whole answer.** Its first line is a verdict — `COMPLETE` or
`MORE` — parsed by `take_quick_verdict` and stripped before any text reaches the client. On
`COMPLETE` the answer proper is cancelled and the ask ends right behind the bridge, because a
greeting or a single fact does not need 2300 characters the candidate has to skip past while
talking. That is nearly free: the answer's deltas were held anyway, so the stage that gets
dropped was never on screen, and the verdict is always known before the hold opens. The failure
is asymmetric — a hard question wrongly called `COMPLETE` leaves the candidate with two
sentences and nothing behind them — so the bar in the contract is high, the verdict is
disbelieved unless the bridge finished cleanly and actually said something
(`Session._bridge_was_enough`), and `MS_ANSWER_QUICK_CAN_FINISH=false` turns it off entirely.
`answer_end` says `quick_only: true` so the client can tell the candidate nothing more is
coming. An abandoned answer is still billed for the tokens it generated before the cancel.

The pre-answer is a bonus and is treated like one. It cannot delay the answer past that bound
and cannot fail it: every failure is logged and swallowed, not sent, because a red line on
screen mid-question costs more than the bridge is worth. An operator problem is discoverable
in the log and in `/healthz` instead, before an interview rather than during one.
`answer_end`'s `reason` describes the answer proper when there was one, so a failure after a
bridge has been read out still tells the candidate that the text on screen is all they get.

Four things in `session.py` are load-bearing:

- the answer path uses `_send_async` (`await out.put`) rather than `_send`, because `_send`
  **drops** when the outbound queue is full. That is right for disposable captions and wrong
  for an answer, where a lost delta silently mangles the middle of a sentence someone is about
  to read out loud;
- deltas are coalesced on a `MS_ANSWER_DELTA_FLUSH_MS` window. Providers emit a chunk per
  token, and one WebSocket frame each would swamp that same queue;
- that same coalescing buffer doubles as the hold buffer, and the gate on it is an explicit
  `show` event set **only by the orchestrator, after it has decided**. Not the pre-answer's
  state: both tasks become runnable in the same loop iteration when the bridge ends, and the
  order they are resumed in is not ours to choose, so a gate reading the bridge would let a
  flush win that race and show a line of an answer about to be thrown away;
- the answer proper's `error` and `warning` frames are recorded on its stage object and sent by
  the orchestrator, not by the stage. They have to be droppable: a provider failure at 0.2s
  must not put a red line under an ask the bridge answered perfectly well.

`Session.close` cancels all three tasks *before* the drain loop, and awaits them. A provider
that has stopped sending would otherwise hold the socket open for the full drain timeout, and a
cancelled-but-unawaited stream is still inside an httpx response the lifespan is about to
close underneath it.

Every ask ends with exactly one `answer_end`, on every path including every failure. A client
whose "thinking" indicator never clears is the worst failure this feature can have, so it is an
invariant with a test rather than a hope. The pre-answer stage never contributes one.

Hosted model ids are retired on short notice. A dead one returns 404, which is reported as
`answer_bad_request` naming the setting for the stage that used it — `MS_ANSWER_MODEL` or
`MS_ANSWER_QUICK_MODEL`.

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

**Caption audio must be float32.** `accept_waveform` silently accepts int16 and quietly
degrades accuracy rather than raising, so `captions.py` validates the dtype itself.

**The caption decoder must be drained after every feed.** Undecoded frames accumulate inside
the stream and the memory goes with them; `while recognizer.is_ready(s): decode` is mandatory,
not an optimisation.

**Caption frames go through a queue, not a task per frame.** A streaming decoder's state
depends on receiving audio strictly in order, which concurrent tasks would not guarantee.

**Readiness does not wait for the caption model.** `/healthz` goes green once the
transcription model is loaded; the caption model loads behind it and, if it fails, is dropped
so the server keeps producing finals instead of dying. The caption loop skips while it is
still loading.

**The route closes the socket explicitly.** Starlette does not close it when the handler
returns, so a client that keeps reading would wait forever.

**Audio frames are not compressed.** uvicorn and the `websockets` client both enable
permessage-deflate by default; zlib-compressing PCM 25 times a second burns the CPU the model
needs for ~8 % savings. Both ends disable it.
