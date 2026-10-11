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
| `MS_DATABASE_URL`          | unset   | `postgresql://…`; unset means nothing is stored — see below  |
| `MS_REDIS_URL`             | unset   | the live transcript; unset means the client keeps owning it  |
| `MS_ASK_CONTEXT_CHARS`     | `12000` | transcript sent to the answer proper; takes over from the client's own cap |
| `MS_TRANSCRIPT_MAX_TURNS`  | `200`   | turns read from the end at ask time, before character trimming |
| `MS_TRANSCRIPT_READ_TIMEOUT_S` | `0.5` | hard bound on resolving a transcript; falls back to the client's |
| `MS_TRANSCRIPT_FLUSH_TURNS`| `20`    | snapshot cadence, so a `SIGKILL` costs seconds not a meeting   |
| `MS_PERSIST_DISCARDED`     | `true`  | record echo-suppressed, filtered and dropped utterances        |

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
| `transcript.py` | renders turns into the text a model sees; pure, and byte-identical to the client's |
| `passwords.py`  | argon2id hashing for the users table                                    |
| `store/`        | persistence: Redis for the live transcript, Postgres for the record     |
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

`ask` arrives on the same WebSocket as the audio and carries its own system prompt. Whether it
also carries a transcript depends on which end owns one — see **Persistence** below. With
`MS_REDIS_URL` set the server accumulates the interview itself and `ask` needs only the prompt;
without it, the client sends its own transcript exactly as it always did, and the server holds
no conversation state at all.

The reasoning for the original arrangement is worth keeping, because it is what the store had
to answer: a `Session` dies with its socket, so a transcript kept *on the session* would be
wiped by the reconnect it is most needed across. The fix is not to keep it on the session. It
is keyed by the `session_id` from the hello — which the client mints once per process and
re-sends on every reconnect — in a store that outlives the connection, so a reconnect now
*gains* the interview instead of losing it.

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

## Persistence

Off by default. Unset `MS_DATABASE_URL` and `MS_REDIS_URL` and the server behaves exactly as it
did before any of this existed: nothing is stored, an ask answers from the transcript the client
sent, `/healthz` reports `null` for both, and no failure here can touch a session. Same policy
as answers and captions, for the same reason.

The two halves are independent:

- **Redis** holds the live transcript, and is what makes the *server* the owner of the
  interview. Set it and `ready` carries `transcript_owner: "server"`, after which the client
  stops sending 12 KB on every keypress.
- **PostgreSQL** holds the durable record: users, meetings and their connections, the transcript
  snapshot, the lines the pipeline discarded, and every ask with both its answer stages.

Redis alone gives a transcript that survives a reconnect but not a restart. Postgres alone
records meetings, asks and answers but no transcript turns, because the snapshot is written
*from* the Redis stream.

```bash
createdb meeting_support
export MS_DATABASE_URL=postgresql://meeting:meeting@127.0.0.1:5432/meeting_support
export MS_REDIS_URL=redis://127.0.0.1:6379/0
uv run alembic -c server/alembic.ini upgrade head
```

Run Alembic from the **repository root**, where `.env` lives — `server/.env` is never read. The
URL comes from `MS_DATABASE_URL` rather than `alembic.ini`, so no credential is committed and
the server and its migrations cannot disagree about which database they mean. If you edit
`store/models.py`, `uv run alembic -c server/alembic.ini check` tells you whether a migration is
missing; the server itself compares its applied revision against head at startup and **disables
the Postgres half with a loud log line** rather than writing against a schema it does not match.

Run Redis with `maxmemory-policy noeviction`. Under any evicting policy the live transcript can
be thrown away mid-meeting and the model then reads a silently shortened one, with no error
anywhere. A three-hour meeting is roughly half a megabyte, so this costs nothing to get right;
the server probes the policy at startup and warns.

### Two identities, and one ordering

`session_id` is a uuid4 the **client** mints once per process and re-sends on every reconnect,
but each reconnect builds a brand-new `Session` whose per-source `seq` restarts at 0. So what
the protocol calls a session splits in two: a `meetings` row, which spans reconnects, and a
`connections` row per socket. `meetings.id` is a `uuid5` of the client's `session_id`, which
means the meeting id needs no database round trip (so Redis works without Postgres) and
client-supplied text never ends up in a Redis key.

Ordering is `turn_no`, a dense monotonic per-meeting counter allocated by Redis, and **nothing
else**. Never sort a transcript by `start_s`: those are offsets into one source's own audio
timeline, the two sources' timelines are not comparable, and `source_restart` resets them to 0
mid-meeting — so `(source, start)` collides. `turn_no` is arrival order, which is also the order
the candidate saw. `client_cli/src/transcript.py` reached the same conclusion independently.

`turn_no` is also why `meetings.turn_count` exists. The counter lives in Redis and can expire or
be evicted; if it restarted from 1 while Postgres still held rows, the snapshot's
`ON CONFLICT DO NOTHING` would discard every new turn as a duplicate of an old one — silent data
loss. So the counter is reseeded from `turn_count` whenever a connection opens.

### What gets written, and when

Finals go to Redis the moment they go to the socket. The snapshot into Postgres runs every
`MS_TRANSCRIPT_FLUSH_TURNS` turns or `MS_TRANSCRIPT_FLUSH_INTERVAL_S` seconds, plus once at
close, so a `SIGKILL` costs seconds of transcript rather than a whole meeting. The Redis cursor
advances only after Postgres commits, so a crash in between re-copies a few turns into an
idempotent upsert instead of losing them.

Everything else is queued to a single background writer with a bounded queue that **drops** when
full — the same policy as `Session._send`, because nothing on the audio or answer path may block
on a database.

Three things are recorded that the pipeline used to destroy, and they are the reason
`discarded_turns` and a couple of `answer_stages` columns exist at all:

- **echo-suppressed finals, filtered hallucinations, prompt echoes and overload drops**
  (`MS_PERSIST_DISCARDED`). Each is a threshold that, when wrong, deletes something a human
  said; none was tunable without the text it removed. An overload drop has no text, because the
  audio was never transcribed — but the hole it leaves in the transcript was otherwise invisible.
- **the abandoned answer** — `answer_stages.shown = false`. When a pre-answer's `COMPLETE`
  verdict cancels the answer proper, that answer was already partly generated and already
  billed. Storing it is the only way to find out whether `MS_ANSWER_QUICK_CAN_FINISH` is making
  good calls, by reading the bridge next to the essay it replaced.
- **the quick stage's hidden fields** — `verdict`, `clean`, `received_chars` — and
  `first_token_at` on both stages, which turns every hand-measured latency claim in `config.py`
  into a query.

### Where it must not get in the way

The ask path is the one that matters. A transcript is resolved from an **in-process mirror** of
the turns, not from Redis — filled once at connect time, off the critical path — so the common
case does no I/O at all before the line in `Session._run_ask` that spawns the pre-answer. That
is not only about latency: once the client has been told the server owns the transcript it stops
sending one, so a Redis that dies mid-interview would otherwise leave an ask with nothing to
answer from. With the mirror, a store that fails after the handshake costs durability and the
pre-reconnect history, never the interview in progress.

`Session._resolve_transcript` can neither raise nor exceed `MS_TRANSCRIPT_READ_TIMEOUT_S`, and
the timeout is applied **there rather than inside the store**: a bound that only exists in the
implementation covers the blocking this version knows about, not the kind nobody predicted. It
sits in front of the exactly-one-`answer_end` invariant, so it falls back to the client's
transcript on anything at all.

The recorder's lifecycle belongs to the **route**, not the session: `Session.close()` cancels its
own tasks before the drain loop has produced the meeting's last finals, which are exactly the
turns the close-time snapshot exists to save.

### One thing to know before populating `user_id`

`session_id` is client-chosen and unvalidated, and the meeting key is unique on it. Two clients
that pick the same value share a meeting and interleave transcripts — which means one person's
interview can appear in another's prompt, and a reconnect is indistinguishable from a collision
on the wire. That is an accepted risk for a single-user local server, and the server logs a
warning when a hello joins a meeting that already has an open connection. It stops being
acceptable the moment `meetings.user_id` is actually populated: the key then has to become
`(user_id, client_session_id)`, with `user_id` `NOT NULL`, since Postgres treats NULLs as
distinct in a unique index. There is a migration attached to that decision.

The `users` table ships with the schema but nothing authenticates yet. It stores
`password_hash` (argon2id) and has no `password` column; `passwords.py` notes that both hashing
functions must move to a thread when a login flow arrives, since argon2 is 50-100 ms of CPU on
the loop that also runs the audio path.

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

**A transcript is ordered by `turn_no`, never by a timestamp.** `start_s` and `end_s` are
offsets into one source's *own* audio timeline. The two sources' timelines are not comparable,
and `source_restart` resets one to 0 mid-meeting, so `(source, start)` collides and a sort by
either silently interleaves one part of the conversation into another. `turn_no` is a dense
per-meeting append counter and is the only ordering in the system. There is a test that fails if
this is forgotten.

**The server-side renderer must match the client's byte for byte.** Both output contracts were
tuned against that exact text, and `recent_transcript` trims it line by line assuming one line
is one merged turn. `server/tests/test_transcript_render.py` and
`client_cli/tests/test_transcript.py` assert the same golden string from both sides.

**Live captions belong in the prompt.** Whisper's final lands ~4 s after the interviewer stops
talking and the candidate presses the key well inside that window, so at ask time the question
frequently exists *only* as a caption partial. Only finals are stored, so a transcript rendered
from stored turns alone drops the question being asked — which is a severe regression that no
test built from completed utterances would catch.

**Audio frames are not compressed.** uvicorn and the `websockets` client both enable
permessage-deflate by default; zlib-compressing PCM 25 times a second burns the CPU the model
needs for ~8 % savings. Both ends disable it.
