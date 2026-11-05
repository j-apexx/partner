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
  Also reports `captions`, `answers`, `answers_quick`, `answers_fallback`, `answers_screen`,
  `llm_config` (`db` or `env`) and
  `answer_keys` (how many provider keys are in rotation and how many are cooling), which are
  `null` when those are unavailable. No authentication, so no fingerprints and no names.
  It also reports `signup`, which is the one capability a client has to know about *before* it
  has an account to authenticate with.
- `WS /v1/stream` — the transcription session. See `protocol/README.md` for the frame format.
  The hello may carry a `token`, which attributes the meeting to that account; see **Whose
  meeting it is** below.
- `POST /v1/auth/signup` — create a `user` account and sign it in. Unauthenticated, and off when
  `MS_SIGNUP_ENABLED=false`. Never mints an admin. The account waits for an admin's approval
  and no token comes back (`approval_required: true`), unless `MS_SIGNUP_REQUIRES_APPROVAL=false`.

The rest need a login and exist only where `MS_DATABASE_URL` is set — see **Admin API** below.

- `POST /v1/auth/login`, `POST /v1/auth/logout`, `GET /v1/auth/me`
- `PATCH /v1/auth/me` — change your own name (`{"name"}`), and nothing else
- `POST /v1/auth/password` — change your own password (`{"current_password", "new_password"}`).
  A wrong current password is a 403 `wrong_password`, throttled like a login. Every token of
  the account is revoked and a new one returned, shaped like a login's
- `GET /v1/config/llm` — the answer settings in force, where each came from, and key health.
  The prompts (the brief and the output contracts) are left out except for an admin
- `PATCH /v1/config/llm`, `DELETE /v1/config/llm/{field}`, `DELETE /v1/config/llm` — admin only
- `POST|PUT /v1/config/llm/keys/{provider}`,
  `DELETE /v1/config/llm/keys/{provider}/{fingerprint}[/cooldown]` — admin only
- `GET|POST /v1/users`, `PATCH|DELETE /v1/users/{id}` — admin only, including the reads
- `GET /v1/sessions`, `GET /v1/sessions/{id}`, `GET /v1/sessions/{id}/transcript`,
  `DELETE /v1/sessions/{id}` — your own meetings; an admin's are everybody's. A user's delete
  only hides the meeting from them (`meetings.hidden_at`) so an admin can still read it; an
  admin's delete removes it
- `GET|POST /v1/sessions/{id}/overview` — the Interview Coach's overview of an ended session
  (overall score, summary, what went well and badly), on every plan. `POST` starts writing it in
  the background unless it is written or being written (`?again=true` writes a new one); `GET`
  says `none`, `running`, `done`, `failed` or `interrupted`. Stored in `meeting_overviews`; the
  desktop client asks for it when a session ends
- `GET|POST /v1/profiles`, `PATCH|DELETE /v1/profiles/{id}` — your saved role prompts, private
  to you (admins included). A stream hello may name one as `profile_id`; the meeting keeps a copy
  of it, which `GET /v1/sessions/{id}` returns as `profile`
- `GET|POST /v1/prompt-sets`, `PATCH|DELETE /v1/prompt-sets/{id}`, `GET /v1/prompt-sets/defaults`
  — your own output contracts, on the Pro and Max plans only (`403 plan_required` otherwise).
  Only you can change them; an admin can read them with `GET /v1/users/{id}/prompt-sets`. See
  **Prompt sets** below
- `GET /v1/prompt-sets/{id}/versions`, `POST /v1/prompt-sets/{id}/versions/{vid}/restore` —
  every earlier version of a set, newest first, and putting one back (itself a new version)
- `/v1/coach/…` — the Interview Coach, on the Max plan only: `GET|POST /runs`,
  `GET|DELETE /runs/{id}`, `GET /runs/{id}/events`, `POST /runs/{id}/resume`,
  `POST /runs/{id}/commands` and `WS /stream`. See **Interview Coach** below

With `MS_DASHBOARD_DIR` set, the built dashboard is served from `/` by this same process — see
**Dashboard** below.

## Configuration

Configuration comes from two places, and which place depends on what the setting is.

**The environment** (`MS_`-prefixed, also read from a `.env` file) configures this machine:
transcription, captions, segmentation, echo, the HTTP bind, the store URLs. Decided before the
process starts, unchanged while it runs.

**The database** configures how the server answers: everything in `LlmSettings`
(`src/config.py`) — provider, model, timeouts, token caps, key rotation, `ask_context_chars`,
the two output contracts — and the provider API keys. No `MS_` variable sets any of them; they
are written through the admin API and take effect on the next ask. `MS_ANSWER_MODEL` or `GROQ_API_KEY` left in a `.env`
configures nothing, and the server says so at startup rather than leaving you to wonder.

So `MS_DATABASE_URL` is the hinge: without it there is no stored configuration, hence no API
keys and no answers. Transcription is unaffected and still entirely local.

The environment settings worth touching:

The five `MS_WHISPER_*` settings below are only the starting values: an admin can change them
on the dashboard's Settings page (`PATCH /v1/config/whisper`). A saved value is stored in the
database, overrides the environment, and survives a restart. The new model loads in the
background and replaces the running one once it is ready; a model that fails to load leaves the
current one running and the dashboard shows why.

| variable                   | default | notes                                                      |
| -------------------------- | ------- | ---------------------------------------------------------- |
| `MS_WHISPER_MODEL`         | `base`  | `tiny`/`base`/`small`/`medium`/`large-v3`                   |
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
| `MS_VAD_MIN_SNR_DB`        | `10`    | a speech frame must be this far above the room's background; 0 turns it off |
| `MS_VAD_MIN_PERIODICITY`   | `0.5`   | utterances must start on, and contain, voiced (pitched) audio; 0 turns it off |
| `MS_ECHO_SUPPRESSION`      | `true`  | drop mic lines that duplicate the speaker channel           |
| `MS_ECHO_GATE`             | `true`  | once echo is heard, mic audio no louder than echo is not speech while the meeting plays |
| `MS_ECHO_GATE_MARGIN_DB`   | `6`     | lower keeps more of what you say over the interviewer; higher catches more echo |
| `MS_ECHO_STRICT`           | `true`  | once echo is heard, mic lines and captions said mostly over the meeting audio are dropped |
| `MS_PENDING_PER_SOURCE`    | `3`     | queued utterances before the oldest is dropped (with a warning) |
| `MS_DATABASE_URL`          | unset   | `postgresql://…`; also where the answer configuration lives — see below |
| `MS_REDIS_URL`             | unset   | the live transcript; unset means the client keeps owning it  |
| `MS_TRANSCRIPT_MAX_TURNS`  | `200`   | turns read from the end at ask time, before character trimming |
| `MS_TRANSCRIPT_READ_TIMEOUT_S` | `0.5` | hard bound on resolving a transcript; falls back to the client's |
| `MS_TRANSCRIPT_FLUSH_TURNS`| `20`    | snapshot cadence, so a `SIGKILL` costs seconds not a meeting   |
| `MS_PERSIST_DISCARDED`     | `true`  | record echo-suppressed, filtered and dropped utterances        |
| `MS_CLOSE_STALE_ON_STARTUP`| `true`  | at startup, end sessions a stopped or killed server left open (as of their last activity, Redis lines copied over first); turn off when several servers share one database |
| `MS_LLM_CONFIG_RELOAD_INTERVAL_S` | `60` | how often the stored answer configuration is re-read; 0 reads it once at startup |
| `MS_AUTH_TOKEN_TTL_S`      | `43200` | how long a login token lasts; 12 hours is a working day        |
| `MS_DASHBOARD_DIR`         | unset   | `dashboard/dist` after `npm run build`; serves the admin console from `/` |

`MS_WHISPER_LOCAL_FILES_ONLY=true` and `MS_WHISPER_DOWNLOAD_ROOT=/path` are available for
air-gapped or pre-seeded deployments.

## Module map

All paths below are under `src/`.

| file            | responsibility                                                          |
| --------------- | ----------------------------------------------------------------------- |
| `main.py`       | entry point; pins OpenBLAS to one thread *before* numpy is imported     |
| `config.py`     | `Settings`, every knob with its rationale                               |
| `transcriber.py`| faster-whisper wrapper and thread pool                                  |
| `segmenter.py`  | `VadSegmenter` — pure, synchronous, fully unit-tested; noise, click and rustle gates |
| `captions.py`   | the caption engines: streaming transducer, and the whisper fallback      |
| `answers.py`    | "what should I say?": SSE decoding, one engine for all three providers, prompt composition |
| `contracts.py`  | the default output contract for each stage — prose, and the reasoning behind every line |
| `keypool.py`    | several keys per provider: rotation order, per-key cooldown, and the health an operator reads |
| `llm_config.py` | which answer settings the database may override, and how a stored row becomes a `Settings` |
| `runtime.py`    | the live configuration: one immutable snapshot per ask, and the engine swap |
| `auth.py`       | login, bearer tokens, the throttle, and the guards on the admin routes   |
| `adduser.py`    | creates the first account; everything after that is `routes/users.py`    |
| `routes/auth.py`, `routes/config.py`, `routes/users.py`, `routes/sessions.py` | the admin API |
| `routes/dashboard.py` | serves the built dashboard off this origin, with the SPA fallback  |
| `fetch_models.py` | downloads the streaming caption model                                 |
| `stabilizer.py` | LocalAgreement-2; needed only by the whisper caption engine              |
| `session.py`    | one session per connection, holding both sources                        |
| `transcript.py` | renders turns into the text a model sees; pure, and byte-identical to the client's |
| `passwords.py`  | argon2id hashing for the users table                                    |
| `store/`        | persistence: Redis for the live transcript, Postgres for the record     |
| `echo.py`       | correlates the two channels to catch speaker-to-mic bleed; per-frame echo gate |
| `filters.py`    | text normalisation and the hallucination filter                         |
| `routes/stream.py` | the WebSocket endpoint: receive loop, single writer task             |
| `bench.py`      | latency sweep used to pick the defaults above                           |
| `coach/transcript.py` | the coach's transcript: `They:`/`You:` turns, exchanges, prefixes, quotes back to offsets |
| `coach/overviews.py` | a session's overview, written in the background when it ends            |
| `coach/llm.py`  | the coach's own model calls: JSON-schema output, streaming, key rotation, rate-limit waits |
| `coach/prompts.py`, `coach/schemas.py` | what the coach is told, and the shape of every answer it must give |
| `coach/replay.py` | a question replayed through a headless `Session`, the way a live ask runs |
| `coach/gate.py` | the verification verdict; a pure function                                 |
| `coach/runner.py` | one run: the phases, checkpoints, rounds, and what gets persisted after each step |
| `coach/registry.py` | the runs in progress: tasks, limits, commands, and the live event fan-out |
| `routes/coach.py` | the coach's REST routes and its WebSocket                               |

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

The prompt is three layers, and the split is the point. The server's **brief**
(`answer_brief`, default `ANSWER_BRIEF` in `src/contracts.py`) comes first and holds everything
that is the same for every interview: how to read the transcript, what a strong answer has in
it. The client's text comes next, under "My notes for this interview:", and holds only what is
particular to this one — the role, the company, the job description, the candidate's
background. The server's **output contract** comes last and says *how*: which question to
answer, never asking back, plain speakable sentences, no markdown, tables or emoji. Shape belongs here rather than to the caller because it
is a property of the medium — text read off a terminal and spoken aloud seconds later — and
because a guardrail a client can opt out of is not one.

`compose_system_prompt` appends the contract **after** the role prompt: the closing instruction
is the one a model weights most, so a client asking for bullet points loses to it instead of
fighting it. Composition happens in `Session._run_ask`, not inside the engine, because it is
policy rather than transport — every engine inherits it, and a test can read the prompt that
was actually sent rather than assume the guardrail was applied.

The contract is a **setting**, one per stage: `answer_output_contract` and
`answer_quick_output_contract`, stored in Postgres with the rest of `LlmSettings` and edited from
the settings page like any other. The defaults — the text this repository ships, and the one every
measurement in `contracts.py` and `config.py` was taken against — are `OUTPUT_CONTRACT` and
`QUICK_OUTPUT_CONTRACT` in `src/contracts.py`, where the reasoning behind each line of them
lives; read that before editing one, because most of the text is load-bearing and some of it is
the opposite of what it looks like.

It is composed per ask rather than frozen into an engine, so an edit applies to the next keypress
of a meeting already running, with no rebuild and no warm connection pool thrown away. A blank
contract appends nothing and leaves the client's prompt as the whole system prompt — which is how
you measure what the contract is buying, and otherwise not a thing to run an interview on.

**Prompt sets.** On the Pro and Max plans a user can keep their own pair of contracts, several of
them, each under a tag name (`prompt_sets`: `tag`, `answer_contract`, `quick_contract`), and start
a session with one by naming it in the stream hello as `prompt_set_id`. That session's asks are
then composed with the set's `answer_contract` in place of `answer_output_contract` and its
`quick_contract` in place of `answer_quick_output_contract` (`Session._answer_contract` and
`_quick_contract`); the brief, and a screen ask's `screen_answer_output_contract`, stay the
server's. The set is read once, when the session connects, so an edit applies from the next
session. A set is ignored, never refused, when the account is on Free, the set is not the
account's, or the store cannot be read: the session falls back to the server's contracts, which
is what a Free account always gets. `GET /v1/prompt-sets/defaults` returns the server's two
contracts as they are in force, which is what the desktop client starts a new set from. A quick
contract that drops the `COMPLETE`/`MORE` verdict line simply never ends an ask early, the same
as an operator's edit would. A downgraded account keeps its sets but cannot read or use them
until it is upgraded again. The server's prompt settings themselves (the brief and every
contract) are left out of `GET /v1/config/llm` for anyone but an admin.

A prompt is guidance, not a guarantee, so the client never trusts it: answer text reaches the
terminal through `rich.text.Text`, never as a markup string. Otherwise `console.print` reads
square brackets as style tags, which silently deleted `[p90]` from an answer and raised
`MarkupError` on `[/]` — taking the receive loop with it.

Groq, OpenRouter and Gemini all speak the OpenAI chat-completions dialect, so
`OpenAICompatibleAnswerEngine` drives all three and the provider is a base URL plus a model
name. The `answer_base_url` setting overrides the base URL, for an OpenAI-compatible proxy or a
local stand-in during testing.

### Key rotation

A provider takes **several** keys, added one at a time:

```bash
curl -sX POST localhost:8000/v1/config/llm/keys/groq -H "authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' -d '{"key":"gsk_..."}'
```

One key was a single point of failure on the one path a candidate is watching — a free-tier key
has a per-key rate limit, and a 429 is not retryable on the key that just hit it, so the ask
simply failed.

Two mechanisms, and the difference between them is the design (see `keypool.py`):

**Rotation** hands out the keys round-robin, one per ask. It is preventative — spreading asks is
what keeps a per-key limit at a distance — and it is free: every key talks to the same host
through the same connection pool, so rotating never costs a TLS handshake.

**Failover** happens inside a single ask. A 429, a 401/403 or an exhausted quota is the *key's*
fault, so that key is put on a cooldown and the ask is retried on the next one, up to
`answer_key_attempts` keys. This is a separate budget from `answer_retries`, which re-sends to
the *same* key after a transient fault — which is why failover still works for the bridge,
where retries are deliberately 0.

Cooldowns differ by what the failure means: a 429 lifts by itself
(`answer_key_rate_limit_cooldown_s`, 20s, or whatever `Retry-After` asked for), while a rejected
key (300s) or a spent account (900s) needs a human and is logged as a warning. Anything that is *not* the key's fault — a 5xx, a wrong model name,
a stall — cools nothing, because it would fail identically on every key and cooling one would
throw away a working key for nothing.

Both stages share one pool per provider, so a limit the bridge ran into is one the answer proper
does not walk straight back into. When every key is cooling the pool still hands back the one
whose cooldown expires soonest rather than refusing: a cooldown is a guess built from one failed
request, and spending a request to find out it was wrong beats going silent mid-interview. When
rotation has been tried and still failed, the error says so (`tried 3 of 4 groq keys`), so
nobody goes hunting for the one bad key.

`/healthz` reports `answer_keys` as counts per provider — `{"groq": {"ok": 2, "cooling": 1}}` —
and deliberately no fingerprints: that endpoint takes no credentials, and the list of keys is an
inventory of somebody's provider accounts.

### Two stages, sometimes one

A good answer takes about five seconds to be worth reading, and the candidate has to start
talking within two. So each ask fires **two** requests in parallel: a small, fast *pre-answer*
(`answer_quick_*`, groq by default) and the answer proper. The pre-answer's two or three
sentences are a bridge to start speaking from; the answer streams in underneath it.

Each stage composes its own contract after the *same* brief and client notes —
`answer_quick_output_contract` for the bridge. That contract inverts two of the full answer's
decisions on purpose: it names a length, and it asks for
less than the model would volunteer. A token cap cannot do that job, because the provider cuts
the stream wherever the budget runs out and mid-sentence is unreadable aloud —
`answer_quick_max_tokens` bounds spend, and the prompt is what keeps the bridge short. The
bridge is also forbidden from promising what comes next: whatever it says has been spoken by
the time the full answer exists, so it must not commit the candidate to a shape that answer
never agreed to.

The bridge is also sent **less**: `recent_transcript` trims the client's transcript to
`answer_quick_context_chars` from the end, whole turns at a time. It is answering the last
turn, so every character beyond that is paid for in time to first token — while the answer
proper, which reasons over the interview, still gets all of it.

Each delta is tagged `stage: "quick"` or `stage: "primary"` (absent means `primary`), and the
stages never interleave: the answer's deltas are **held** until the pre-answer stage is
finished, so the candidate reads one region top to bottom instead of watching two answers
race. Holding costs the answer nothing — its request was in flight the whole time — and is
bounded by `answer_quick_total_timeout_s`, which is therefore a display deadline as much as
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
(`Session._bridge_was_enough`), and `answer_quick_can_finish=false` turns it off entirely. An
`answer_quick_output_contract` edited to stop asking for the verdict word turns it off by
accident, in the same safe direction: no verdict line, so the answer proper always runs.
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
- deltas are coalesced on a `answer_delta_flush_ms` window. Providers emit a chunk per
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
`answer_bad_request` naming the setting for the stage that used it — `answer_model` or
`answer_quick_model`.

## Interview Coach

On the Max plan (`COACH_PLANS`), a user can hand the server an interview they had and a prompt
set, and get the set back improved, with evidence that it is better. A run takes a profile, a
transcript labelled `They:` / `You:` and one of the user's prompt sets.

It can also start from one of the user's finished sessions, named as `session_id` in
`POST /runs`:
- With no `transcript`, the server builds one from the session's stored finals, labelled from
  the protocol's source table. Screen captures are left out.
- With no profile, it uses the one the session was started with, as it was then.
- The run keeps the session's id, and both the run and the run list return it, so a session
  can find the runs made from it.
- Someone else's session, or one its owner deleted, is a 404 `unknown_session`. A session
  still going is a 409 `session_live`.

The run then goes through these phases (`coach/runner.py`):

1. **Questions.** The transcript is split into exchanges: the interviewer's question, your
   answer, and the interviewer's next turn as the reaction. The coach marks which `They` turns
   are questions. *Checkpoint:* the user confirms, merges or removes them
   (`confirm_exchanges`).
2. **Overview** of the whole interview.
3. **Grading** each of your answers on a 1–10 rubric of six dimensions: directness, depth,
   specificity, structure, seniority and *credibility* -- whether it sounds recalled from
   memory rather than read from documentation. These are interviews with people, and an
   answer full of exact figures, version numbers and product names makes an interviewer
   suspicious, not impressed; the rubric says so, and the grader has tags for it
   (`over_precise`, `sounds_scripted`, `name_dropping`, `overconfident`). The interviewer's
   reaction is the evidence, doubt included, and quotes are highlighted back onto the
   transcript. *Checkpoint:* the user can override a grade or add a note (`override`), then
   carries on (`review_done`).
4. **Replay.** Each question is replayed through a real headless `Session` under the set
   (`coach/replay.py`): the same stages, models and keys as a live ask. Questions go one at a
   time, in the interview's order: a question is replayed and its answer graded before the
   next one starts. The session's answer is graded the same way, checked for facts the profile does not support, and measured -- words,
   numbers and names per hundred words, decimal percentages, version numbers, sentences too
   long for a breath -- with the counts shown to the grader. Whether the pre-answer was right
   to end the answer (a COMPLETE verdict) is decided from the kind of question, not by the
   grader (`coach/verdict.py`): the pre-answer's rules reserve COMPLETE for small talk and a
   single fact about the candidate, so a COMPLETE on a technical, design, behavioural or
   experience question -- "tell me about yourself" above all -- is a wrong verdict and a too
   short answer whatever the grader makes of those sentences, and they are graded as the whole
   answer. A grader's model likes a polished two-sentence pitch, and left to itself called one
   better than the candidate's real minute on their career. A replay the provider failed is
   retried, then left out; it is never graded as a bad answer. The run's log says when the
   coach's model is of the same family as the answers' (both default to Gemini), since a model
   leans towards its own family's answers. *Checkpoint:* the user picks the questions the first
   round learns from (`new_round` with `selected`, the question numbers; all of them when left
   out).
5. **Rewrite & verify,** one round at a time. The rewriter is shown the patterns across the
   picked questions first -- which problems recur and in which kinds of question, how the
   interviewer reacted, what the replays measured and the limit the gate holds a rewrite's
   answers to (the limit, not the ceiling, and said to be a limit rather than a target: told
   "at most 4" product names with answers at 6, a rewriter capped names to one a response, and
   the vaguer answers that made lost every round) -- then each exchange with its pre-answer
   and full answer apart, since each has its own prompt. It rewrites both contracts from those
   patterns, never from one interview's facts; the questions not picked are held out, never
   shown to the rewriter. Facts the profile lacked become *profile suggestions*, which are
   never applied for you. A rewrite that drops the pre-answer's verdict line, or either
   prompt's rule never to ask the interviewer anything, is refused before it is replayed. So
   is one that puts a number on product names or on the words in a sentence ("at most one
   brand or tool name", "sentences under 15 words") that the set did not already have, and one
   that comes back as a single block without its paragraphs: each happened in a real run, cost
   an hour of replays, and lost. One that comes back with its quotation marks escaped, JSON
   inside JSON, is unescaped first. Each rewrite is replayed against the current set, twice per
   question, and judged blind with the order swapped; the judge is shown each answer's
   measured counts and how this interviewer reacted to the candidate's own answer, as evidence
   of what they probe and doubt. A prompt passes if `coach/gate.py` passes it:
   - it wins at least 60% of decided comparisons;
   - the mean score is up by at least 0.5;
   - no question drops by more than 1.5 in every one of its comparisons: two judge scores of the
     same answer differ by close to a point, so one bad pair out of two is noise, not a drop;
   - the held-out questions (those not picked for the round, if any) do not get worse, within
     0.25 of judge noise;
   - the quick verdict line still parses, and is right about as often as before. Where the
     kind of question decides it (`coach/verdict.py`), the rule overrules the judge: a
     pre-answer that ended the answer on a technical, design, behavioural or experience
     question scores at most 3 and loses the pre-answer comparison to one that went on;
   - no markdown creeps in;
   - no more answers end with a question back to the interviewer than before (the rule's text
     survives a rewrite word for word while the answers drift into asking);
   - the answers have not drifted towards recital: no longer, no more numbers, decimals,
     version numbers or product names, and no more over-long sentences than before, within
     a slack for replay noise (a whole name per hundred words for product names, the noisiest
     count), and never many. The judge is a model and models like the register of
     documentation; this is what stops a rewrite winning by sounding more like one.

   The newest exchanges from this set's earlier runs are re-verified too, so a run cannot undo
   an earlier gain. *Checkpoint* after each round: `new_round` (with its own `selected`; the
   last round's reasons go into it -- what its answers measured against the old ones' too,
   and that measuring lower is not what wins when it lost -- along with every earlier round's
   change and result, so the rewriter does not put the same sentence in and out round after
   round, and a prompt that passed in an earlier round is carried into it as it passed), `edit_round` (the user's text, verified as
   a round of its own), `approve`, or `reject` (finish without changes).
6. **Approve.** `approve` with a `round` applies the prompts that round changed and finishes the
   run. A round with a prompt that did not pass is applied only with `unverified: true`.
   Applying updates the set in place and writes a `prompt_set_versions` row, so the old text
   is one Restore away.

At any time the user can send `note` (steering for the next coach call), `pause`, `resume` and
`cancel`. Commands go over `POST /runs/{id}/commands`. `WS /v1/coach/stream` only sends events:
- the hello is `{token, run_id, after_seq}`;
- the server sends the persisted events after `after_seq`, then live ones;
- the replayed answers stream as live-only events, with a null `seq`.

The run, its exchanges and its rounds are kept in `coach_runs` (exchanges in the `state`
column), and the activity log in `coach_events`. Every step is persisted as it finishes. A run
a restart cut off is marked `interrupted` at startup, and `POST /runs/{id}/resume` carries on
from what was saved.

The coach's own calls (analysis, grading, rewriting, judging) use the server's existing provider
keys and rotation. There is nothing new to configure. Its settings are in `LlmSettings` and on
the dashboard's Settings page under "Interview Coach":

| setting | default | notes |
| --- | --- | --- |
| `coach_provider` | `gemini` | `gemini`, `groq` or `openrouter`; another family than the answers' reduces self-preference in judging, and a run says in its log when they match |
| `coach_model` | empty | empty means `COACH_DEFAULT_MODELS` for the provider; on Gemini that is a Flash model, because Pro models have no free-tier quota |
| `coach_reasoning_effort` | `high` | sent as `reasoning_effort` |
| `coach_timeout_s` | `240` | one coach request, whole |
| `coach_daily_runs` | `5` | per account per 24 hours; 0 is no limit |
| `coach_max_concurrent` | `2` | runs working at once, server-wide; they share the event loop with live sessions |
| `coach_call_gap_s` | `3` | seconds between coach model requests; the coach sends one at a time, server-wide, a replay's pre-answer and answer included |

Gemini serves only some regions. From anywhere else, every request is refused whatever the key
or model, and the error (`answer_region`) names the provider setting to change rather than the
model. That applies to live answers too, which then come from the fallback provider.

A run makes many model calls: a 6-question run that needs three rounds makes well over a
hundred. The coach waits out rate limits (up to 90 s at a time) rather than failing. One limit it
cannot wait out is request size: on Groq's free tier, a replay under the default prompt set is
bigger than the per-minute token limit, so Groq refuses it.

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

**Backups.** `uv run python scripts/mega_db.py` asks whether to back up or import, then for a Mega
account. A backup is a `pg_dump` uploaded to the root of the drive as `Partner` (the previous one
goes to the Rubbish Bin); an import restores `Partner` over `MS_DATABASE_URL` in one transaction,
after saving the current database to `~/meeting-support-backups/`. Stop the server first.

**The server backs the database up by itself** every ten minutes while it runs, once
`MS_MEGA_EMAIL` and `MS_MEGA_PASSWORD` are in `server/.env` (`chmod 600` it). The first backup is
a minute after startup. Each one runs `mega_db.py --backup` in its own process, so pg_dump and
the upload never stall the audio path, and logs one line, or the error, in the server log.
`MS_BACKUP_INTERVAL_S` changes the interval (0 turns it off). The Mega session is reused between
runs, and the Rubbish Bin keeps the newest `MS_MEGA_KEEP` older copies (144, a day) and deletes
the rest. `make backup` runs one now. With two-factor login, run `make backup` by hand once to
type the code; the server then reuses the session it saved.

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
  billed. Storing it is the only way to find out whether `answer_quick_can_finish` is making
  good calls, by reading the bridge next to the essay it replaced.
- **the quick stage's hidden fields** — `verdict`, `clean`, `received_chars` — and
  `first_token_at` on both stages, which turns every hand-measured latency claim in `config.py`
  into a query.

Two more came out of a real interview where the answer provider was slow and then failing, and
the client was losing audio, with nothing on record to say either:

- **every failure in the provider's own words** — `answer_stages.error_message`, next to
  `error_code` — and a `fallback` stage whenever the fallback answer was started
  (`answer_fallback_*`; `fallback_why` says whether the answer was slow, failed or said
  nothing). The answer's own row stays on record as the one that lost.
- **how much audio arrived** — `connections.audio`, per source: seconds received against wall
  time, gaps in the sample index, and a ratio per 30-second window. A `received_ratio` well
  under 1 means words never reached the transcriber. The server also logs each slow window.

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

### Whose meeting it is

The hello may carry a bearer token (`Hello.token`, from a login or a signup). When it does, the
account is resolved before the model wait and written to `meetings.user_id` — which is what lets
the desktop client list and delete *its own* sessions. When it does not, everything behaves as it
always has and the meeting belongs to nobody; that is what `client_cli` sends and it stays
supported.

Three details of that, each a decision rather than an implementation:

* **A token the store rejects closes the socket** (`bad_token`, close code 1008) rather than
  downgrading to anonymous. A client that believed it was signed in and silently was not would
  show an empty session list with nothing to explain it, and "sign in again" is something the
  user has to be told. A token the store cannot *check* — no control plane, or an unreachable
  one — is the opposite call and degrades to anonymous with a log line: transcription is entirely
  local, so refusing a live interview over a database hiccup would cost a session for something
  it does not need. Nothing recoverable is lost either way, since an existing meeting keeps the
  owner it was opened with (adoption only fills a NULL).
* **The owner is adopted, never reassigned.** The meeting insert does nothing on a reconnect (the
  primary key is a uuid5 of `client_session_id`), so adoption is a separate
  `UPDATE ... WHERE user_id IS NULL`. A meeting that already has an owner keeps it, so a token
  swapped mid-meeting cannot take an interview off the account that recorded it — and a session
  that started before the user signed in can still become theirs.
* **The column is still nullable, and the meeting key is still `client_session_id` alone.**
  `session_id` is client-chosen and unvalidated, so two clients that pick the same value share a
  meeting and interleave transcripts: one person's interview can appear in another's prompt. The
  server logs a warning when a hello joins a meeting that already has an open connection. This
  is why the key is documented as wanting to become `(user_id, client_session_id)` with
  `user_id NOT NULL` — which cannot happen while unauthenticated streams are accepted, since
  Postgres treats NULLs as distinct in a unique index. A uuid4 minted per session makes the
  collision a non-issue in practice; the migration is the fix if that stops being true.

## Admin API

`MS_DATABASE_URL` is where the answer settings and the provider keys live, and this API is how
they are changed. A change takes effect on the **next ask** — no restart, and no reconnect for a
meeting that is already running; an ask already in flight finishes under the configuration it
started with.

Until a key is stored, the ask key does nothing: `/healthz` reports `"answers": null` and
`"llm_config": "defaults"`, and an ask is refused with `answer_unavailable`. That is the price
of one source of truth, and it is the first thing to set up on a new deployment.

Three steps to turn it on:

```bash
export MS_DATABASE_URL=postgresql://meeting:meeting@127.0.0.1:5432/meeting_support
uv run alembic -c server/alembic.ini upgrade head
uv run python server/src/adduser.py --email you@example.com --name You --role admin
```

Then:

```bash
TOKEN=$(curl -s -X POST localhost:8000/v1/auth/login -H 'content-type: application/json' \
  -d '{"email":"you@example.com","password":"..."}' | jq -r .token)
curl -s localhost:8000/v1/config/llm -H "authorization: Bearer $TOKEN" | jq '.effective, .sources, .keys'
curl -sX PATCH localhost:8000/v1/config/llm -H "authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' -d '{"answer_model":"openai/gpt-oss-20b"}' | jq '.engines, .warnings'
```

**The row stores an override map, not a configuration.** A field absent from it takes the
default in `LlmSettings`, so changing one setting changes one setting, and
`DELETE /v1/config/llm/answer_model` restores exactly the default. That is also why `null` is
never the "unset" marker: it is a real value for `answer_max_tokens`. `GET /v1/config/llm`
reports each field as `db` or `default`.

**Only the answer settings are editable** — every field of `LlmSettings`. Whisper, captions,
VAD, echo, the bind address and the store URLs belong to the environment and are *refused* with
a 422 that says so, rather than accepted and ignored.

**Keys are write-only and addressed by fingerprint.** `GET` returns
`{"fingerprint": "ab12cd34", "ending": "x7Q2a", "state": "rate_limited", "cooling_for_s": 12.4, ...}`
and never a whole key. `ending` is the key's last five characters, so an admin can match it
against the provider's console; it is `null` for a non-admin (any account may read the
configuration) and for a key shorter than 20 characters. There are separate routes to add one, replace the list, or delete the one that
keeps 401ing — a GET-edit-PUT round trip would otherwise store the redaction token as somebody's
API key. Adding a key to a provider whose keys came from the environment keeps those keys in
rotation (the response says the `MS_*` variable is no longer the authority), because silently
dropping a working key mid-interview is the worse surprise by far.
`DELETE .../{fingerprint}/cooldown` puts a cooling key back now, for when the billing is fixed.
Adding a key adds it to the list already in rotation rather than replacing it, so an existing
key is never dropped by a command that reads like "add".

**Keys are stored in plaintext**, in their own column so that exactly one column in the schema
is a credential: one to keep out of a log line, one to deny a reporting role, one to think about
before a dump leaves the building. The database, its backups, `pg_dump` output and any logical
replication stream carry live provider keys, and since the environment is no longer a source
there is no longer an option that avoids that — encrypting the column (a key from the
environment, `cryptography`) is the change to make if it matters.

**Reading needs an account, writing needs `role = 'admin'`.** Tokens are opaque, only their
SHA-256 is stored, and logout revokes. `POST /v1/auth/login` is throttled per (email, peer) and
caps concurrent hashing, because argon2 is 50-100 ms of CPU by design and an unauthenticated
endpoint that burns a core per request is a denial of service against *transcription*, not just
against an account.

**Changes this server did not make are picked up too.** The row is re-read every
`MS_LLM_CONFIG_RELOAD_INTERVAL_S` (60s; 0 turns it off), so a row edited in `psql`, restored
from a backup, or written by a second deployment against the same database takes effect without
a restart — measured at under five seconds with the interval at five. A write through this
server's own API still applies immediately and does not wait for the tick.

An unchanged row costs one indexed `SELECT` and nothing else: no log line, no revision, no
engine rebuilt, and in particular no key pool rebuilt — that last one is what would otherwise
forget which keys are cooling and send the next ask straight back at a rate-limited one. A
*failed* read is not an empty configuration either: a database hiccup leaves the running
configuration alone, because the alternative is answers stopping mid-interview over a dropped
connection. An empty read from a healthy store is honoured, so `DELETE FROM llm_config` works
as an out-of-band reset.

Two limits worth knowing. If Postgres is unreachable or unmigrated at startup the server begins
on the defaults — no keys, so no answers — and the log says exactly that; the reload loop then
recovers it on a later tick, but a store that was *unusable* (`needs_migration`) stays that way
until a restart, because that half is decided once when the pools open. And the throttle and the
key health are per process, which is exact today because the server is always a single worker
(above) and would need revisiting if that ever changed.

### Accounts

`GET|POST /v1/users`, `PATCH|DELETE /v1/users/{id}`. Admin only, **including the reads**, unlike
the configuration API: the list is an inventory of who has access to a server holding provider
keys, and the only thing a non-admin could do with it is pick a target.

`adduser.py` makes the first admin and stays the only way to make one without an account; after
that this API is how accounts are managed.

`POST /v1/auth/signup` is the one account route that is not an admin operation: it is how
somebody installing the desktop client gets an account at all. It creates `role = 'user'`
**waiting for approval** (`users.approved_at` is NULL) and returns no token. Logging in before an
admin approves it is `403 pending_approval`, said only after the password checks out, so a wrong
password still reads exactly like an unknown email. An admin approves it with
`PATCH /v1/users/{id}` `{"approved": true}` (the dashboard's Approve), and `{"approved": false}`
puts an account back to waiting and revokes its tokens. An admin account is always approved:
promoting a waiting account approves it, and withdrawing an admin's approval is a 409. Accounts
made by `POST /v1/users` or `adduser.py` are approved as they are made. With
`MS_SIGNUP_REQUIRES_APPROVAL=false` a sign-up is approved at once and returns a token, so
signing up signs you in. It is unauthenticated and it burns a core, so the
argon2 hash runs behind the same semaphore as a login, for the same denial-of-service reason;
`extra="forbid"` on the body is what makes `{"role": "admin"}` a 422 rather than a field quietly
ignored. `MS_SIGNUP_ENABLED=false` turns it off, answering `403 signup_disabled` and naming this
API as the way accounts are made instead; `/healthz` reports the flag so a client hides the tab
rather than offering one that fails on submit. It reports `last_login_at` and `active_tokens` per
account, so "nobody has ever used this" and "somebody is signed in right now" are different
answers before you delete one.

**Plans.** Every account is on a plan — `free`, `pro` or `max` (`users.plan`) — and starts on
`free`, including every account that existed before plans did. Only an admin changes it, with
`PATCH /v1/users/{id}` `{"plan": ...}` (the dashboard's Edit dialog); changing a plan signs
nobody out. `GET /v1/auth/me` and `GET /v1/users` report it.

Three refusals, each a 409 with its own code, and all three exist to stop one accident — an
operator locking themselves out of the server whose keys they were in the middle of changing:

- `self_delete` — you may not delete the account you are signed in as. Another admin can.
- `last_admin` — the last `role = 'admin'` account may be neither deleted nor demoted. Checked
  over `SELECT ... FOR UPDATE` on the admin rows *inside* the writing transaction, because two
  admins removing each other at the same moment would otherwise both see a second admin and both
  succeed.
- `duplicate_email` — decided by the unique index, not by a prior `SELECT`, which two concurrent
  creates would both pass.

**A password change or a demotion revokes that account's tokens.** Otherwise a demoted admin
stays admin for up to `MS_AUTH_TOKEN_TTL_S` after the row says otherwise, which is not what
anybody clicking "make this a user" means. Changing your own password therefore signs you out.

Deleting an account keeps its meetings (`meetings.user_id` is ON DELETE SET NULL) and keeps the
configuration it last wrote (`llm_config.updated_by` likewise) — removing an operator must not
destroy transcripts.

### Sessions

`GET /v1/sessions`, `GET /v1/sessions/{id}`, `GET /v1/sessions/{id}/transcript`,
`DELETE /v1/sessions/{id}`. **Your own meetings, or everybody's if you are an admin.**

That a transcript is the most sensitive thing this server holds — both sides of somebody's
interview, verbatim, with the text that was suggested to them mid-conversation — is now the
argument *for* letting a `user` account read it: it is their interview, the desktop client exists
to show it back to them, and the delete is how they remove it. What they must not reach is
anybody else's, so every route takes the account and scopes to it:

* the list filters on `user_id`; a non-admin asking for another account's is a 403 rather than
  being quietly handed their own page back;
* a meeting that is not yours is a **404**, not a 403 — the id is a uuid5 of a client-minted
  session id, and confirming that one exists is already more than a stranger should learn;
* the transcript and the delete are scoped **in SQL** (`list_turns`/`delete_meeting` take an
  `owner_id`) rather than checked after a second read: one predicate cannot be forgotten at one
  call site out of four, and there is no window between "whose is this" and "give me it";
* an admin sees the meetings nobody owns, which is every `client_cli` session.

A *session* here is a `Meeting`: one interview across however many WebSockets it took. The list
is newest first and **keyset paginated** — hand back the `next_cursor` from the previous page, so
a meeting starting mid-paging cannot shift the rows and hide one. The transcript is paged by
`turn_no` and ordered by it and nothing else; see the note at the bottom of this file about why
no timestamp will do. Only finals are stored, so what comes back is the record rather than what
was on screen: the caption that mattered at ask time is kept verbatim in that ask's `transcript`.

The detail response carries the connections and the asks with both answer stages, including a
primary with `shown: false` — one that was generated, billed for, and then abandoned because the
pre-answer turned out to be the whole answer. It deliberately omits `role_prompt` and
`system_prompt`: identical across every ask of a meeting, and most of the payload.

Nothing writes a meeting through this API. Meetings are written by the audio path, and an admin
API that could edit a transcript would make the record worth less than no record at all.

**A delete is final.** Postgres CASCADE removes the connections, turns, discards, asks and
stages; the live Redis keys are purged after, best-effort, because the durable record is already
gone and a dead Redis must not turn a completed delete into a 500. Deleting a meeting whose
client is still connected is allowed and not special-cased — refusing would mean an operator
cannot delete the one thing they most urgently might want to, something recorded by accident
while it is still being recorded. The next reconnect simply opens a fresh meeting.

## Dashboard

```bash
npm --prefix dashboard install && npm --prefix dashboard run build
MS_DASHBOARD_DIR=dashboard/dist uv run python server/src/main.py
```

`/` then serves the admin console — sessions, users, settings — from this process, on the same
origin as the API. That is the point of serving it here rather than from a static host: no CORS
middleware, no preflight on every write, no allowed-origins list to keep in step with wherever
the dashboard moved to, and no bearer token travelling cross-site. In development there is
nothing to build: `npm --prefix dashboard run dev` serves it on 5173 and proxies `/v1` here.

Two details in `routes/dashboard.py` are load-bearing. The route is a **catch-all registered
last**, because a single-page app needs every unknown path to return `index.html` or a refresh on
`/sessions/<id>` is a 404 — and paths under `/v1`, `/healthz` and the generated docs are excluded
from that fallback, so a mistyped API call stays a `{code, message}` 404 instead of becoming a
page of HTML with a 200 on it. And `{path:path}` is resolved and checked against the bundle
directory before anything is opened: it happily captures `../`, and this mount is
unauthenticated.

A directory with no `index.html` in it logs one warning naming `MS_DASHBOARD_DIR` and mounts
nothing. The API is unaffected either way.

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
