# meeting-support

A meeting assistant that runs on your own machines. It transcribes **both sides** of a meeting
live — your microphone and the audio coming out of your speakers — and can suggest what to say
when you ask it to.

```
$ uv run python client_cli/src/main.py
[capturing mic: Headset Microphone]
[capturing loopback: Headphones]
[connected: small on cpu (int8), language=en]
press '?' to ask what you should say
They: so the migration is scheduled for next Tuesday
You: can we push that to Thursday
They: that works, I'll update the ticket
```

The client runs on your Windows laptop and captures audio. The server transcribes it
locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper): **audio never leaves
your machines.**

Transcription is entirely local. [Interview support](#interview-support) is not: when you press
the ask key, the transcript *text* is sent to a hosted language model. It is off unless you
configure an API key, and the status line says `answers=off` when it has none.

There are two clients. The command line above is the one to develop against; the one to actually
interview with is a desktop app — sign in, write who you are, press start, and read the answers
off a panel that stays on top of your meeting. See [the desktop client](#the-desktop-client).

## Layout

This is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) of three
Python projects, plus two npm projects — the dashboard and the desktop client, which are separate
because they are a separate language:

```
meeting-support/
├── pyproject.toml          workspace + shared ruff config
├── protocol/               the one installed package
│   ├── pyproject.toml
│   ├── meeting_protocol/   frames.py, messages.py
│   └── tests/
├── server/
│   ├── pyproject.toml      dependencies only
│   ├── alembic.ini         migrations; run from the repo root, see server/README.md
│   ├── migrations/         env.py + versions/
│   ├── src/                app.py, config.py, session.py, segmenter.py, store/, ...
│   └── tests/
├── client_cli/
│   ├── pyproject.toml      dependencies only
│   ├── src/                cli.py, stream.py, render.py, audio/
│   └── tests/
├── dashboard/              the admin console: React + TypeScript, built by Vite
│   ├── package.json
│   └── src/                pages/ (sign-in, sessions, users, settings), api/, auth/
└── client/                 the desktop client: Electron + React + TypeScript
    ├── package.json
    ├── scripts/            wire-test.mjs -- a real session, with no window
    └── src/                shared/ (protocol, transcript), main/, preload/, renderer/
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
copied is what stops the wire format from drifting between the two. The desktop client cannot
import it — it is TypeScript — so `client/src/shared/protocol.ts` is the one copy of the frame
header in this repository, and its test pins the same bytes `protocol/tests/test_frames.py`
does, so a change to the header breaks two suites rather than one client at runtime.

## Quick start

```bash
uv sync --all-packages

# one-off: the streaming caption model (134 MB). Without it the server still runs,
# and logs that captions are off.
uv run python server/src/fetch_models.py

# terminal 1 -- the server (first run also downloads ~480 MB of whisper weights)
uv run python server/src/main.py --port 8000

# terminal 2 -- the client
uv run python client_cli/src/main.py --server ws://127.0.0.1:8000/v1/stream
```

`GET /healthz` returns 503 until the model has finished loading, so you can wait for a usable
server rather than guessing.

## The desktop client

```bash
make run-client      # Electron + React, needs Node >= 20.19
```

Three screens. **Sign in or sign up** against the server URL you type there. A sign-in lasts
until the app quits, and the next launch asks again, unless you tick **Remember me**. The **dashboard**
lists your past sessions (open one to see the profile it was started with and its transcript),
holds your **profiles** — saved prompts saying who you are and what role you are going for, which
is a constant you edit in `config.py` on the CLI — and has one button: start a session with the
selected profile. On the **Pro and Max plans** it also has a **prompt set** picker above the
profiles: your own versions of the server's two answer prompts (full answer and quick answer),
several of them under tag names, created from the server's and edited there. The session is
answered under the set you pick, or the server's prompts if you pick "Server prompts". On the
**Free plan** there is no picker, the server's prompts are always used, and their text is not
shown to you. On the **Max plan** the dashboard also has the **Interview Coach**. You give it a
profile, an interview transcript (pasted, imported from a .txt, .md, .vtt, .srt, .docx or .pdf,
or taken from a recorded session) and a prompt set. A finished session's page has **Coach this
interview**, which starts a run already filled in with that session's transcript and the profile
it was started with. Once you have coached a session, its page also links to that run. If the transcript's speakers are not
labelled `They:` / `You:`, you map them. The run then shows live, beside the transcript:
- it finds the questions, which you confirm;
- it grades each of your answers from the interviewer's reaction, highlighting what drove each
  grade;
- it replays the interview through your prompt set and grades what the session would have said;
- it rewrites the set and verifies the rewrite on fresh replays, judged blind and measured for
  how they sound: an answer that reads like documentation -- exact figures, version numbers, a
  product name in every sentence -- makes an interviewer suspicious rather than impressed, so a
  rewrite cannot pass by sounding more like one.

You can steer it with notes, pause or cancel it, and approve or reject the result. Applying
keeps the old version, and the prompt set editor's **History** restores it. See
[server/README.md](server/README.md#interview-coach) for how it is verified. The gear in the
title bar opens **Settings**: a Profile tab to change your
name and password, a Plan tab showing your plan (read only; an administrator sets it), and a
Hotkeys tab to change every session hotkey (your name in the title bar
opens the Profile tab directly). Pressing Start closes
every other window and leaves the **session overlay**: a small frameless panel, always on top,
parked in the corner of the screen next to your meeting.

The overlay shows the answers and nothing else. No transcript, which is the deliberate
subtraction: the transcript is for the model, reading it costs the attention that is supposed to
be on the other person, and it scrolls the answer you are reading aloud off the screen. Asking
is a **global** shortcut (`Ctrl+Space`), because during the interview the focused
window is Teams, not this app. `Ctrl+Shift+Space`, or the viewfinder button in the toolbar,
asks **from the screen** instead (see "What is on screen" below). `Ctrl+Alt+Space`, or the
camera button, **captures** the screen into a queue for the next screen ask without asking
anything; the camera shows how many are waiting. Those are the defaults; Settings › Hotkeys
changes them, and also sets keys for larger and smaller text
(`Ctrl+Alt+=` / `Ctrl+Alt+-`), the live caption window (`Ctrl+Alt+C`), the chat window of a shared session
(`Ctrl+Alt+T`), collapsing the
overlay (`Ctrl+Alt+M`) and hiding the windows from screen sharing (`Ctrl+Alt+H`). All of them are global while a session runs.

A session needs an account, and that is new: `POST /v1/auth/signup` creates a `user` account —
on by default, and off when an operator sets `MS_SIGNUP_ENABLED=false`, which the client reads
off `/healthz` and hides the tab for. A new account **waits for an admin's approval** before it
can sign in: the dashboard's Users page lists it as waiting, with Approve and Reject (Reject
deletes it). `MS_SIGNUP_REQUIRES_APPROVAL=false` lets sign-ups sign in straight away. Accounts an
admin creates, and every account that existed before approval did, are approved. Every account
is on a **plan** — free, pro or max — and starts on free; an admin changes it in the dashboard's
Users page. A signed-in client puts its token in the stream hello, so
**the meeting is recorded against that account** and the client can list and delete its own
sessions. A delete from the client hides the session from its owner; the dashboard still shows
it, marked "deleted by user", until an admin deletes it. A stream with no token is recorded exactly as before, owned by nobody — which is what
`client_cli` does and will keep doing.

**A session can be shared.** The session toolbar's link button copies the session's ID; anyone
signed in can press **Join session** on their dashboard, paste it, and get the same session
window, without audio of their own. They see your captions and answers live, the ones from
before they joined included, and what they press -- ask, answer from the screen, capture, larger
or smaller text, hide from screen sharing -- is done by your window as if you had pressed it, so the answer comes from your
transcript and your screen and shows on both. While anyone is joined, a people icon in your
toolbar counts them. The speech bubble opens a **chat window** between you and everyone
joined (Enter sends, Shift+Enter starts a new line), hidden from screen sharing along with the others; a message that arrives while it is
closed counts on the bubble and shows briefly at the top of the session window. The server relays (`/v1/join`, `server/src/rooms.py`) and keeps nothing of
it once you end the session.

To hand it to somebody, `make package-client` builds **one portable `.exe`** (~95 MB,
`client/dist/`): a self-extracting Windows binary with no installer, no UAC prompt and nothing
to uninstall — copy it to a USB stick and run it. It cross-builds from Linux or macOS; signing
it needs Windows, and the script says so, because an unsigned exe gets a SmartScreen warning.

See [client/README.md](client/README.md) for the audio path per platform (meeting audio needs
Windows), the WAV-replay dev mode, `make test-wire`, which drives a whole session with no window
at all, and what the portable build does and does not leave behind.

## The dashboard

Everything below that is configured over HTTP — accounts, the answer settings, the provider keys
— and everything the server records can be read and deleted from a browser instead of with
`curl`:

```bash
make run-server      # the API on :8000 and the dashboard on :5173, together; Ctrl-C stops both
make serve           # or: build it and serve it from the API's own origin, one process
```

`make help` lists the rest. The long way round, if you would rather not use make:

```bash
npm --prefix dashboard install
npm --prefix dashboard run build
MS_DASHBOARD_DIR=dashboard/dist uv run python server/src/main.py   # then open http://127.0.0.1:8000
```

One wrinkle worth knowing either way: `Settings(env_file=".env")` resolves against the working
directory, so a server started from the repository root does not read `server/.env` and comes up
with no database — no accounts, no sign-in. Every make target passes `--env-file server/.env`
when it exists, which is why `make run-server` needs no exports.

Three pages: **sessions** (every recorded meeting, its transcript and what was suggested during
it, and a delete), **users** (create, edit, remove the accounts that may log in), and
**settings** (the answer configuration, the two output contracts and the keys, applied to the
next ask — mid-meeting, with no restart and no reconnect). Only an
`admin` account can sign in; it needs `MS_DATABASE_URL`, and the first admin is still made with
`adduser.py`. See [dashboard/README.md](dashboard/README.md).

An admin sees every meeting here, including the ones nobody owns. A `user` account — what the
desktop client signs up as — sees its own and no others, through the same
`GET /v1/sessions`: somebody else's meeting is a 404 and their transcript an empty page, scoped
in SQL rather than checked afterwards. That a transcript is the most sensitive thing this server
holds is the argument *for* letting its owner read and delete it, and against letting anybody
else.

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

The desktop client has the same thing — a file picker under the profiles in `npm run dev`,
replaying through the real capture pipeline — and `make test-wire` drives a whole session,
answer included, with no window at all. See [client/README.md](client/README.md).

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

* a **caption pass** — a streaming Zipformer transducer that emits words *as they are spoken*,
  measured at 0.24 s median;
* a **final pass** — faster-whisper transcribes each completed utterance and replaces the
  caption with a more accurate version.

Utterances are cut by [webrtcvad] after 600 ms of silence, which is also where caption lines
break, so a caption and the final that replaces it always describe the same span. A long
monologue is cut at the next short pause past 4.5 s, and hard-cut at 7 s, so output never
stalls behind someone who does not stop talking.

[webrtcvad]: https://github.com/wiseman/py-webrtcvad

### Latency, measured

All numbers from this repo on an 8-vCPU AVX2 box with no GPU, streaming a recording in real
time and comparing each message's arrival against its position in the audio timeline.

| | time to first text | new text every |
| - | - | - |
| captions (streaming) | **0.24 s median, 0.28 s p90** | **160 ms** |
| finals (`small`) | 4.0–4.8 s after the speaker stops | per utterance |

Captions are genuinely incremental — words appear one at a time, with correct casing and
punctuation, and settled text is never rewritten (verified: zero committed-prefix violations
across a run).

**Why not whisper for the captions.** Whisper is an offline encoder-decoder that pads every
inference to a 30-second window, so cost barely depends on how much new audio arrived:

| audio in | `small` | `tiny` |
| -------- | ------- | ------ |
| 2 s      | 3.73 s  | 0.55 s |
| 10 s     | 4.24 s  | 0.57 s |

That flatness puts a ~0.5 s floor under any whisper-based caption pass, and makes each update
redo O(utterance) work rather than O(new audio). An earlier version of this project did exactly
that — `tiny` re-transcribing the live utterance once a second — and it produced text in ~1 s
clumps at ~0.5 s latency. A streaming transducer keeps per-source encoder state and emits
tokens as frames arrive, which is what Teams and Meet do. It is also *cheaper*: same workload,
two sources, 24 s of audio:

| caption engine | server CPU | RSS | caption updates |
| -------------- | ---------- | --- | --------------- |
| `streaming`    | 48.4 s     | 822 MB | 100 |
| `whisper`      | 74.1 s     | 748 MB | 22 |
| `off`          | 21.4 s     | 548 MB | 0 |

So streaming captions cost about half what the whisper pass did while delivering ~4.5x more
updates at a third of the latency, in exchange for ~75 MB more RSS.

Other consequences of the flat-cost table, which still apply to the final pass:

- Beam size defaults to 1 and the temperature fallback ladder is disabled. Whisper's default
  ladder re-decodes a difficult clip up to six times, the worst tail-latency risk in the system.
- `MS_CAPTION_ENGINE=off` drops to finals only on a weak host; `whisper` is the fallback when
  the streaming model is not downloaded.

Measure your own host before trusting the whisper defaults — `int8` is only the fastest choice
on some CPUs:

```bash
uv run python server/src/bench.py --audio meeting.wav
```

On this machine `int8` and `int8_float32` tied and `float32` was 35 % slower, but a CPU without
VNNI can invert that.

### If captions still feel late

Everything above is server-side. The remaining budget is the network: the client reports the
WebSocket round-trip with `-v`, and against a server in another region RTT alone can exceed the
entire transcription latency. Check that number before tuning anything else.

## Interview support

Press `?` during a session and the server answers the question you were just asked, streaming
the text back as it is written — in two stages, because a good answer takes about five seconds
and you have about two.

```
They: so how would you lay out VPCs across three regions?
-- pre-answer --
Hub-and-spoke, with a transit gateway per region — the interesting part is egress.
-- primary answer --
I'd go hub-and-spoke, with a transit gateway in each region.
Each environment gets its own VPC on a non-overlapping slash sixteen.
All egress goes through one shared inspection VPC, so there's a single set of firewall rules.
For cross-region I'd peer the transit gateways rather than the VPCs, which keeps it to one hop.
You: I'd go hub-and-spoke, with a transit gateway in each region
```

Each stage is labelled above its first words, so a glance says which one you are reading. The
first block is the *pre-answer*: two or three sentences from a small fast model, on screen in
about a second, enough to start talking on. The primary answer appears underneath it a few
seconds later and you read straight on. It is dimmer on screen, and it is scaffolding — it
never tries to be complete, it never promises something the full answer might not deliver, and
it deliberately lands *unfinished*, so the interviewer hears someone mid-thought rather than
someone who has just given a two-sentence answer.

Some questions do not need a full answer at all, and the fast model decides that too:

```
They: and where are you based?
-- pre-answer --
I'm in Berlin, so I overlap with UK hours almost completely.
-- that's the whole answer --
```

The bar is deliberately high — small talk, courtesies, and single facts about you. Anything
about how something works or how you would do it gets the full answer, however simple it looks,
because being left with two sentences and nothing behind them is far worse than a few lines of
screen you can ignore. `answer_quick_can_finish: false` always runs both stages, and
`answer_quick_provider: "off"` turns the whole pre-answer off and gives you one answer, as
before — both through the config API below.

Plain speakable sentences, one per line — no headings, tables or emoji, because you are
reading this out loud with somebody waiting. The desktop app renders markdown, so a name may
come in backticks and a key word in bold, and when you are asked to write or fix code the full
answer gives the code itself in a fenced block, with a Copy button on it. The pre-answer stays
plain. That is set by the output contracts server-side; see below.

What it sends, each time you press the key — two requests, in parallel:

- The server's **brief** (`answer_brief`), first: what every answer is for and how to read the
  transcript, the same for every interview.
- `SYSTEM_PROMPT` from `client_cli/src/config.py` — what is particular to this interview: the
  role, and the job description or your background if you add them. **Edit this before your
  interview.** Both requests get it, unchanged.
- One of the server's two **output contracts**, appended after it: `answer_output_contract` for
  the full answer, `answer_quick_output_contract` for the pre-answer. Same formatting rules,
  opposite instructions about length. Both are settings you can edit on the settings page; the
  defaults, and the reasoning behind every line of them, are in `server/src/contracts.py`.
  (A Pro or Max account in the desktop client can replace both with a prompt set of its own.)
- The transcript so far, speaker-labelled, oldest turns dropped past `ASK_CONTEXT_CHARS`. The
  full answer gets all of it; the pre-answer gets only the last `answer_quick_context_chars`
  of it, since it is answering the last turn and every extra character costs it time.

The prompt is split that way on purpose. *What* to say depends on the role, which only you
know, so it lives in the client. *How it is shaped* depends on the medium — text read aloud
off a terminal — which the server owns, so a client prompt cannot ask for a table of emoji and
get one. The contract is appended last, so it wins any disagreement. Owned by the server does
not mean fixed, though: it is a stored setting, so an operator can rewrite either contract and
the next keypress gets the new one.

The transcript is accumulated **by the client**, not the server. That is what lets it survive a
reconnect: the server builds a fresh session per socket, so holding the interview there would
wipe your context at the worst possible moment.

The transcript includes the caption that is still being spoken, marked `(still speaking)`. This
is the point of the feature rather than a detail: an accurate `final` lands ~4s after someone
stops talking (VAD hangover, then whisper), and you press the key well inside that window — so
at ask time the question usually exists *only* as a live caption. Without it you would get a
good answer to the previous question.

### What is on screen

A **screen ask** — `Ctrl+Shift+Space` or the viewfinder button, with or without a typed
question — sends a **screenshot** with the ask. An ordinary ask sends none. A vision model (`screen_provider` / `screen_model`, Gemini Flash by default)
copies out what on screen matters for the interview: the problem statement, code, error
messages, a shared slide or diagram. The full answer is then written from that text and the
transcript together. Everything else on the screen is ignored, and the image itself is never
stored. The copied text is recorded with the ask and shown on the session page.

A screen ask's full answer is written by its own engine: `screen_answer_provider` /
`screen_answer_model` (Groq `openai/gpt-oss-120b` by default), capped at
`screen_answer_max_tokens` (1000) with `screen_answer_reasoning_effort` "low". It gets the
brief, your profile notes, the transcript and the screen reading, but its own rules instead of
the full answer's: `screen_answer_output_contract`, adapted from the pre-answer's. That means
four to six spoken sentences, with a code block when code is asked for, and no COMPLETE/MORE
word. If it is slow or fails, the normal answer engine is its fallback, under the same rules.
`screen_answer_provider: "off"` writes screen asks with the normal answer engine, still under
the screen-answer rules.

The pre-answer never sees the screenshot and never waits for it. The ask goes out first and the
screenshot follows as its own message, so only the full answer waits for it. That wait is mostly
hidden, because the full answer is held behind the pre-answer anyway. If no screenshot arrives
within `screen_wait_s`, or the vision model fails, takes longer than `screen_timeout_s` or
finds nothing relevant, the full answer goes ahead from the transcript alone. A screen ask is
then told, next to the question, that nothing was read, so it does not describe a screen it
never saw.

The vision model is told what the screen is for. It gets the interviewer's latest lines (up to
`screen_interviewer_chars`, 600 by default; 0 sends none) and any question you typed with the
ask. It then copies what those are about, even when that is not interview material, such as a
web page. Setting `screen_context_chars` above 0 sends the last few turns of both sides instead
of the interviewer's lines alone.

Each complete reading is also kept **in the transcript**, at the point in the conversation where
it was taken, between `[My screen at this point:]` and `[End of screen]`. Every later answer
then has the screen's history alongside what was said: the problem as first shown, and code you
have since changed. That includes the pre-answer, which can build on the latest reading but
still never sees the screen as it is right now. A reading that says nearly the same as the one
before it is kept once, and one cut off by `screen_timeout_s` is not kept at all. The readings
are stored with the transcript (Redis, then Postgres), so they survive a reconnect. They are for
the answer models only: the session's transcript in the app and on the dashboard shows what was
said, not the screen.
`screen_in_transcript: false` turns this off. It needs the live transcript store (`MS_REDIS_URL`).

**Several screenshots at once.** For something too big for one screen — a diagram you scroll
through part by part, a problem across pages, the files of a project — press `Ctrl+Alt+Space`
(or the camera button) on each part. Each press takes a screenshot and keeps it in the session
window, up to 8; the camera's badge counts them and the × beside it clears them. Nothing is
sent yet. The next screen ask sends all of them, in the order taken, in place of a fresh
screenshot, and the queue empties. The vision model reads them in one request: it joins a
diagram, table or file that runs across screenshots, leaves out what they repeat, and labels
each part with the screenshots it came from. The answer is told the reading spans several
screenshots, so it answers about the whole thing rather than the last one, with one code block
per file when several files need code. The ask says how many are coming (`screen_count`), and
each screenshot past the first adds half again to `screen_wait_s` and `screen_timeout_s` and a
whole `screen_max_tokens` to the reading's cap (up to 8192). Groq's vision models take at most
5 images per request, so keep to 5 if `screen_provider` is `groq`.

This needs a Gemini key (`POST /v1/config/llm/keys/gemini`), or `screen_provider` pointed at
another provider with a vision model. `screen_provider: "off"` stops the client taking
screenshots at all. On Windows 10 2004+ and macOS the client's own windows are left out of the
screenshot, so the overlay never covers the screen it is about. They are hidden from capture
only for the instant the screenshot is taken. The rest of the time a screen share or recording
shows them like any other window, unless you turn on the monitor button in the session
toolbar. That keeps the session, caption and chat windows out of screen shares and recordings, and on
Windows off the taskbar, until you turn it off again; the main window is always shown. The setting is remembered for the next
session.

### Configuring it

The key lives on the server, not in the client — and in the server's **database**, not in a
`.env` file. Answers need Postgres:

```bash
export MS_DATABASE_URL=postgresql://meeting:meeting@127.0.0.1:5432/meeting_support
uv run alembic -c server/alembic.ini upgrade head
uv run python server/src/adduser.py --email you@example.com --name You --role admin
uv run python server/src/main.py
```

Then log in once and store a key and a provider:

```bash
TOKEN=$(curl -s -X POST localhost:8000/v1/auth/login -H 'content-type: application/json' \
  -d '{"email":"you@example.com","password":"..."}' | jq -r .token)

curl -sX POST localhost:8000/v1/config/llm/keys/groq -H "authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' -d '{"key":"gsk_..."}'

curl -sX PATCH localhost:8000/v1/config/llm -H "authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' -d '{"answer_provider":"groq"}'
```

That is the whole setup, and it is the last time a restart is involved: every answer setting —
provider, model, timeouts, the pre-answer stage, the token caps, both output contracts — is
changed the same way and takes effect on your **next keypress**, mid-meeting, with no reconnect. The server also re-reads
the row once a minute, so editing it in `psql` works just as well as the API.

`GET /v1/config/llm` lists every setting, whether its value is yours or the default, and the
health of each key. `curl localhost:8000/healthz` is the unauthenticated version: `answers`,
`answers_quick`, `answers_fallback`, `answers_screen` and how many keys are in rotation. The
full answer defaults to Gemini `gemini-3.5-flash-lite` at reasoning effort "low" (at "medium"
it spent 24–29s thinking before its first word in a real interview); the pre-answer stays on
Groq `openai/gpt-oss-20b`, the fastest to a first token. All three providers speak the OpenAI
chat-completions dialect, so switching is one `PATCH`.

A slow or failing provider does not cost you the answer. When the answer has no text after
`answer_fallback_after_s` (6s), fails, or ends with nothing, a second request goes to
`answer_fallback_provider` (Groq `openai/gpt-oss-120b` at reasoning effort "low" by default;
`off` disables it), and whichever starts speaking
first is the one you see. Once an answer is on screen it is never switched.

> `MS_GROQ_API_KEY` and friends used to work and no longer do. The server logs a warning naming
> any it finds at startup. The reason for the move: a model id retired mid-interview, or a key
> that has hit its rate limit, is something you need to fix *now* — not after a restart.

> Hosted model ids get retired on short notice. A dead one comes back as
> `model ... not available -- check answer_model`; `PATCH {"answer_model": "..."}` with a
> current id from your provider's model list.

**Several keys per provider are rotated over.** One per ask, and a key that comes back rate
limited, rejected or out of quota is set aside for a while and the ask retried on the next one
— inside the same keypress, so what the candidate sees is an answer rather than an error. A
free-tier key has a per-key rate limit and a 429 cannot be retried on the key that just hit it,
which used to mean one failed ask at the worst possible moment.

The two stages are configured independently and need no extra key — a slow, strong model for
the answer and a fast one for the bridge is the point of the split, and each uses the stored
keys of whichever provider it names. See `server/README.md` for the full API, the key health
it reports, and the plaintext-key trade-off.

Other knobs: `--ask-key KEY` rebinds it, `--ask-key none` disables it, and `--ask-after
SECONDS` fires one ask on a timer so the feature can be exercised in the WAV-replay workflow
above, which has no terminal to read a keypress from.

## Use headphones

On laptop speakers your microphone also hears the other participants, so the same sentence is
transcribed twice — once as `They:` and once as `You:`. The server detects and suppresses most
of it (a mic line is dropped when it overlaps known speaker speech *and* its words match a
nearby `They:` line) and warns you once. Headphones are the real fix.

## Development

`make help` lists every target — `run-server`, `serve`, `migrate`, `adduser`, `test`, `lint`.
Each one is a command from this file or `server/README.md`, so nothing below is hidden by it.

```bash
uv run ruff check .
uv run ruff format .

# One project at a time: both apps have a src/ on sys.path, and `main.py` and `config.py`
# exist in each, so a single combined run would import the wrong one.
uv run --directory protocol   pytest
uv run --directory server     pytest
uv run --directory client_cli pytest

# The store and admin-API tests that need real servers, skipped unless these are set.
# `make test` sets them itself when server/.env points at a Postgres and Redis on this machine:
# database <name>_test (created if missing; the tests truncate it) and Redis db 15.
export MS_TEST_DATABASE_URL=postgresql://meeting:meeting@127.0.0.1:5432/meeting_support_test
export MS_TEST_REDIS_URL=redis://127.0.0.1:6379/15
uv run --directory server pytest tests/test_store_integration.py

# The dashboard
npm --prefix dashboard run typecheck
npm --prefix dashboard run build

# The desktop client (Node >= 20.19)
npm --prefix client run typecheck
npm --prefix client run test              # vitest, over client/src/shared
npm --prefix client run package:portable  # one portable .exe for Windows
```

The test suite injects a fake transcriber, so everything except the Windows capture backends is
covered without downloading a model. See `server/README.md` for configuration and
`client_cli/README.md` for the capture backends.
