# meeting-protocol

Zero-dependency definition of the WebSocket wire protocol shared by the server and its clients:
the Python CLI, which imports this package, and the desktop client, which cannot — it is
TypeScript, and keeps the one copy of the frame header that exists in this repository, in
`client/src/shared/protocol.ts`.

A session is a **single** WebSocket connection carrying **both** audio sources:

- source `0` = microphone, rendered as `You:`
- source `1` = system output / speaker loopback, rendered as `They:`

The `session_id` in the hello names something longer-lived than one connection, though: the
client mints one per process and re-sends it on every reconnect, so a server with a transcript
store treats all of those connections as a single meeting.

The hello may also carry a `token` — a bearer token from `POST /v1/auth/login` or `/signup`.
It is optional, and what it buys is **attribution** rather than access: the meeting is recorded
against that account, so a client can list and delete the sessions that are its user's. A stream
without one is transcribed and recorded exactly as before, owned by nobody. It travels in the
hello rather than a header or a query parameter because the client that has a token is a
browser-grade WebSocket: it cannot set headers, and a token in a URL ends up in access logs. A
token the server **rejects** closes the socket (`bad_token`, 1008) instead of downgrading to
anonymous — a client that thought it was signed in and silently was not would show an empty
session list and nothing to explain it. A token it cannot *check*, because its database is
unreachable, is a different thing and degrades to anonymous: transcription is entirely local and
must not be lost to a store that is down.

## Handshake

1. Client sends a `hello` text frame.
2. Server replies `loading` (zero or more times) while the model is still being loaded,
   then exactly one `ready`.
3. Client streams binary audio frames; server pushes `partial` / `final` / `warning` text frames.
4. Client sends `bye` (or just closes).

Binary audio and text control frames interleave freely on the same socket, which is why the
server reads the raw ASGI message rather than `receive_bytes`/`receive_json`.

## Asking for an answer

`ask` carries its own `system_prompt`. The `transcript` is **optional**: a server with a
transcript store accumulates one itself, against the `session_id` from the hello — which the
client mints once per process and re-sends on every reconnect — and says so in `ready` as
`transcript_owner: "server"`. A client told that can stop sending one; one that keeps sending it
works against every server, and the field is used as a fallback whenever the server has nothing
for that session. If neither end has a transcript the ask is refused, with a `no_transcript`
warning and the usual single `answer_end`.

`ask` may also carry a `question`: what the candidate typed, sent to the model in place of "What
should I say?" (at most 2000 characters). Absent or blank means the ask key was pressed. A typed
question is answered even when there is no transcript yet, since it says what to answer by itself.

Absent `transcript_owner` means `client`, which is what an older server sends. Guessing rather
than reading it is unsafe in both directions: from the outside, "the server kept nothing" and
"the server kept it and will use it" look identical.

It is answered with one
`answer_start`, zero or more `answer_delta` (incremental — append, never replace), and
**exactly one** `answer_end`, on every path including every failure. All four carry the
client's `ask_id`; a second `ask` supersedes the first, so a client must discard messages for
any other id.

One answer, in up to two stages — and sometimes one on purpose. The server fires a small, fast
*pre-answer* alongside the answer proper and tags each delta with a `stage` of `quick` or
`primary`; every `quick` delta precedes every `primary` one, so the two texts read top to
bottom. Absent means `primary`, so a client that ignores the field sees a single-stage answer —
as does one talking to a server with the stage turned off.

There may be no `primary` deltas at all. Some turns need no fuller answer (a greeting, a single
fact), and on those the pre-answer *is* the answer: the answer proper is abandoned before it has
shown anything and `answer_end` carries `quick_only: true` with `reason: "stop"`. Worth
rendering — otherwise a candidate cannot tell whether to keep waiting. `reason` describes the
answer proper when there was one; a pre-answer that fails is invisible by design, and one that
succeeds can be the only thing there.

## Binary audio frame

8-byte little-endian header followed by raw PCM:

| offset | type     | field          |
| ------ | -------- | -------------- |
| 0      | uint8    | version (= 1)  |
| 1      | uint8    | source         |
| 2      | uint16   | reserved (= 0) |
| 4      | uint32   | sample_index   |
| 8      | int16[]  | PCM, mono, 16 kHz, little-endian |

`sample_index` is the index of the first sample in the payload, counted per source from the
start of that source. It gives the server free gap/duplicate detection and makes utterance
timestamps unambiguous (`sample_index / 16000` seconds). The 8-byte header keeps the payload
2-byte aligned so it can be read with `np.frombuffer(buf, "<i2", offset=8)`.
