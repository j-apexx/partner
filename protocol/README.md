# meeting-protocol

Zero-dependency definition of the WebSocket wire protocol shared by the server and the CLI client.

A session is a **single** WebSocket connection carrying **both** audio sources:

- source `0` = microphone, rendered as `You:`
- source `1` = system output / speaker loopback, rendered as `They:`

## Handshake

1. Client sends a `hello` text frame.
2. Server replies `loading` (zero or more times) while the model is still being loaded,
   then exactly one `ready`.
3. Client streams binary audio frames; server pushes `partial` / `final` / `warning` text frames.
4. Client sends `bye` (or just closes).

Binary audio and text control frames interleave freely on the same socket, which is why the
server reads the raw ASGI message rather than `receive_bytes`/`receive_json`.

## Asking for an answer

`ask` carries its own `system_prompt` and its own `transcript`, so the server keeps no
conversation state and an ask is unaffected by a reconnect. It is answered with one
`answer_start`, zero or more `answer_delta` (incremental — append, never replace), and
**exactly one** `answer_end`, on every path including every failure. All four carry the
client's `ask_id`; a second `ask` supersedes the first, so a client must discard messages for
any other id.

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
