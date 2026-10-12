/**
 * The whole session path, with no window: sign up, stream a WAV, ask, read the answer back.
 *
 * `npm test` covers the pure modules and `tsc` covers the types; neither can tell you that a
 * real server accepted the hello, recognised the frame header, transcribed the audio and
 * attributed the meeting to the account that streamed it. This can, and it needs no display --
 * which matters because the GUI cannot run on a headless box, and this is the part that would
 * be silently broken by a one-byte mistake in `encodeAudioFrame`.
 *
 * It uses the client's own `src/shared/protocol.ts`, so the bytes under test are the bytes the
 * app sends.
 *
 *   node scripts/wire-test.mjs --server http://127.0.0.1:8000 --wav they.wav
 *
 * The WAV must be 16-bit PCM mono at 16 kHz -- this script is not the app and does no
 * resampling; `client_cli`'s fixtures are already in that form. With no `--wav` it skips the
 * audio and only checks the handshake, the attribution and the ask.
 *
 * Exits non-zero with what was expected and what arrived instead.
 */

import { readFile } from 'node:fs/promises'
import { parseArgs } from 'node:util'

import { SAMPLE_RATE, encodeAudioFrame } from '../src/shared/protocol.ts'

const { values } = parseArgs({
  options: {
    server: { type: 'string', default: 'http://127.0.0.1:8000' },
    wav: { type: 'string' },
    /** Seconds to wait for the answer. Two provider calls, so this is not quick. */
    timeout: { type: 'string', default: '45' },
  },
})

const SERVER = values.server.replace(/\/+$/, '')
const TIMEOUT_MS = Number(values.timeout) * 1000
const PASSWORD = 'wire-test-password'

const log = (...parts) => console.log('·', ...parts)
const fail = (why) => {
  console.error(`\n✗ ${why}`)
  process.exit(1)
}

async function json(path, options = {}) {
  const response = await fetch(`${SERVER}${path}`, {
    ...options,
    headers: { 'content-type': 'application/json', ...(options.headers ?? {}) },
    body: options.body ? JSON.stringify(options.body) : undefined,
  })
  const text = await response.text()
  if (!response.ok) fail(`${options.method ?? 'GET'} ${path} -> ${response.status} ${text}`)
  return text ? JSON.parse(text) : null
}

/** 16-bit PCM mono WAV -> Int16Array. Enough of a parser to find `data`; see the note above. */
function pcmOf(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  if (view.getUint32(0, false) !== 0x52494646) fail('not a RIFF file')
  let offset = 12
  let format
  while (offset + 8 <= view.byteLength) {
    const id = String.fromCharCode(...new Uint8Array(bytes.buffer, bytes.byteOffset + offset, 4))
    const size = view.getUint32(offset + 4, true)
    const body = offset + 8
    if (id === 'fmt ') {
      format = { channels: view.getUint16(body + 2, true), rate: view.getUint32(body + 4, true), bits: view.getUint16(body + 14, true) }
    } else if (id === 'data') {
      if (!format) fail('a data chunk before fmt')
      if (format.bits !== 16 || format.channels !== 1 || format.rate !== SAMPLE_RATE) {
        fail(`the WAV must be 16-bit mono ${SAMPLE_RATE} Hz, got ${format.bits}-bit ${format.channels}ch ${format.rate} Hz`)
      }
      return new Int16Array(bytes.buffer.slice(bytes.byteOffset + body, bytes.byteOffset + body + size))
    }
    offset = body + size + (size % 2)
  }
  return fail('no data chunk')
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

async function main() {
  const health = await json('/healthz')
  log(`server: ${health.model}, answers=${health.answers ?? 'off'}, signup=${health.signup}`)

  // 1. Sign up. A fresh address per run, so this is repeatable against one database.
  const email = `wire-test-${Date.now()}@example.com`
  const signup = await json('/v1/auth/signup', {
    method: 'POST',
    body: { email, name: 'Wire Test', password: PASSWORD },
  })
  if (signup.user.role !== 'user') fail(`signup made a ${signup.user.role}, not a user`)
  log(`signed up ${email} and got a token`)

  const token = signup.token
  const auth = { authorization: `Bearer ${token}` }

  // 2. Stream, with the token in the hello.
  const sessionId = crypto.randomUUID()
  const socket = new WebSocket(`${SERVER.replace(/^http/, 'ws')}/v1/stream`)
  const seen = []
  let ready = null
  let answer = ''
  let ended = null
  const askId = 'wire00000001'

  socket.onmessage = (event) => {
    if (typeof event.data !== 'string') return
    const message = JSON.parse(event.data)
    seen.push(message.type)
    if (message.type === 'ready') ready = message
    if (message.type === 'answer_delta' && message.ask_id === askId) answer += message.text
    if (message.type === 'answer_end' && message.ask_id === askId) ended = message
    if (message.type === 'error') fail(`server error: ${message.code} ${message.message}`)
    if (message.type === 'final') log(`final [${message.source}] ${message.text}`)
  }

  await new Promise((resolve, reject) => {
    socket.onopen = resolve
    socket.onerror = () => reject(new Error(`could not open ${SERVER}/v1/stream`))
  })
  socket.send(
    JSON.stringify({
      type: 'hello',
      session_id: sessionId,
      sample_rate: SAMPLE_RATE,
      sources: [0, 1],
      language: 'en',
      client: 'wire-test/0.1.0',
      token,
    }),
  )

  const deadline = Date.now() + 10_000
  while (!ready && Date.now() < deadline) await sleep(100)
  if (!ready) fail(`no ready frame; saw ${seen.join(', ') || 'nothing'}`)
  log(`ready: transcript=${ready.transcript_owner}, captions=${ready.captions ?? 'off'}`)

  // 3. The audio, in real time, through the client's own encoder. Real time because the
  // server's VAD cuts utterances on silence of a real duration.
  if (values.wav) {
    const pcm = pcmOf(await readFile(values.wav))
    const frame = 320 // 20 ms, the app's frame size
    log(`streaming ${(pcm.length / SAMPLE_RATE).toFixed(1)}s of audio as ${Math.ceil(pcm.length / frame)} frames`)
    for (let index = 0; index < pcm.length; index += frame) {
      socket.send(encodeAudioFrame(1, index, pcm.subarray(index, index + frame)))
      await sleep(20)
    }
    // Trailing silence, so the VAD closes the last utterance instead of waiting for more.
    const quiet = new Int16Array(frame)
    for (let i = 0; i < 50; i += 1) {
      socket.send(encodeAudioFrame(1, pcm.length + i * frame, quiet))
      await sleep(20)
    }
    // The final lands a few seconds after the speech stops: VAD hangover, then whisper.
    const transcribed = Date.now() + 15_000
    while (!seen.includes('final') && Date.now() < transcribed) await sleep(200)
    if (!seen.includes('final')) fail('no final transcript arrived')
  }

  // 4. Ask. One `answer_end` is guaranteed on every path, including every failure, which is
  // what this waits for -- an `unavailable` end on a server with no key is a pass for the
  // plumbing, and it says so below.
  socket.send(
    JSON.stringify({
      type: 'ask',
      ask_id: askId,
      system_prompt: 'I am a candidate in a job interview. Answer briefly, as me.',
      transcript: seen.includes('final') ? undefined : 'They: what is your name?',
    }),
  )
  const answered = Date.now() + TIMEOUT_MS
  while (!ended && Date.now() < answered) await sleep(200)
  if (!ended) fail(`no answer_end within ${values.timeout}s; saw ${seen.join(', ')}`)
  log(`answer_end: reason=${ended.reason}${ended.quick_only ? ', quick_only' : ''}`)
  if (answer) log(`answer (${answer.length} chars): ${answer.slice(0, 160).replace(/\n/g, ' / ')}…`)
  else log('no answer text: this server has no provider key, which is a pass for the wire path')

  socket.send(JSON.stringify({ type: 'flush' }))
  socket.send(JSON.stringify({ type: 'bye' }))
  await sleep(500)
  socket.close()

  // 5. The meeting is mine, and nobody else's.
  const mine = await json('/v1/sessions?limit=10', { headers: auth })
  const found = mine.sessions.find((row) => row.client_session_id === sessionId)
  if (!found) fail(`the meeting is not in my session list: ${JSON.stringify(mine.sessions.map((s) => s.client_session_id))}`)
  if (found.user?.email !== email) fail(`the meeting is attributed to ${found.user?.email ?? 'nobody'}`)
  log(`session list: ${found.turn_count} turns, ${found.asks} asks, owned by ${found.user.email}`)

  const stranger = await json('/v1/auth/signup', {
    method: 'POST',
    body: { email: `wire-test-other-${Date.now()}@example.com`, name: 'Stranger', password: PASSWORD },
  })
  const theirs = await json('/v1/sessions?limit=10', {
    headers: { authorization: `Bearer ${stranger.token}` },
  })
  if (theirs.sessions.some((row) => row.client_session_id === sessionId)) {
    fail('another account can see this meeting')
  }
  const refused = await fetch(`${SERVER}/v1/sessions/${found.id}`, {
    headers: { authorization: `Bearer ${stranger.token}` },
  })
  if (refused.status !== 404) fail(`another account read the meeting: ${refused.status}`)
  log('another account sees neither the meeting nor its transcript')

  // 6. And a bad token is refused rather than silently downgraded to anonymous.
  const refusedSocket = new WebSocket(`${SERVER.replace(/^http/, 'ws')}/v1/stream`)
  const refusal = await new Promise((resolve) => {
    refusedSocket.onopen = () =>
      refusedSocket.send(
        JSON.stringify({ type: 'hello', session_id: crypto.randomUUID(), sample_rate: SAMPLE_RATE, token: 'nope' }),
      )
    refusedSocket.onmessage = (event) => resolve(JSON.parse(event.data))
    refusedSocket.onclose = () => resolve(null)
  })
  if (refusal?.code !== 'bad_token') fail(`a bad token was not refused: ${JSON.stringify(refusal)}`)
  refusedSocket.close()
  log('a stale token closes the socket with bad_token')

  console.log('\n✓ the wire path works end to end')
}

await main()
