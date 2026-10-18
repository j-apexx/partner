/**
 * Capture: your microphone and the meeting audio, as 16 kHz mono int16 frames.
 *
 * The resampling is the context's: `new AudioContext({ sampleRate: 16000 })` makes the whole
 * graph run at the wire's rate, and a `MediaStreamAudioSourceNode` resamples its 48 kHz device
 * into it. That is the browser's own resampler rather than the hand-written polyphase one in
 * `client_cli/src/audio/resample.py`, which is the single biggest reason this client is shorter
 * than the CLI's capture layer.
 *
 * The meeting audio is `getDisplayMedia` with the main process answering `audio: 'loopback'`
 * (see `serveLoopbackAudio` in `src/main/index.ts`) -- the same system output WASAPI loopback
 * gives the CLI on Windows. Where the platform cannot do it, the request comes back with no
 * audio track and this degrades to mic-only and says so: half a transcript is worth far more
 * than a client that refuses to start.
 *
 * A worklet node needs to be pulled by the graph to run at all, and a node with no path to the
 * destination is not pulled. So each one goes through a gain of zero into the destination: the
 * graph runs, and nothing is played back -- which matters, because playing the loopback back
 * into the speakers is a feedback loop.
 */

import { SOURCE_MIC, SOURCE_SPEAKER, type Source } from '@shared/protocol'

import { FRAME_SAMPLES, workletUrl } from './worklet'
import { type WavReplay, startWavReplay } from './wav'

export interface CaptureOptions {
  mic: boolean
  speaker: boolean
  /** Dev replay: a decoded WAV per source, instead of a device. */
  wav?: { mic?: ArrayBuffer; speaker?: ArrayBuffer; micDelayS?: number }
  /** `index` is the frame's first sample on the shared audio clock; see `worklet.ts`. */
  onFrame(source: Source, pcm: Int16Array, index: number): void
  /**
   * A device that went away and came back. Its frames stay on the shared clock, but the server
   * is told, so it starts a fresh utterance rather than joining audio from two devices.
   */
  onRestart(source: Source): void
  notice(level: 'info' | 'warning' | 'error', text: string): void
}

export interface Capture {
  /** What is actually being captured, for the status line. */
  readonly active: Source[]
  stop(): Promise<void>
}

/**
 * Chromium's own processing, left **on** for the microphone.
 *
 * Echo cancellation here is not cosmetic: on laptop speakers your mic also hears the other
 * participants, so the same sentence is transcribed twice -- once as "They:" and once as "You:".
 * The README's answer is headphones and the server has heuristics for the rest; the browser
 * stack can simply remove it at the source, which is strictly better than suppressing it later.
 */
const MIC_CONSTRAINTS: MediaTrackConstraints = {
  echoCancellation: true,
  noiseSuppression: true,
  autoGainControl: true,
  channelCount: 1,
}

export async function startCapture(options: CaptureOptions): Promise<Capture> {
  const context = new AudioContext({ sampleRate: 16000 })
  // Resumed explicitly, and this is not boilerplate: a context created without a user gesture
  // can start `suspended`, and the gesture that started this session happened in a *different
  // window* -- the dashboard, which is already closed. A suspended context produces no frames
  // at all, so the session would look connected and transcribe silence forever.
  if (context.state === 'suspended') await context.resume()
  await context.audioWorklet.addModule(workletUrl())
  if (context.state !== 'running') {
    options.notice('warning', `the audio engine is ${context.state}; no audio is being captured`)
  }
  // One silent sink for every source: see the note above about nodes the graph will not pull.
  const sink = context.createGain()
  sink.gain.value = 0
  sink.connect(context.destination)

  const streams: MediaStream[] = []
  const replays: WavReplay[] = []
  const active: Source[] = []

  const attach = (source: Source, node: AudioNode): AudioWorkletNode => {
    const framer = new AudioWorkletNode(context, 'pcm-framer', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      processorOptions: { frameSamples: FRAME_SAMPLES },
    })
    framer.port.onmessage = (event) => {
      const { pcm, index } = event.data as { pcm: Int16Array; index: number }
      options.onFrame(source, pcm, index)
    }
    node.connect(framer)
    framer.connect(sink)
    return framer
  }

  const openMic = async (): Promise<void> => {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: MIC_CONSTRAINTS })
    streams.push(stream)
    const node = context.createMediaStreamSource(stream)
    const framer = attach(SOURCE_MIC, node)
    active.push(SOURCE_MIC)
    watchForReplacement(stream, SOURCE_MIC, async () => {
      // A headset unplugged mid-meeting. Reopen on whatever the default is now and tell the
      // server the timeline restarted, exactly as the CLI's capture thread does.
      const next = await navigator.mediaDevices.getUserMedia({ audio: MIC_CONSTRAINTS })
      streams.push(next)
      node.disconnect()
      context.createMediaStreamSource(next).connect(framer)
      options.onRestart(SOURCE_MIC)
    })
  }

  const openSpeaker = async (): Promise<void> => {
    // A video track is requested because getDisplayMedia requires one; it is stopped below.
    // The audio is what the main process substitutes for 'loopback'.
    const stream = await navigator.mediaDevices.getDisplayMedia({ audio: true, video: true })
    streams.push(stream)
    for (const track of stream.getVideoTracks()) track.stop()
    if (stream.getAudioTracks().length === 0) {
      options.notice(
        'warning',
        'no meeting audio on this platform: only your microphone is being transcribed. ' +
          'System-output capture needs Windows.',
      )
      return
    }
    attach(SOURCE_SPEAKER, context.createMediaStreamSource(stream))
    active.push(SOURCE_SPEAKER)
  }

  const watchForReplacement = (stream: MediaStream, source: Source, reopen: () => Promise<void>) => {
    for (const track of stream.getAudioTracks()) {
      track.addEventListener('ended', () => {
        void reopen().catch((cause: Error) =>
          options.notice('error', `${source === SOURCE_MIC ? 'microphone' : 'meeting audio'} stopped: ${cause.message}`),
        )
      })
    }
  }

  // Replay first: a WAV path overrides the device for that source, per-source, like
  // `ClientConfig.backend_for`.
  if (options.wav?.mic) {
    replays.push(startWavReplay(context, options.wav.mic, options.wav.micDelayS ?? 0, (node) => attach(SOURCE_MIC, node)))
    active.push(SOURCE_MIC)
  } else if (options.mic) {
    await openMic().catch((cause: Error) => options.notice('error', `microphone: ${cause.message}`))
  }

  if (options.wav?.speaker) {
    replays.push(startWavReplay(context, options.wav.speaker, 0, (node) => attach(SOURCE_SPEAKER, node)))
    active.push(SOURCE_SPEAKER)
  } else if (options.speaker) {
    await openSpeaker().catch((cause: Error) => options.notice('error', `meeting audio: ${cause.message}`))
  }

  if (active.length === 0) {
    await context.close()
    throw new Error('no audio source could be opened')
  }

  return {
    active,
    async stop() {
      for (const replay of replays) replay.stop()
      for (const stream of streams) {
        for (const track of stream.getTracks()) track.stop()
      }
      await context.close()
    },
  }
}
