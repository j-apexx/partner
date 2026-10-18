/**
 * The audio-thread half of capture: downmix to mono, convert to int16, cut 20 ms frames.
 *
 * It is a string, loaded through a Blob URL, for one practical reason: an `AudioWorklet` module
 * is fetched by URL at runtime, and a packaged Electron app serves its renderer off `file://`,
 * where a bundler-emitted asset path is the kind of thing that works in dev and 404s in the
 * installer. Inlining it removes the question.
 *
 * Why a worklet at all, rather than `ScriptProcessorNode`: the latter runs on the main thread,
 * so every React render competes with the audio callback, and a dropped callback is a gap in
 * somebody's transcript.
 *
 * The frame size is 20 ms (320 samples at 16 kHz), matching `ClientConfig.frame_ms`: the
 * streaming caption model decodes every 160 ms, so smaller frames cost nothing but latency
 * saved, and a 128-sample render quantum does not divide evenly into anything larger that is
 * also round.
 *
 * Each frame is posted with its **position on the audio context's clock** (`currentFrame`, in
 * samples since the context started), not a per-source count. The microphone and the meeting
 * audio are opened one after the other, so per-source counts start at different moments and
 * the server could not line the two up. Stamped from the one clock they share, the same instant
 * has the same sample index on both -- which is what lets the server tell an echo of the
 * meeting audio from the user's own voice by comparing the sound of the two.
 */

const FRAME_SAMPLES = 320

const SOURCE = /* js */ `
class PcmFramer extends AudioWorkletProcessor {
  constructor(options) {
    super()
    this.frameSamples = options?.processorOptions?.frameSamples ?? ${FRAME_SAMPLES}
    this.buffer = new Int16Array(this.frameSamples)
    this.filled = 0
    this.start = 0
  }

  process(inputs) {
    const input = inputs[0]
    if (!input || input.length === 0) {
      // No connected source yet, or a track that has ended. Keep the node alive: the capture
      // layer may reattach a replacement device to it. A part-filled frame is dropped, so the
      // next one is not stitched across the gap and stamped with the wrong time.
      this.filled = 0
      return true
    }
    const channels = input.length
    const samples = input[0].length
    for (let i = 0; i < samples; i += 1) {
      if (this.filled === 0) this.start = currentFrame + i
      let sum = 0
      for (let c = 0; c < channels; c += 1) sum += input[c][i]
      // Average, not sum: a stereo source summed would clip on anything loud.
      const mono = sum / channels
      const clamped = mono > 1 ? 1 : mono < -1 ? -1 : mono
      // Asymmetric on purpose -- int16 holds -32768 but not +32768.
      this.buffer[this.filled] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff
      this.filled += 1
      if (this.filled === this.frameSamples) {
        const frame = this.buffer
        this.buffer = new Int16Array(this.frameSamples)
        this.filled = 0
        // Transferred, not copied: this runs on the audio thread and must not allocate more
        // than it has to.
        this.port.postMessage({ pcm: frame, index: this.start }, [frame.buffer])
      }
    }
    return true
  }
}

registerProcessor('pcm-framer', PcmFramer)
`

let moduleUrl: string | null = null

/** The Blob URL of the worklet module, built once per renderer. */
export function workletUrl(): string {
  moduleUrl ??= URL.createObjectURL(new Blob([SOURCE], { type: 'application/javascript' }))
  return moduleUrl
}

export { FRAME_SAMPLES }
