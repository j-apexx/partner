/**
 * Replaying a WAV file as if it were a capture device, in real time.
 *
 * The GUI equivalent of the CLI's `--wav-mic/--wav-speaker/--mic-delay`, and it exists for the
 * same reason that pair does: the whole pipeline -- capture, framing, the socket, the asks, the
 * answers on screen -- has to be exercisable on a machine with no microphone and no loopback.
 * That includes every CI box and the headless host this client was written on.
 *
 * "In real time" is the point. An `AudioBufferSourceNode` plays at the context's clock, so the
 * worklet downstream sees frames arriving at the same 20 ms cadence a device produces, and the
 * server's VAD sees silences of the length it would really see. Decoding the file and shovelling
 * it at the socket as fast as it reads would test nothing that matters.
 *
 * `decodeAudioData` handles any sample rate and channel count the file happens to have, and
 * resamples into the 16 kHz context -- the same path a real device takes.
 */

export interface WavReplay {
  stop(): void
}

/**
 * Decode `bytes` and play it into `attach`'s node, `delayS` seconds from now.
 *
 * The delay is how two test streams are made to interleave rather than overlap exactly, which
 * is what makes the echo-suppression and turn-ordering paths behave as they would in a meeting.
 */
export function startWavReplay(
  context: AudioContext,
  bytes: ArrayBuffer,
  delayS: number,
  attach: (node: AudioNode) => void,
): WavReplay {
  // A gain node exists up front so the worklet is attached before the audio is decoded: decode
  // is async, and a node attached afterwards would miss the first frames.
  const gate = context.createGain()
  attach(gate)

  let node: AudioBufferSourceNode | null = null
  let stopped = false

  void context.decodeAudioData(bytes.slice(0)).then((buffer) => {
    if (stopped) return
    node = context.createBufferSource()
    node.buffer = buffer
    node.loop = false
    node.connect(gate)
    node.start(context.currentTime + Math.max(0, delayS))
  })

  return {
    stop() {
      stopped = true
      node?.stop()
      gate.disconnect()
    },
  }
}
