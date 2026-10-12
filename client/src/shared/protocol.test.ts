/**
 * The frame header, byte for byte.
 *
 * This is the one piece of the wire protocol that exists twice in the repository -- once in
 * `protocol/meeting_protocol/frames.py` and once here, because a TypeScript renderer cannot
 * import a Python package. These assertions are the thing that stops the copy drifting: they
 * pin the same layout `protocol/tests/test_frames.py` pins, so a change to the header has to
 * break two test suites rather than one client at runtime.
 */

import { describe, expect, it } from 'vitest'

import {
  HEADER_SIZE,
  PROTOCOL_VERSION,
  SOURCE_MIC,
  SOURCE_SPEAKER,
  encodeAudioFrame,
  frameBytes,
  label,
} from './protocol'

describe('encodeAudioFrame', () => {
  it('writes version, source, reserved and sample index little-endian', () => {
    const frame = encodeAudioFrame(SOURCE_SPEAKER, 0x01020304, new Int16Array([1, -1]))
    const bytes = new Uint8Array(frame)
    expect([...bytes.slice(0, HEADER_SIZE)]).toEqual([
      PROTOCOL_VERSION,
      SOURCE_SPEAKER,
      0,
      0,
      0x04,
      0x03,
      0x02,
      0x01,
    ])
    expect([...new Int16Array(frame, HEADER_SIZE)]).toEqual([1, -1])
  })

  it('wraps the sample index at 2**32, like the uint32 on the wire', () => {
    const frame = encodeAudioFrame(SOURCE_MIC, 2 ** 32 + 7, new Int16Array(1))
    expect(new DataView(frame).getUint32(4, true)).toBe(7)
  })

  it('refuses a source the server would not recognise', () => {
    expect(() => encodeAudioFrame(9, 0, new Int16Array(1))).toThrow(/unknown source/)
  })

  it('sizes a frame the way the segmenter expects', () => {
    // 20 ms at 16 kHz mono int16 -- the client's frame size.
    expect(frameBytes(20)).toBe(640)
  })

  it('labels the sources the way the server does', () => {
    expect(label(SOURCE_MIC)).toBe('You')
    expect(label(SOURCE_SPEAKER)).toBe('They')
  })
})
