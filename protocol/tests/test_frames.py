import pytest

from meeting_protocol import (
    HEADER_SIZE,
    SAMPLE_INDEX_MODULUS,
    SOURCE_MIC,
    SOURCE_SPEAKER,
    ProtocolError,
    decode_audio_frame,
    encode_audio_frame,
    frame_bytes,
)


def test_round_trip():
    pcm = bytes(range(0, 64))
    frame = encode_audio_frame(SOURCE_SPEAKER, 123456, pcm)
    assert len(frame) == HEADER_SIZE + len(pcm)
    decoded = decode_audio_frame(frame)
    assert decoded.source == SOURCE_SPEAKER
    assert decoded.sample_index == 123456
    assert bytes(decoded.pcm) == pcm


def test_payload_is_two_byte_aligned():
    # np.frombuffer(..., "<i2", offset=HEADER_SIZE) is only legal if the header is a multiple
    # of the item size.
    assert HEADER_SIZE % 2 == 0


def test_empty_payload_round_trips():
    decoded = decode_audio_frame(encode_audio_frame(SOURCE_MIC, 0, b""))
    assert len(decoded.pcm) == 0


def test_sample_index_wraps_instead_of_overflowing():
    frame = encode_audio_frame(SOURCE_MIC, SAMPLE_INDEX_MODULUS + 7, b"\x00\x00")
    assert decode_audio_frame(frame).sample_index == 7


def test_odd_payload_is_rejected_on_encode():
    with pytest.raises(ProtocolError):
        encode_audio_frame(SOURCE_MIC, 0, b"\x01")


def test_odd_payload_is_rejected_on_decode():
    frame = bytearray(encode_audio_frame(SOURCE_MIC, 0, b"\x00\x00"))
    frame.append(0x01)
    with pytest.raises(ProtocolError):
        decode_audio_frame(bytes(frame))


def test_unknown_source_is_rejected():
    with pytest.raises(ProtocolError):
        encode_audio_frame(9, 0, b"")
    frame = bytearray(encode_audio_frame(SOURCE_MIC, 0, b""))
    frame[1] = 9
    with pytest.raises(ProtocolError):
        decode_audio_frame(bytes(frame))


def test_bad_version_is_rejected():
    frame = bytearray(encode_audio_frame(SOURCE_MIC, 0, b""))
    frame[0] = 2
    with pytest.raises(ProtocolError):
        decode_audio_frame(bytes(frame))


def test_short_frame_is_rejected():
    with pytest.raises(ProtocolError):
        decode_audio_frame(b"\x01\x00")


def test_nonzero_reserved_is_rejected():
    frame = bytearray(encode_audio_frame(SOURCE_MIC, 0, b""))
    frame[2] = 1
    with pytest.raises(ProtocolError):
        decode_audio_frame(bytes(frame))


@pytest.mark.parametrize(("ms", "expected"), [(10, 320), (20, 640), (40, 1280)])
def test_frame_bytes(ms, expected):
    assert frame_bytes(ms) == expected
