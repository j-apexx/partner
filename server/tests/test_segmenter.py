"""Segmenter unit tests: no model, no network, no asyncio."""

from __future__ import annotations

import pytest
from conftest import silence, speech

from meeting_protocol import SOURCE_MIC, ms_to_samples
from segmenter import VadSegmenter


def make(**kwargs) -> VadSegmenter:
    defaults = dict(
        vad_mode=2,
        frame_ms=20,
        hangover_ms=200,
        preroll_ms=100,
        min_utterance_ms=100,
        soft_flush_ms=1000,
        soft_flush_pause_ms=100,
        max_utterance_ms=2000,
        max_gap_ms=500,
    )
    defaults.update(kwargs)
    return VadSegmenter(SOURCE_MIC, **defaults)


def feed_all(seg: VadSegmenter, chunks: list[bytes], start: int = 0):
    """Feed chunks as consecutive wire frames, returning every utterance produced."""
    out = []
    index = start
    for chunk in chunks:
        out.extend(seg.feed(chunk, index))
        index += len(chunk) // 2
    return out


def test_speech_then_silence_produces_one_utterance():
    seg = make()
    utterances = feed_all(seg, [silence(100), speech(500), silence(400)])
    assert len(utterances) == 1
    u = utterances[0]
    assert u.reason == "silence"
    assert u.source == SOURCE_MIC
    # 100ms pre-roll + 500ms speech + webrtcvad's own release lag + the 200ms hangover.
    assert 0.5 <= len(u.pcm) / 2 / 16000 <= 1.0
    assert u.duration == pytest.approx(0.6, abs=0.15)


def test_preroll_is_included_so_the_first_consonant_survives():
    without = make(preroll_ms=0)
    with_preroll = make(preroll_ms=100)
    chunks = [silence(200), speech(400), silence(400)]
    a = feed_all(without, chunks)[0]
    b = feed_all(with_preroll, chunks)[0]
    assert len(b.pcm) > len(a.pcm)
    assert b.start_sample < a.start_sample


def test_short_blip_is_dropped():
    seg = make(min_utterance_ms=300)
    assert feed_all(seg, [silence(100), speech(120), silence(400)]) == []


def test_silence_alone_produces_nothing():
    seg = make()
    assert feed_all(seg, [silence(3000)]) == []
    assert not seg.in_speech


def test_hard_cut_bounds_a_monologue():
    seg = make(max_utterance_ms=1000, hangover_ms=400)
    utterances = feed_all(seg, [speech(5000), silence(600)])
    assert len(utterances) >= 4
    assert utterances[0].reason == "max"
    for u in utterances[:-1]:
        assert len(u.pcm) / 2 / 16000 <= 1.1


def test_hard_cut_loses_no_audio_between_utterances():
    seg = make(max_utterance_ms=500, hangover_ms=400, preroll_ms=0)
    utterances = feed_all(seg, [speech(2000), silence(600)])
    for first, second in zip(utterances, utterances[1:], strict=False):
        assert second.start_sample == first.end_sample


def test_soft_flush_cuts_at_a_pause_before_the_hangover():
    # 1.2s of speech, then a pause that is comfortably longer than soft_flush_pause_ms but
    # shorter than hangover_ms, so only the soft rule can cut there. The pause has to clear
    # webrtcvad's own release lag (~120ms) as well as the threshold.
    seg = make(soft_flush_ms=1000, soft_flush_pause_ms=100, hangover_ms=700, max_utterance_ms=9000)
    utterances = feed_all(seg, [speech(1200), silence(400), speech(400), silence(900)])
    assert [u.reason for u in utterances] == ["soft", "silence"]


def test_flush_closes_an_in_progress_utterance():
    seg = make()
    assert feed_all(seg, [speech(500)]) == []
    utterance = seg.flush("idle")
    assert utterance is not None and utterance.reason == "idle"
    assert seg.flush() is None  # nothing left to flush


def test_small_gap_is_filled_with_silence_and_ends_the_utterance():
    seg = make(hangover_ms=200, max_gap_ms=1000)
    out = seg.feed(speech(400), 0)
    assert out == []
    # Skip 500ms of sample indices: dropped frames, not a new stream.
    out = seg.feed(speech(100), ms_to_samples(400) + ms_to_samples(500))
    assert len(out) == 1
    assert out[0].reason == "silence"


def test_large_gap_resets_the_segmenter():
    seg = make(max_gap_ms=500)
    assert seg.feed(speech(400), 0) == []
    out = seg.feed(speech(100), ms_to_samples(400) + ms_to_samples(5000))
    assert [u.reason for u in out] == ["gap"]


def test_duplicate_frame_is_ignored():
    seg = make()
    frame = speech(100)
    seg.feed(frame, 0)
    before = seg.pending()
    seg.feed(frame, 0)  # exact replay
    after = seg.pending()
    assert before is not None and after is not None
    assert len(before[0]) == len(after[0])


def test_partially_overlapping_frame_keeps_only_the_new_tail():
    seg = make()
    seg.feed(speech(100), 0)
    pending_before = seg.pending()
    assert pending_before is not None
    seg.feed(speech(100), ms_to_samples(50))  # 50ms already seen, 50ms new
    pending_after = seg.pending()
    assert pending_after is not None
    # Only the unseen tail is absorbed, rounded down to whole VAD frames.
    grew = len(pending_after[0]) - len(pending_before[0])
    assert 0 < grew <= ms_to_samples(50) * 2


def test_wire_frames_need_not_align_to_vad_frames():
    """A 30ms wire frame against a 20ms VAD frame leaves a remainder every time."""
    aligned = make(frame_ms=20)
    ragged = make(frame_ms=20)
    voiced = speech(900)
    a = feed_all(aligned, [voiced, silence(400)])
    chunk = ms_to_samples(30) * 2
    pieces = [voiced[i : i + chunk] for i in range(0, len(voiced), chunk)]
    b = feed_all(ragged, [*pieces, silence(400)])
    assert len(a) == len(b) == 1
    assert abs(len(a[0].pcm) - len(b[0].pcm)) <= chunk


def test_odd_length_payload_is_rejected():
    seg = make()
    with pytest.raises(ValueError):
        seg.feed(b"\x01\x02\x03", 0)


def test_speech_intervals_are_recorded_for_echo_suppression():
    seg = make()
    feed_all(seg, [speech(500), silence(400), speech(500), silence(400)])
    assert len(seg.speech_intervals) == 2
    first, second = seg.speech_intervals
    assert first.end <= second.start


def test_sample_index_wraparound_is_unwrapped():
    seg = make(max_gap_ms=200)
    start = (1 << 32) - ms_to_samples(100)
    assert seg.feed(speech(100), start) == []
    # The next frame wraps past 2**32 and comes back as a tiny number.
    out = seg.feed(speech(100), 0)
    assert out == []  # treated as contiguous, not as a 74-hour backward jump
    assert seg.in_speech


def test_pending_exposes_in_progress_audio():
    seg = make()
    assert seg.pending() is None
    seg.feed(speech(300), 0)
    pending = seg.pending()
    assert pending is not None
    pcm, start_sample, voiced_ms = pending
    assert start_sample == 0
    assert voiced_ms >= 280
    assert len(pcm) >= ms_to_samples(280) * 2


def test_reset_clears_everything():
    seg = make()
    seg.feed(speech(300), 0)
    seg.reset(hard=True)
    assert seg.pending() is None
    assert not seg.in_speech
    # A fresh stream starting from a different index must not read as a gap.
    assert seg.feed(speech(100), 999_999) == []
