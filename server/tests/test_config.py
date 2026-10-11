from __future__ import annotations

import pytest
from pydantic import ValidationError

from config import Settings


def test_defaults_are_tuned_for_cpu():
    s = Settings()
    assert s.whisper_device == "cpu"
    assert s.beam_size == 1
    # The default temperature ladder re-decodes a difficult clip up to six times.
    assert s.temperatures == [0.0]
    assert s.without_timestamps is True


def test_streaming_captions_are_the_default():
    s = Settings()
    assert s.caption_engine == "streaming"
    # Greedy decoding is what makes committed caption text safe to leave on screen.
    assert s.caption_decoding_method == "greedy_search"
    # Measured optimum; 4 threads is slower because the ops are small.
    assert s.caption_num_threads == 2


def test_the_whisper_caption_fallback_uses_a_small_model():
    s = Settings()
    assert s.partial_model in ("tiny", "tiny.en", "base", "base.en")
    assert s.partial_model != s.whisper_model


def test_unknown_caption_engine_is_rejected():
    with pytest.raises(ValidationError):
        Settings(caption_engine="magic")


def test_language_auto_means_detect():
    assert Settings(language="auto").resolved_language() is None
    assert Settings(language="").resolved_language() is None
    assert Settings(language="de").resolved_language() == "de"


def test_bad_vad_frame_is_rejected_at_startup():
    # webrtcvad only accepts 10/20/30 ms; failing here beats failing on first connection.
    with pytest.raises(ValidationError):
        Settings(vad_frame_ms=40)


def test_bad_vad_mode_is_rejected():
    with pytest.raises(ValidationError):
        Settings(vad_mode=9)


def test_env_prefix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MS_WHISPER_MODEL", "large-v3")
    monkeypatch.setenv("MS_HANGOVER_MS", "900")
    s = Settings()
    assert s.whisper_model == "large-v3"
    assert s.hangover_ms == 900
