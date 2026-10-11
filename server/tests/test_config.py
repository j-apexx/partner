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


def test_no_answer_token_cap_by_default(monkeypatch: pytest.MonkeyPatch):
    # Unset means the request carries no cap at all, so the model's own output ceiling
    # applies. `_env_file=None` and the delenv matter: a developer's own .env or exported
    # variable would otherwise configure the thing this asserts is unconfigured.
    monkeypatch.delenv("MS_ANSWER_MAX_TOKENS", raising=False)
    assert Settings(_env_file=None).answer_max_tokens is None


def test_blank_answer_token_cap_means_no_cap(monkeypatch: pytest.MonkeyPatch):
    # `MS_ANSWER_MAX_TOKENS=` in a .env is how an operator clears a cap; an empty string
    # must not be a startup failure.
    monkeypatch.setenv("MS_ANSWER_MAX_TOKENS", "")
    assert Settings(_env_file=None).answer_max_tokens is None
    monkeypatch.setenv("MS_ANSWER_MAX_TOKENS", "6000")
    assert Settings(_env_file=None).answer_max_tokens == 6000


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
