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


def test_the_pre_answer_has_a_token_cap_and_the_answer_does_not(monkeypatch: pytest.MonkeyPatch):
    """The asymmetry is the design, not an oversight.

    The answer must never be cut off mid-sentence, so it carries no cap. The bridge has two
    seconds to live and a cheap replacement arriving right behind it, so a cap there bounds
    spend without costing anything that matters.
    """
    for name in ("MS_ANSWER_MAX_TOKENS", "MS_ANSWER_QUICK_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=None)
    assert s.answer_max_tokens is None
    assert s.answer_quick_max_tokens == 384


def test_blank_quick_token_cap_means_no_cap(monkeypatch: pytest.MonkeyPatch):
    # Both caps go through one validator, so blanking either one means the same thing.
    monkeypatch.setenv("MS_ANSWER_QUICK_MAX_TOKENS", "")
    assert Settings(_env_file=None).answer_quick_max_tokens is None
    monkeypatch.setenv("MS_ANSWER_QUICK_MAX_TOKENS", "64")
    assert Settings(_env_file=None).answer_quick_max_tokens == 64


def test_the_pre_answer_is_impatient_by_construction(monkeypatch: pytest.MonkeyPatch):
    """Not a tautology: these bound how long the answer can be held back behind the bridge.

    A pre-answer as patient as the answer would park the candidate in front of text the
    server already has, which is the one thing this stage must never do.
    """
    for name in ("MS_ANSWER_QUICK_TOTAL_TIMEOUT_S", "MS_ANSWER_QUICK_STALL_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=None)
    assert s.answer_quick_total_timeout_s < s.answer_total_timeout_s
    assert s.answer_quick_stall_timeout_s < s.answer_stall_timeout_s
    assert s.answer_quick_connect_timeout_s <= s.answer_connect_timeout_s
    # A retry would land the bridge after the answer it was bridging to.
    assert s.answer_quick_retries == 0


def test_the_pre_answer_asks_its_model_to_think_briefly(monkeypatch: pytest.MonkeyPatch):
    """The default model is a reasoning one, and left to itself it reasons instead of answering.

    Measured on groq's gpt-oss-20b: at `low` the bridge came back in 0.26s with
    `finish: stop`; with the parameter blank the same model spent its token budget thinking
    and was cut off mid-sentence, which is exactly what cannot be read aloud.
    """
    monkeypatch.delenv("MS_ANSWER_QUICK_REASONING_EFFORT", raising=False)
    assert Settings(_env_file=None).answer_quick_reasoning_effort == "low"


def test_the_bridge_may_finish_an_ask_by_default(monkeypatch: pytest.MonkeyPatch):
    """On by default because the useful direction is the common one, and the valve is for the
    rare one: a hard question wrongly called complete leaves the candidate with two sentences
    and nothing behind them, while a redundant full answer only costs some screen."""
    monkeypatch.delenv("MS_ANSWER_QUICK_CAN_FINISH", raising=False)
    assert Settings(_env_file=None).answer_quick_can_finish is True


def test_the_bridge_reads_only_the_recent_transcript(monkeypatch: pytest.MonkeyPatch):
    """Well under what the client sends, which is the whole point of the setting existing.

    The bridge answers the last turn, so every character beyond it is paid for in time to
    first token out of a two-second budget. The client's own cap is ASK_CONTEXT_CHARS = 12000
    (client_cli/src/config.py), and the answer proper still gets all of it.
    """
    monkeypatch.delenv("MS_ANSWER_QUICK_CONTEXT_CHARS", raising=False)
    assert Settings(_env_file=None).answer_quick_context_chars == 2000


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
    monkeypatch.setenv("MS_ANSWER_QUICK_MAX_TOKENS", "64")
    s = Settings()
    assert s.whisper_model == "large-v3"
    assert s.hangover_ms == 900
    assert s.answer_quick_max_tokens == 64
