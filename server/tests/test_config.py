from __future__ import annotations

import pytest
from pydantic import ValidationError

from config import LlmSettings, Settings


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


# ------------------------------------------------------------------ the answer settings
#
# `LlmSettings`, not `Settings`: these come from the database, so no environment variable sets
# any of them and there is nothing to clear before asserting on a default. What is worth
# pinning is the *relationships* between them, which is where the design lives.


def test_no_answer_token_cap_by_default():
    # Unset means the request carries no cap at all, so the model's own output ceiling applies.
    assert LlmSettings().answer_max_tokens is None


def test_a_blank_token_cap_means_no_cap():
    # What an operator clearing the field in a form sends; it must not be a validation error.
    assert LlmSettings(answer_max_tokens="").answer_max_tokens is None
    assert LlmSettings(answer_max_tokens="6000").answer_max_tokens == 6000
    # Both caps go through one validator, so blanking either one means the same thing.
    assert LlmSettings(answer_quick_max_tokens="").answer_quick_max_tokens is None


def test_the_pre_answer_has_a_token_cap_and_the_answer_does_not():
    """The asymmetry is the design, not an oversight.

    The answer must never be cut off mid-sentence, so it carries no cap. The bridge has two
    seconds to live and a cheap replacement arriving right behind it, so a cap there bounds
    spend without costing anything that matters.
    """
    s = LlmSettings()
    assert s.answer_max_tokens is None
    assert s.answer_quick_max_tokens == 384


def test_the_pre_answer_is_impatient_by_construction():
    """Not a tautology: these bound how long the answer can be held back behind the bridge.

    A pre-answer as patient as the answer would park the candidate in front of text the
    server already has, which is the one thing this stage must never do.
    """
    s = LlmSettings()
    assert s.answer_quick_total_timeout_s < s.answer_total_timeout_s
    assert s.answer_quick_stall_timeout_s < s.answer_stall_timeout_s
    assert s.answer_quick_connect_timeout_s <= s.answer_connect_timeout_s
    # A retry would land the bridge after the answer it was bridging to.
    assert s.answer_quick_retries == 0


def test_the_pre_answer_asks_its_model_to_think_briefly():
    """The default model is a reasoning one, and left to itself it reasons instead of answering.

    Measured on groq's gpt-oss-20b: at `low` the bridge came back in 0.26s with
    `finish: stop`; with the parameter blank the same model spent its token budget thinking
    and was cut off mid-sentence, which is exactly what cannot be read aloud.
    """
    assert LlmSettings().answer_quick_reasoning_effort == "low"


def test_the_bridge_may_finish_an_ask_by_default():
    """On by default because the useful direction is the common one, and the valve is for the
    rare one: a hard question wrongly called complete leaves the candidate with two sentences
    and nothing behind them, while a redundant full answer only costs some screen."""
    assert LlmSettings().answer_quick_can_finish is True


def test_the_bridge_reads_only_the_recent_transcript():
    """Well under what the answer proper gets, which is the whole point of the setting.

    The bridge answers the last turn, so every character beyond it is paid for in time to
    first token out of a two-second budget.
    """
    s = LlmSettings()
    assert s.answer_quick_context_chars == 2000
    assert s.answer_quick_context_chars < s.ask_context_chars


def test_a_server_with_no_stored_configuration_cannot_answer():
    """The consequence of the keys living in the database: defaults carry none, so a server
    with no stored row transcribes and refuses asks rather than half-answering them."""
    s = LlmSettings()
    assert s.groq_api_keys == []
    assert s.answers_enabled() is False
    assert s.quick_answers_enabled() is False


def test_bad_vad_frame_is_rejected_at_startup():
    # webrtcvad only accepts 10/20/30 ms; failing here beats failing on first connection.
    with pytest.raises(ValidationError):
        Settings(vad_frame_ms=40)


def test_bad_vad_mode_is_rejected():
    with pytest.raises(ValidationError):
        Settings(vad_mode=9)


# ------------------------------------------------------------------ provider keys


def test_one_key_is_still_one_key():
    assert LlmSettings(groq_api_keys="gsk_single_key").groq_api_keys == ["gsk_single_key"]
    assert LlmSettings(groq_api_keys=["gsk_single_key"]).groq_api_keys == ["gsk_single_key"]


def test_several_keys_from_one_string():
    """What the API stores is a list, but a row edited by hand is the case worth forgiving."""
    assert LlmSettings(groq_api_keys="a,b , c").groq_api_keys == ["a", "b", "c"]
    assert LlmSettings(gemini_api_keys="d\ne").gemini_api_keys == ["d", "e"]
    assert LlmSettings(groq_api_keys='["a", "b"]').groq_api_keys == ["a", "b"]


def test_a_blank_key_means_no_key():
    s = LlmSettings(groq_api_keys="   ", answer_provider="groq")
    assert s.groq_api_keys == []
    assert s.answers_enabled() is False


def test_duplicate_keys_collapse():
    """The same key twice would look like two healthy keys sharing one rate limit."""
    assert LlmSettings(groq_api_keys="a,b,a").groq_api_keys == ["a", "b"]


def test_provider_api_keys_resolves_by_name():
    s = LlmSettings(groq_api_keys=["a", "b"])
    assert s.provider_api_keys("groq") == ("a", "b")
    assert s.provider_api_keys("gemini") == ()
    # "off" is a provider setting, not a provider.
    assert s.provider_api_keys("off") == ()


@pytest.mark.parametrize(
    "name", ["MS_GROQ_API_KEY", "GROQ_API_KEY", "MS_GROQ_API_KEYS", "MS_ANSWER_MODEL"]
)
def test_the_environment_does_not_configure_the_answer_path(name, monkeypatch):
    """These variables used to work. `app._warn_about_llm_env_vars` is what tells an operator
    they no longer do; this is the assertion that they really do not."""
    monkeypatch.setenv(name, "from-the-environment")
    s = LlmSettings()
    assert s.groq_api_keys == []
    assert s.answer_model == ""
    # And the environment half of the configuration is untouched by any of this.
    assert Settings(_env_file=None).whisper_model == "small"


def test_the_key_rotation_defaults_suit_the_two_stages():
    s = LlmSettings()
    # The bridge has about two seconds in total, so it may spend fewer round trips than the
    # answer proper on finding a working key.
    assert s.answer_quick_key_attempts < s.answer_key_attempts
    # A rate limit lifts by itself; a rejected or spent key needs a human and sits out longer.
    assert s.answer_key_rate_limit_cooldown_s < s.answer_key_auth_cooldown_s
    assert s.answer_key_auth_cooldown_s <= s.answer_key_quota_cooldown_s


def test_env_prefix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MS_WHISPER_MODEL", "large-v3")
    monkeypatch.setenv("MS_HANGOVER_MS", "900")
    s = Settings()
    assert s.whisper_model == "large-v3"
    assert s.hangover_ms == 900


# ------------------------------------------------------------------ persistence


def test_persistence_is_off_unless_configured():
    """Unset means off, and off means the server behaves exactly as it did before any of this
    existed. The whole degradation story rests on this being the default."""
    s = Settings(_env_file=None)
    assert s.database_url is None
    assert s.redis_url is None
    assert s.persistence_enabled() is False
    assert s.transcript_store_enabled() is False


def test_a_blank_url_means_off_rather_than_an_empty_string():
    # A commented-out line and a blank one should behave the same way; otherwise `MS_REDIS_URL=`
    # in a .env fails to connect later instead of simply being off.
    s = Settings(_env_file=None, database_url="  ", redis_url="")
    assert s.database_url is None
    assert s.redis_url is None
    assert s.persistence_enabled() is False


def test_the_two_halves_are_independent():
    redis_only = Settings(_env_file=None, redis_url="redis://localhost:6379/0")
    assert redis_only.transcript_store_enabled() is True
    assert redis_only.persistence_enabled() is False

    pg_only = Settings(_env_file=None, database_url="postgresql://u@h/db")
    assert pg_only.persistence_enabled() is True
    assert pg_only.transcript_store_enabled() is False


def test_a_bare_postgresql_url_is_routed_to_asyncpg():
    """SQLAlchemy would otherwise pick psycopg2 -- a blocking driver, on the loop that also
    runs the real-time audio path."""
    assert Settings(_env_file=None, database_url="postgresql://u:p@h:5432/db").database_url == (
        "postgresql+asyncpg://u:p@h:5432/db"
    )
    # `postgres://` is what several hosted providers hand out.
    assert Settings(_env_file=None, database_url="postgres://u:p@h/db").database_url == (
        "postgresql+asyncpg://u:p@h/db"
    )
    # Already explicit: left alone.
    assert Settings(_env_file=None, database_url="postgresql+asyncpg://u@h/db").database_url == (
        "postgresql+asyncpg://u@h/db"
    )


def test_the_database_url_is_redacted_for_logging():
    s = Settings(_env_file=None, database_url="postgresql://user:hunter2@db.internal:5432/ms")
    safe = s.database_url_safe()
    assert "hunter2" not in safe
    assert safe == "postgresql+asyncpg://user:***@db.internal:5432/ms"
    # Nothing to redact, and nothing to mangle.
    assert Settings(_env_file=None, database_url="postgresql+asyncpg://u@h/db").database_url_safe()
    assert Settings(_env_file=None).database_url_safe() is None


def test_the_server_side_context_cap_matches_the_clients():
    """`ask_context_chars` takes over from the client's ASK_CONTEXT_CHARS (12000), so moving
    transcript ownership to the server does not change the size of the prompt.

    The two caps sit on different models now -- how much transcript to *send* is an answer
    setting and comes from the database, while how many turns to *read back* is a property of
    the store and comes from the environment -- so this is also the one assertion that they
    still agree with each other.
    """
    assert LlmSettings().ask_context_chars == 12000
    assert Settings(_env_file=None).transcript_max_turns == 200


def test_the_ask_time_read_is_bounded_well_under_a_second():
    """It sits immediately before the pre-answer is spawned, and every millisecond there is one
    the candidate spends in silence."""
    s = Settings(_env_file=None)
    assert 0 < s.transcript_read_timeout_s <= 1.0
    assert s.redis_socket_timeout_s <= 1.0
    assert s.redis_connect_timeout_s <= 1.0


def test_the_close_flush_fits_inside_the_graceful_shutdown():
    """uvicorn is started with timeout_graceful_shutdown=10 and the drain loop has already
    spent some of it, so a close-time flush that outlasts it loses exactly the turns the
    incremental flush exists to save."""
    s = Settings(_env_file=None)
    assert s.persist_close_timeout_s < 10
    assert s.transcript_flush_turns > 0
    assert s.transcript_flush_interval_s > 0


def test_persistence_env_prefix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MS_REDIS_URL", "redis://example:6379/3")
    monkeypatch.setenv("MS_REDIS_PREFIX", "other")
    monkeypatch.setenv("MS_TRANSCRIPT_TTL_S", "60")
    monkeypatch.setenv("MS_PERSIST_DISCARDED", "false")
    s = Settings()
    assert s.redis_url == "redis://example:6379/3"
    assert s.redis_prefix == "other"
    assert s.transcript_ttl_s == 60
    assert s.persist_discarded is False
