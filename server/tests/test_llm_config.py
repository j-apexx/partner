"""Which settings the database may override, and how a stored override becomes a ``Settings``.

Pure: no database, no engine, no HTTP. These are the semantics every other layer of the config
feature is built on, so they are pinned here rather than asserted through a route.
"""

from __future__ import annotations

import inspect

import pytest
from pydantic import ValidationError

from answers import OpenAICompatibleAnswerEngine
from config import LlmSettings, Settings
from llm_config import (
    ENGINE_FIELDS_PRIMARY,
    ENGINE_FIELDS_QUICK,
    LLM_OVERRIDABLE,
    PROVIDER_KEY_FIELDS,
    LlmOverridePatch,
    describe,
    effective,
    redact,
    sources,
    validate_stored,
)

# ---------------------------------------------------------------- the allowlist


def test_the_answer_settings_and_the_keys_are_overridable():
    assert "answer_provider" in LLM_OVERRIDABLE
    assert "answer_quick_can_finish" in LLM_OVERRIDABLE
    assert "answer_output_contract" in LLM_OVERRIDABLE
    assert "answer_quick_output_contract" in LLM_OVERRIDABLE
    assert "answer_key_attempts" in LLM_OVERRIDABLE
    assert "ask_context_chars" in LLM_OVERRIDABLE
    assert set(PROVIDER_KEY_FIELDS) <= set(LLM_OVERRIDABLE)
    # Membership *is* "declared on LlmSettings", so there is no second list to drift.
    assert set(LLM_OVERRIDABLE) == set(LlmSettings.model_fields)


@pytest.mark.parametrize(
    "field",
    [
        "whisper_model",
        "caption_engine",
        "vad_mode",
        "echo_suppression",
        "database_url",
        "redis_url",
        "host",
        "port",
        "transcript_ttl_s",
    ],
)
def test_the_rest_of_the_server_is_not_overridable(field):
    """A model, a bind address or a store URL changed under a running server is not a setting
    change, it is a different server. These stay environment-only and must be *refused*."""
    assert field in Settings.model_fields
    assert field not in LLM_OVERRIDABLE


@pytest.mark.parametrize("field", ["answer_provider", "answer_model", "groq_api_keys"])
def test_no_answer_setting_is_readable_from_the_environment(field, monkeypatch):
    """The whole point of the split: these come from the database, and an MS_ variable (or a
    provider's own conventional name) configures nothing at all."""
    assert field not in Settings.model_fields
    monkeypatch.setenv(f"MS_{field.upper()}", "from-the-environment")
    monkeypatch.setenv("GROQ_API_KEY", "from-the-environment")
    assert getattr(LlmSettings(), field) == LlmSettings.model_fields[field].get_default(
        call_default_factory=True
    )


def test_every_overridable_field_exists_on_the_model():
    """The guard against a rename in config.py leaving a dangling allowlist entry."""
    for name in LLM_OVERRIDABLE:
        assert name in LlmSettings.model_fields


# ---------------------------------------------------------------- the patch model


def test_a_partial_patch_carries_only_what_was_sent():
    """Absence is how "inherit the environment" is expressed, so it must survive the round
    trip. `None` cannot carry it: it is a real value for the token caps."""
    patch = LlmOverridePatch(answer_model="x/y")
    assert patch.model_dump(exclude_unset=True) == {"answer_model": "x/y"}


def test_an_unknown_or_environment_only_field_is_refused():
    """Accepting a field and silently ignoring it would be worse than refusing it."""
    with pytest.raises(ValidationError, match="whisper_model"):
        LlmOverridePatch(whisper_model="tiny")
    with pytest.raises(ValidationError, match="answer_modle"):
        LlmOverridePatch(answer_modle="x/y")


def test_a_bad_provider_is_refused_by_the_literal_from_settings():
    with pytest.raises(ValidationError):
        LlmOverridePatch(answer_provider="bogus")
    assert LlmOverridePatch(answer_provider="off").answer_provider == "off"


def test_provider_keys_are_not_writable_through_a_patch():
    """They are write-only and addressed by fingerprint through their own routes: a redacted
    list cannot survive a read-edit-write, and a patch that accepted one would eventually
    store a redaction token as somebody's API key."""
    for field in PROVIDER_KEY_FIELDS:
        with pytest.raises(ValidationError, match=field):
            LlmOverridePatch(**{field: ["k"]})


def test_a_blank_token_cap_means_no_cap_through_the_api_too():
    """The same rule as `MS_ANSWER_MAX_TOKENS=` in a .env, and the same helper behind it."""
    assert LlmOverridePatch(answer_max_tokens="").model_dump(exclude_unset=True) == {
        "answer_max_tokens": None
    }
    assert LlmOverridePatch(answer_quick_max_tokens=None).answer_quick_max_tokens is None


def test_null_is_refused_where_settings_refuses_it():
    """JSON `null` reaches the nullable fields and nothing else, so it cannot turn a string
    setting into None behind `model_copy`'s back."""
    with pytest.raises(ValidationError):
        LlmOverridePatch(answer_model=None)
    with pytest.raises(ValidationError):
        LlmOverridePatch(answer_provider=None)


# ---------------------------------------------------------------- merge and precedence


def test_a_stored_value_beats_the_default():
    resolved = effective({"answer_model": "from-db"})
    assert resolved.answer_model == "from-db"
    # And everything not stored is exactly the default.
    assert resolved.answer_temperature == LlmSettings().answer_temperature


def test_an_empty_row_resolves_to_the_defaults():
    assert effective({}) == LlmSettings()


def test_the_resolved_config_is_frozen_and_resolves_providers():
    merged = effective({"answer_provider": "groq", "groq_api_keys": ["k1", "k2"]})
    with pytest.raises(ValidationError):
        merged.answer_model = "x"
    base_url, keys, model = merged.answer_provider_config()
    assert keys == ("k1", "k2")
    assert base_url.startswith("https://api.groq.com")
    assert model == "openai/gpt-oss-120b"
    assert merged.answers_enabled() is True


def test_clearing_an_override_restores_the_default():
    """Which is the whole reason the row stores overrides rather than a configuration."""
    assert effective({"answer_model": "from-db"}).answer_model == "from-db"
    assert effective({}).answer_model == LlmSettings().answer_model


def test_the_resolved_config_is_validated_by_its_own_model():
    """`effective` goes through the constructor, so nothing unvalidated reaches the ask path --
    a row that got past `validate_stored` somehow still cannot install a bad provider."""
    with pytest.raises(ValidationError):
        effective({"answer_provider": "bogus"})


def test_sources_says_stored_or_default():
    where = sources({"answer_provider": "gemini"})
    assert where["answer_provider"] == "db"
    assert where["answer_model"] == "default"
    assert set(where) == set(LLM_OVERRIDABLE)


# ---------------------------------------------------------------- the lenient read path


def test_a_stored_row_from_a_newer_build_degrades_field_by_field():
    """One unusable entry costs that entry. A server that will not start because of a row it
    could have ignored means a live interview with no answers at all."""
    clean, dropped = validate_stored(
        {
            "answer_model": "x/y",
            "answer_provider": "a-provider-this-build-has-never-heard-of",
            "a_setting_from_a_newer_build": 1,
            # Shares the row, but belongs to `whisper_config`: skipped, not dropped.
            "whisper_model": "tiny",
            "answer_quick_can_finish": True,
        }
    )
    assert clean == {"answer_model": "x/y", "answer_quick_can_finish": True}
    assert sorted(dropped) == ["a_setting_from_a_newer_build", "answer_provider"]


def test_the_read_path_forgives_a_key_list_written_as_a_string():
    clean, dropped = validate_stored({"groq_api_keys": "a, b"})
    assert clean == {"groq_api_keys": ["a", "b"]}
    assert dropped == []


def test_the_read_path_coerces_the_types_it_can():
    clean, _ = validate_stored({"answer_temperature": "0.7", "answer_max_tokens": ""})
    assert clean == {"answer_temperature": 0.7, "answer_max_tokens": None}


def test_an_empty_row_is_not_an_error():
    assert validate_stored({}) == ({}, [])


# ---------------------------------------------------------------- redaction


def test_keys_leave_this_server_only_as_fingerprints():
    rendered = redact({"groq_api_keys": ["gsk_secret", "gsk_other"], "answer_model": "m"})
    assert "gsk_secret" not in str(rendered)
    assert len(rendered["groq_api_keys"]) == 2
    # Stable, so the same key has the same name in a log line, a URL and a response.
    assert (
        redact({"groq_api_keys": ["gsk_secret"]})["groq_api_keys"][0]
        == (rendered["groq_api_keys"][0])
    )
    assert rendered["answer_model"] == "m"


def test_redaction_survives_an_empty_or_missing_key_list():
    assert redact({"groq_api_keys": []})["groq_api_keys"] == []
    assert redact({"answer_model": "m"}) == {"answer_model": "m"}


def test_the_log_line_counts_keys_instead_of_printing_them():
    line = describe({"groq_api_keys": ["gsk_secret"], "answer_provider": "gemini"})
    assert "gsk_secret" not in line
    assert "1 key(s)" in line
    assert "answer_provider='gemini'" in line
    assert describe({}) == "none"


def test_the_log_line_truncates_a_setting_that_is_a_page_of_prose():
    """Two kilobytes of contract in a log line is a log line nobody reads, and it is logged on
    every change and at every startup. *That* it is overridden is the whole message."""
    line = describe({"answer_output_contract": "word " * 500})
    assert len(line) < 200
    assert line.startswith("answer_output_contract='word word")
    assert "(2500 chars)" in line


# ---------------------------------------------------------------- the rebuild predicate


def test_engine_fields_cover_every_setting_the_engine_freezes_in():
    """The drift guard that matters most: a new engine parameter that is not in these sets is
    a setting an operator can change with no visible effect until the server restarts."""
    params = inspect.signature(OpenAICompatibleAnswerEngine.__init__).parameters
    # Not settings: the pool arrives separately (and the key fields are in both sets), while
    # these two are plumbing the factory supplies.
    ignored = {"self", "keys", "model_setting", "transport"}
    for name in params:
        if name in ignored:
            continue
        assert f"answer_{name}" in ENGINE_FIELDS_PRIMARY, name
        assert f"answer_quick_{name}" in ENGINE_FIELDS_QUICK, name


def test_a_rotated_key_always_rebuilds_both_engines():
    assert set(PROVIDER_KEY_FIELDS) <= ENGINE_FIELDS_PRIMARY
    assert set(PROVIDER_KEY_FIELDS) <= ENGINE_FIELDS_QUICK


@pytest.mark.parametrize(
    "field",
    [
        "answer_total_timeout_s",
        "answer_max_request_chars",
        "answer_delta_flush_ms",
        "answer_quick_total_timeout_s",
        "answer_quick_context_chars",
        "answer_quick_can_finish",
        "answer_output_contract",
        "answer_quick_output_contract",
        "ask_context_chars",
    ],
)
def test_the_ask_path_settings_need_no_rebuild(field):
    """These are read from `Settings` while an ask runs, so changing one costs nothing: no new
    engine, no connection pool thrown away."""
    assert field in LLM_OVERRIDABLE
    assert field not in ENGINE_FIELDS_PRIMARY
    assert field not in ENGINE_FIELDS_QUICK
