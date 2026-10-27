"""The coach's replays keep to their share of the pre-answer's keys, and do not wait for a
pre-answer when waiting cannot help."""

from __future__ import annotations

import pytest

from answers import AnswerError
from coach.replay import QuickShare, coach_quick_engine
from coach.runner import QUICK_MAX_WAIT_S, QUICK_RETRY_WAITS, _quick_outcome, _quick_wait
from config import LlmSettings
from keypool import KeyPool, fingerprint
from runtime import LlmRuntime

MODEL = "openai/gpt-oss-20b"


def used(pool: KeyPool, key: str, n: int) -> None:
    for _ in range(n):
        pool.report_ok(pool.acquire(model=MODEL, order=(fingerprint(key),)))


def test_the_share_keeps_the_rest_of_each_keys_day_for_live_interviews():
    pool = KeyPool("groq", ("k1", "k2"))
    pool.learn_daily_limit(MODEL, 10)
    keys = QuickShare(pool, MODEL, share=0.5)
    used(pool, "k1", 5)
    # k1 is at the coach's share (5 of 10, live requests included); k2 is not.
    assert keys.acquire(model=MODEL).fingerprint == fingerprint("k2")
    used(pool, "k2", 5)
    with pytest.raises(AnswerError) as caught:
        keys.acquire(model=MODEL)
    assert caught.value.code == "coach_share" and "5 of each key's 10" in str(caught.value)
    # Every key already tried in this ask is the engine's own exhaustion, not the share's.
    tried = frozenset(fingerprint(k) for k in ("k1", "k2"))
    assert keys.acquire(tried, model=MODEL) is None


def test_a_share_of_a_small_limit_is_never_rounded_down_to_nothing():
    pool = KeyPool("groq", ("k1", "k2"))
    pool.learn_daily_limit(MODEL, 1)
    keys = QuickShare(pool, MODEL, share=0.5)
    assert keys.cap() == 1
    assert keys.acquire(model=MODEL) is not None
    # No share is still none.
    assert QuickShare(pool, MODEL, share=0.0).cap() == 0


def test_until_the_day_is_known_the_replays_spend_one_key_at_a_time():
    pool = KeyPool("groq", ("k1", "k2", "k3"))
    used(pool, "k2", 3)
    keys = QuickShare(pool, MODEL, share=0.5)
    assert keys.acquire(model=MODEL).fingerprint == fingerprint("k2")


def test_replays_get_a_capped_engine_that_tries_every_key():
    pool = KeyPool("groq", ("k1", "k2", "k3"))
    settings = LlmSettings(
        answer_quick_provider="groq", answer_quick_model=MODEL, groq_api_keys=["k1", "k2", "k3"]
    )
    run = LlmRuntime(
        settings=settings, answer_engine=None, quick_answer_engine=object(), pools={"groq": pool}
    )
    engine = coach_quick_engine(run, 0.5)
    assert isinstance(engine._keys, QuickShare) and engine._key_attempts == 3
    # No limit: the live engine as it is.
    assert coach_quick_engine(run, 1.0) is None


def test_a_pre_answer_is_waited_for_only_when_a_key_is_back_soon():
    assert _quick_wait("answer_rate_limited", 0.0, 0) == QUICK_RETRY_WAITS[0]
    assert _quick_wait("answer_rate_limited", 30.0, 0) == 30.0
    # A daily cap, back in 25 minutes: go on without.
    assert _quick_wait("answer_rate_limited", 1505.0, 0) is None
    assert _quick_wait("answer_rate_limited", QUICK_MAX_WAIT_S + 1, 0) is None
    assert _quick_wait("coach_share", 0.0, 0) is None
    assert _quick_wait("answer_timeout", 0.0, len(QUICK_RETRY_WAITS)) is None


def test_a_pre_answer_that_never_arrived_counts_for_neither_side():
    ok = {"quick": "Sure.", "primary": "An answer."}
    failed = {"quick": "", "quick_error": "groq rate limited", "primary": "An answer."}
    assert _quick_outcome(ok, failed) is None
    assert _quick_outcome(failed, ok) is None
    # A pre-answer that came back empty with no failure still loses, as before.
    assert _quick_outcome(ok, {"quick": "", "primary": "x"}) == "A"
