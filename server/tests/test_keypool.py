"""The key pool: rotation order, cooldown classes, and what happens when every key is spent.

No network and no engine. The clock is injected, so a cooldown can be stepped over rather than
slept through.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

from keypool import (
    MAX_COOLDOWN_S,
    MIN_COUNTED_DAY,
    KeyPool,
    Lease,
    fingerprint,
    is_key_fault,
    key_ending,
    parse_retry_after,
)


class Clock:
    """A monotonic clock a test can wind forward."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def pool(*keys: str, clock=None, **kwargs) -> KeyPool:
    return KeyPool("testprov", keys, clock=clock or Clock(), **kwargs)


# ---------------------------------------------------------------- fingerprints


def test_a_fingerprint_is_stable_and_does_not_contain_the_key():
    assert fingerprint("secret-key") == fingerprint("secret-key")
    assert fingerprint("secret-key") != fingerprint("other-key")
    assert "secret" not in fingerprint("secret-key")
    # Short enough to read in a log line and put in a URL.
    assert len(fingerprint("k")) == 8


# ---------------------------------------------------------------- rotation


def test_acquire_round_robins_rather_than_preferring_one_key():
    """Spreading asks is what keeps a per-key rate limit at arm's length in the first place."""
    p = pool("a", "b", "c")
    assert [p.acquire().key for _ in range(4)] == ["a", "b", "c", "a"]


def test_rotation_continues_across_a_failure():
    p = pool("a", "b")
    lease = p.acquire()
    p.report_ok(lease)
    assert p.acquire().key == "b"


def test_one_key_is_still_a_working_pool():
    p = pool("only")
    assert p.acquire().key == "only"
    assert p.acquire().key == "only"


def test_an_empty_pool_hands_out_nothing():
    assert pool().acquire() is None


# ---------------------------------------------------------------- cooldown


def test_a_rate_limited_key_is_skipped_until_its_cooldown_expires():
    clock = Clock()
    p = pool("a", "b", clock=clock, rate_limit_cooldown_s=20.0)
    first = p.acquire()
    assert p.report_failure(first, "answer_rate_limited") is True

    # Only the healthy key, however many times we ask.
    assert {p.acquire().key for _ in range(4)} == {"b"}

    clock.advance(20.1)
    assert {p.acquire().key for _ in range(4)} == {"a", "b"}


def test_retry_after_wins_over_the_configured_cooldown():
    clock = Clock()
    p = pool("a", "b", clock=clock, rate_limit_cooldown_s=300.0)
    p.report_failure(p.acquire(), "answer_rate_limited", retry_after=2.0)
    clock.advance(2.1)
    # Back in rotation after the provider's own two seconds, not after our five minutes.
    assert {p.acquire().key for _ in range(4)} == {"a", "b"}


def test_no_cooldown_outlives_the_maximum():
    clock = Clock()
    p = pool("a", "b", clock=clock)
    p.report_failure(p.acquire(), "answer_rate_limited", retry_after=10 * 3600)
    clock.advance(MAX_COOLDOWN_S + 1)
    assert {p.acquire().key for _ in range(4)} == {"a", "b"}


def test_the_failure_classes_cool_for_different_lengths():
    clock = Clock()
    p = pool("a", "b", "c", clock=clock, auth_cooldown_s=300.0, quota_cooldown_s=900.0)
    rate, auth, quota = p.acquire(), p.acquire(), p.acquire()
    p.report_failure(rate, "answer_rate_limited")
    p.report_failure(auth, "answer_auth")
    p.report_failure(quota, "answer_quota")
    states = {h.fingerprint: h.state for h in p.health()}
    assert states == {
        rate.fingerprint: "rate_limited",
        auth.fingerprint: "rejected",
        quota.fingerprint: "exhausted",
    }

    clock.advance(301)
    # The rate limit and the rejection have lapsed; the spent account has not.
    states = {h.fingerprint: h.state for h in p.health()}
    assert states[rate.fingerprint] == "ok"
    assert states[auth.fingerprint] == "ok"
    assert states[quota.fingerprint] == "exhausted"


def test_a_failure_that_is_not_the_keys_fault_cools_nothing():
    """A 5xx or a wrong model name would fail identically on every key."""
    p = pool("a", "b")
    lease = p.acquire()
    for code in ("answer_upstream", "answer_bad_request", "answer_stalled", "answer_timeout"):
        assert p.report_failure(lease, code) is False
        assert not is_key_fault(code)
    assert [h.state for h in p.health()] == ["ok", "ok"]


def test_success_clears_a_keys_failure_count():
    p = pool("a")
    lease = p.acquire()
    p.report_failure(lease, "answer_rate_limited")
    assert p.health()[0].failures == 1
    p.report_ok(p.acquire())
    health = p.health()[0]
    assert health.failures == 0 and health.state == "ok" and health.cooling_for_s is None


def test_clearing_a_cooldown_puts_a_key_back_now():
    """For the operator who has just topped up the account and does not want to wait 15 minutes."""
    p = pool("a", "b")
    lease = p.acquire()
    p.report_failure(lease, "answer_quota")
    assert p.clear_cooldown(lease.fingerprint) is True
    assert {p.acquire().key for _ in range(4)} == {"a", "b"}
    assert p.clear_cooldown("nosuchkey") is False


# ---------------------------------------------------------------- exhaustion


def test_every_key_cooling_still_hands_one_back_as_a_probe():
    """Refusing to ask at all mid-interview is worse than spending a request on a guess."""
    clock = Clock()
    p = pool("a", "b", clock=clock, rate_limit_cooldown_s=60.0)
    first = p.acquire()
    p.report_failure(first, "answer_rate_limited")
    clock.advance(10)
    second = p.acquire()
    p.report_failure(second, "answer_rate_limited")

    probe = p.acquire()
    assert probe is not None and probe.probe is True
    # The one whose cooldown expires soonest, which is the one that failed first.
    assert probe.fingerprint == first.fingerprint


def test_nothing_is_handed_back_once_every_key_has_been_tried():
    """`exclude` is this ask's spent keys, and an empty remainder is a real exhaustion."""
    p = pool("a", "b")
    one, two = p.acquire(), p.acquire()
    assert p.acquire(exclude=frozenset({one.fingerprint, two.fingerprint})) is None


def test_exclude_skips_a_healthy_key_without_cooling_it():
    p = pool("a", "b")
    first = p.acquire()
    second = p.acquire(exclude=frozenset({first.fingerprint}))
    assert second.fingerprint != first.fingerprint
    assert [h.state for h in p.health()] == ["ok", "ok"]


# ---------------------------------------------------------------- health carried over


def test_adopt_carries_health_across_a_key_list_change():
    """Adding a key must not forget that another one is rate limited a second ago."""
    clock = Clock()
    before = pool("a", "b", clock=clock, rate_limit_cooldown_s=60.0)
    limited = before.acquire()
    before.report_failure(limited, "answer_rate_limited")

    after = pool("a", "b", "c", clock=clock, rate_limit_cooldown_s=60.0)
    after.adopt(before)
    assert {h.fingerprint: h.state for h in after.health()}[limited.fingerprint] == "rate_limited"
    # And the new key starts clean.
    assert {h.state for h in after.health()} == {"ok", "rate_limited"}
    assert {after.acquire().key for _ in range(4)} == {"b", "c"}


def test_a_key_removed_under_a_lease_reports_into_the_void():
    """A config change can delete a key while an ask is in flight; nothing resurrects it."""
    p = pool("a")
    lease = p.acquire()
    replacement = pool("b")
    assert replacement.report_failure(lease, "answer_rate_limited") is False
    replacement.report_ok(lease)
    assert [h.state for h in replacement.health()] == ["ok"]


# ---------------------------------------------------------------- reporting


def test_counts_are_what_healthz_shows():
    clock = Clock()
    p = pool("a", "b", "c", clock=clock)
    assert p.counts() == {"ok": 3, "cooling": 0}
    p.report_failure(p.acquire(), "answer_auth")
    assert p.counts() == {"ok": 2, "cooling": 1}


def test_health_never_carries_key_material():
    p = pool("super-secret")
    lease = p.acquire()
    p.report_failure(lease, "answer_auth", detail="provider rejected the API key (401)")
    rendered = repr(p.health())
    assert "super-secret" not in rendered
    assert lease.fingerprint in rendered
    assert p.health()[0].last_error == "provider rejected the API key (401)"


# ---------------------------------------------------------------- Retry-After


def test_retry_after_accepts_seconds():
    assert parse_retry_after("12") == 12.0
    assert parse_retry_after(" 2.5 ") == 2.5
    assert parse_retry_after("-5") == 0.0


def test_retry_after_accepts_an_http_date():
    when = datetime.now(UTC) + timedelta(seconds=30)
    parsed = parse_retry_after(format_datetime(when, usegmt=True))
    assert parsed is not None and 25 <= parsed <= 35


def test_retry_after_absent_or_rubbish_is_none():
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("soon") is None


def test_a_key_ending_is_its_last_five_characters_and_only_for_a_long_key():
    assert key_ending("gsk_abcdefghijklmnopqrstuvwxyz12345") == "12345"
    # A short key would give too much of itself away.
    assert key_ending("short-key-123") == ""


# ------------------------------------------------------------------ per model, per day


def test_a_spent_model_leaves_the_key_good_for_another():
    """Google counts quota per model: a key out of Flash for the day still has Flash-Lite."""
    p = KeyPool("gemini", ("k1",))
    lease = p.acquire(model="flash")
    p.report_failure(lease, "answer_quota")
    assert p.spent("flash")
    assert not p.spent("flash-lite")
    other = p.acquire(model="flash-lite")
    assert other is not None and not other.probe


def test_a_rejected_key_is_out_for_every_model():
    p = KeyPool("gemini", ("k1", "k2"))
    p.report_failure(p.acquire(model="flash"), "answer_auth")
    assert p.acquire(model="flash-lite").fingerprint == fingerprint("k2")


def test_a_provider_that_counts_per_account_shares_one_limit():
    p = KeyPool("openrouter", ("k1", "k2"))
    p.report_failure(p.acquire(model="a"), "answer_rate_limited")
    assert p.acquire(model="b").fingerprint == fingerprint("k2")


def test_requests_are_counted_per_key_and_model_until_midnight_pacific():
    # 2026-10-27 06:59 UTC is 23:59 the day before in Los Angeles.
    wall = [1793084340.0]
    p = KeyPool("gemini", ("k1",), wall=lambda: wall[0])
    for _ in range(3):
        p.report_ok(p.acquire(model="lite"))
    p.report_ok(p.acquire(model="flash"))
    fp = fingerprint("k1")
    assert p.used_today(fp, "lite") == 3 and p.used_today(fp, "flash") == 1
    wall[0] += 120  # 00:01 Pacific
    assert p.used_today(fp, "lite") == 0


def test_a_days_cap_is_learned_from_the_count_only_once_the_pool_has_counted_a_whole_day():
    # 2026-10-27 06:59 UTC is 23:59 the day before in Los Angeles.
    wall = [1793084340.0]
    p = KeyPool("groq", ("k1", "k2"), wall=lambda: wall[0])
    fp1, fp2 = fingerprint("k1"), fingerprint("k2")
    for _ in range(3):
        p.report_ok(Lease("k1", fp1, model="m"))
    # The pool started partway through this day: three requests is not k1's day.
    p.report_failure(Lease("k1", fp1, model="m"), "answer_rate_limited", day_window=True)
    assert p.daily_limit("m") is None
    wall[0] += 120  # 00:01 Pacific: from here the pool counts every request of the day.
    for _ in range(12):
        p.report_ok(Lease("k2", fp2, model="m"))
    p.report_failure(Lease("k2", fp2, model="m"), "answer_rate_limited", day_window=True)
    assert p.daily_limit("m") == 12
    assert p.used_today(fp2, "m") == 12


def test_a_handful_of_requests_is_not_a_days_cap_either():
    # Groq's day is not the pool's: a key nearly spent when the pool's day turned hits the cap
    # again after a request or two. Run 94d60f45 learned "1 request a day" that way and its
    # pre-answers stopped at one per key, every round.
    wall = [1793084340.0]
    p = KeyPool("groq", ("k1", "k2"), wall=lambda: wall[0])
    fp1, fp2 = fingerprint("k1"), fingerprint("k2")
    wall[0] += 120  # the day turns; the pool now counts whole days
    p.report_ok(Lease("k1", fp1, model="m"))
    p.report_failure(Lease("k1", fp1, model="m"), "answer_rate_limited", day_window=True)
    assert p.daily_limit("m") is None
    # The key still cools, and is spent for what it counted.
    assert p.acquire(model="m").fingerprint == fp2
    for _ in range(MIN_COUNTED_DAY):
        p.report_ok(Lease("k2", fp2, model="m"))
    p.report_failure(Lease("k2", fp2, model="m"), "answer_rate_limited", day_window=True)
    assert p.daily_limit("m") == MIN_COUNTED_DAY


def test_a_replacement_pool_knows_whether_the_old_one_counted_a_whole_day():
    wall = [1793084340.0]
    old = KeyPool("groq", ("k1",), wall=lambda: wall[0])
    wall[0] += 120
    old.used_today(fingerprint("k1"), "m")  # the day turns
    new = KeyPool("groq", ("k1", "k2"), wall=lambda: wall[0])
    new.adopt(old)
    fp = fingerprint("k1")
    for _ in range(12):
        new.report_ok(Lease("k1", fp, model="m"))
    new.report_failure(Lease("k1", fp, model="m"), "answer_rate_limited", day_window=True)
    assert new.daily_limit("m") == 12


def test_the_providers_daily_limit_is_learned_and_marks_the_key_used_up():
    p = KeyPool("gemini", ("k1",))
    p.report_failure(p.acquire(model="lite"), "answer_quota", daily_limit=20)
    assert p.daily_limit("lite") == 20
    assert p.used_today(fingerprint("k1"), "lite") == 20


def test_health_says_which_model_a_key_is_out_for():
    p = KeyPool("gemini", ("k1",))
    p.report_failure(p.acquire(model="flash"), "answer_quota", detail="used up")
    (h,) = p.health()
    assert h.state == "exhausted" and h.last_error == "flash: used up"
    # Out for the only model it has been asked for, so out.
    assert p.counts() == {"ok": 0, "cooling": 1}
    p.report_ok(p.acquire(model="lite"))
    assert p.counts() == {"ok": 1, "cooling": 0}


def test_a_model_spent_for_the_day_stays_out_until_midnight_pacific():
    now = [1000.0]
    # 2026-10-27 15:00 UTC: 08:00 in Los Angeles, sixteen hours before its midnight.
    p = KeyPool("gemini", ("k1",), clock=lambda: now[0], wall=lambda: 1793113200.0)
    p.report_failure(p.acquire(model="flash"), "answer_quota", daily_limit=20)
    now[0] += 3600
    assert p.spent("flash")
    assert 14 * 3600 < p.ready_in("flash") < 16 * 3600
    # A quota error without the provider's daily figure is still a guess, and capped.
    p.report_failure(p.acquire(model="lite"), "answer_quota")
    assert p.ready_in("lite") <= 900
