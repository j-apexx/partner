"""Many API keys per provider, and the rotation over them.

One key per provider was a single point of failure on the one path that is visible to a
candidate mid-interview. A free-tier key has a per-key rate limit, and the engine does not retry
a 429 or a 401 (see ``_retryable`` in ``answers.py``: only ``answer_upstream`` is retried, because
a 4xx will not fix itself however many times the *same* key asks) -- so one exhausted key meant a
failed ask. With several keys the same failure is a detour rather than a dead end.

Two mechanisms, and the difference between them is the whole design:

**Rotation** spreads asks across the healthy keys so a per-key limit is approached more slowly.
It is preventative, it costs nothing -- every key talks to the same host through the same
connection pool, so rotating never forces a fresh TLS handshake -- and it is why ``acquire``
round-robins instead of preferring a favourite.

**Failover** happens inside a single ask, after a key-specific failure, and is reactive: the key
is put on a cooldown and the ask is retried on the next one. That is distinct from the engine's
existing retry budget, which re-sends to the *same* key after a transient fault. A key-specific
failure is not transient, and a transient one is not the key's fault, so neither budget can stand
in for the other -- which is why failover still works with ``answer_quick_retries=0``.

A pool is shared by both answer stages for a given provider, so a limit the pre-answer ran into
is already known to the answer proper one line later. It holds live state and is therefore the
one mutable thing the config snapshot points at rather than contains: see ``runtime.py``.

No lock. Every method here is synchronous with no ``await`` inside, so on a single event loop an
``acquire``/``report_*`` pair cannot interleave with another one. Do not make any of these
``async`` without revisiting that.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from datetime import time as dt_time
from email.utils import parsedate_to_datetime
from typing import Literal
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

#: What a key is doing. ``ok`` includes "was cooling and the cooldown has since expired" --
#: a cooldown is a timestamp, not a state machine, so expiry needs no event.
KeyState = Literal["ok", "rate_limited", "rejected", "exhausted"]

#: The engine error codes that are the *key's* fault, and what they say about it. Anything
#: absent here -- ``answer_upstream`` (5xx), ``answer_bad_request`` (a wrong model name),
#: ``answer_stalled``, ``answer_timeout`` -- would fail identically on every key, so cooling one
#: would throw away a working key and still not fix the ask.
_KEY_FAULTS: dict[str, KeyState] = {
    "answer_rate_limited": "rate_limited",
    "answer_auth": "rejected",
    "answer_quota": "exhausted",
}

#: Upper bound on any cooldown, including one a provider asked for by ``Retry-After``. A header
#: saying "come back in four hours" must not take a key out for the rest of the interview: the
#: pool would rather spend one failed request an hour later than silently shrink to nothing.
MAX_COOLDOWN_S = 900.0


def is_key_fault(code: str) -> bool:
    """Whether ``code`` means "this key", as opposed to "this request" or "this provider"."""
    return code in _KEY_FAULTS


def fingerprint(key: str) -> str:
    """A short stable id for a key, safe to log, return over HTTP and put in a URL.

    This is the key's public name everywhere: log lines, ``/healthz`` counts, the config API,
    and the path that deletes one key without the operator having to send the others back. It
    has to be derived from the key (so the same key always has the same name, in any process and
    after any restart) and must not leak it -- hence a hash rather than, say, the last four
    characters, which for some providers are part of a guessable suffix.
    """
    return hashlib.sha256(key.encode()).hexdigest()[:8]


#: How much of a key's end an admin is shown, so they can tell which key is which against the
#: provider's console -- which shows the same few trailing characters.
KEY_ENDING_CHARS = 5


def key_ending(key: str) -> str:
    """The last few characters of a key, or "" for a key too short to show any of safely.

    Only ever sent to an admin (see `routes/config.py`). Not a name: two keys can share an
    ending, so the fingerprint stays what addresses a key.
    """
    if len(key) < KEY_ENDING_CHARS * 4:
        return ""
    return key[-KEY_ENDING_CHARS:]


def parse_retry_after(value: str | None, *, now: float | None = None) -> float | None:
    """``Retry-After`` as seconds from now, or ``None`` if it is absent or unusable.

    The header has two legal forms -- delta-seconds and an HTTP date -- and providers use both.
    Never raises: a malformed header falls back to the configured cooldown, which is a worse
    guess but not a failure.
    """
    if not value:
        return None
    text = value.strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    reference = time.time() if now is None else now
    return max(0.0, when.timestamp() - reference)


@dataclass(frozen=True, slots=True)
class KeyHealth:
    """One key as an operator sees it. Carries no key material."""

    fingerprint: str
    state: KeyState
    #: Seconds until this key is tried again, or ``None`` when it is in rotation now.
    cooling_for_s: float | None
    #: Consecutive key-specific failures, reset by a success.
    failures: int
    #: The last failure's message, for the one question health answers: *why*.
    last_error: str | None
    #: The key's last few characters (`key_ending`), for an admin to recognise it by.
    ending: str = ""


@dataclass(frozen=True, slots=True)
class Lease:
    """One key, handed out for one attempt.

    The engine reports back against this rather than against the key string, so a key removed
    by a config change mid-ask lands on nothing instead of resurrecting itself in a pool it no
    longer belongs to.
    """

    key: str
    fingerprint: str
    #: True when every key was cooling and this one was tried anyway -- see ``acquire``.
    probe: bool = False
    #: The model this attempt is for, when the engine said. See `KeyPool` on why it matters.
    model: str | None = None


class _Key:
    """Mutable per-key state. Deliberately not exposed: ``health()`` returns frozen copies."""

    __slots__ = ("cooling_until", "failures", "fingerprint", "key", "last_error", "state")

    def __init__(self, key: str) -> None:
        self.key = key
        self.fingerprint = fingerprint(key)
        self.state: KeyState = "ok"
        self.cooling_until: float | None = None
        self.failures = 0
        self.last_error: str | None = None

    def cooling(self, now: float) -> bool:
        if self.cooling_until is None:
            return False
        if self.cooling_until <= now:
            # Expired. Clear it here rather than on a timer: nothing else needs to run, and
            # `health()` should not report a cooldown that has already lapsed.
            self.cooling_until = None
            self.state = "ok"
            return False
        return True

    def clear(self) -> None:
        self.failures = 0
        self.last_error = None
        self.state = "ok"
        self.cooling_until = None

    def copy_from(self, other: _Key) -> None:
        self.state = other.state
        self.cooling_until = other.cooling_until
        self.failures = other.failures
        self.last_error = other.last_error


class _View:
    """Every key's health for one model -- or, for the key as a whole, for none."""

    __slots__ = ("by_fingerprint", "cursor", "keys", "warned")

    def __init__(self, keys: list[str] | tuple[str, ...]) -> None:
        self.keys = [_Key(k) for k in keys]
        self.by_fingerprint = {k.fingerprint: k for k in self.keys}
        self.cursor = 0
        #: So "every key is cooling" is logged once per episode rather than once per ask.
        self.warned = False


#: Providers whose rate limits and quotas are counted per model, so a key out for one model is
#: still good for another. OpenRouter's are per account, whatever the model.
PER_MODEL_LIMITS = frozenset({"gemini", "groq"})

#: The day a provider's daily quota counts in. Google resets free-tier daily limits at
#: midnight Pacific; the others say less, and this is as good a day as any for them.
QUOTA_DAY_ZONE = ZoneInfo("America/Los_Angeles")
#: The fewest requests a key must have made this quota day for that count to be learned as the
#: model's requests per key per day when a daily cap stops it (`report_failure`, ``day_window``).
#: The provider's day is not this pool's: Groq's window runs from when a key first hit it, so a
#: key that was nearly spent when this pool's day turned at midnight Pacific hits the cap again
#: after a request or two, and a cap learned from that leaves a background job keeping to half
#: of it with one request a day (coach run 94d60f45: the day turned at 07:00 UTC, its replays
#: started at 07:14, and the pool learned one request a day). A whole day on a free tier is
#: dozens of requests.
MIN_COUNTED_DAY = 10


def quota_day(wall: float) -> str:
    return datetime.fromtimestamp(wall, QUOTA_DAY_ZONE).date().isoformat()


def seconds_to_next_day(wall: float) -> float:
    """Seconds from ``wall`` until the next quota day starts."""
    now = datetime.fromtimestamp(wall, QUOTA_DAY_ZONE)
    midnight = datetime.combine(now.date() + timedelta(days=1), dt_time(), QUOTA_DAY_ZONE)
    return max(0.0, midnight.timestamp() - wall)


class KeyPool:
    """One provider's keys, in round-robin order, with a cooldown per key and per model.

    A rejected key is rejected whatever it is asked for, so that is the key's state. A rate
    limit or a spent quota is not: Google counts every model separately, per project, so a key
    that has used up today's gemini-3.5-flash still has all of its gemini-3.5-flash-lite. An
    engine that names its model (``model=`` on `acquire`) gets that model's view; one that
    does not shares the key-wide view, as every engine did before there were two models.

    The pool also counts each key's successful requests per model per quota day, and learns a
    model's daily limit from the provider's own 429 when it says (Google's does). Neither
    survives a restart. Both are what a background job needs to leave a live session its share.
    """

    def __init__(
        self,
        provider: str,
        keys: tuple[str, ...] | list[str],
        *,
        rate_limit_cooldown_s: float = 20.0,
        auth_cooldown_s: float = 300.0,
        quota_cooldown_s: float = 900.0,
        #: Injectable so a test can cool a key and step past it without sleeping. Monotonic
        #: rather than wall clock: a cooldown must not be shortened or extended by an NTP step.
        clock=time.monotonic,
        #: Wall clock, for which quota day a request counts in.
        wall=time.time,
        #: Whether this provider counts limits per model. See `PER_MODEL_LIMITS`.
        per_model: bool | None = None,
    ) -> None:
        self.provider = provider
        self._per_model = provider in PER_MODEL_LIMITS if per_model is None else per_model
        self._base = _View(keys)
        self._views: dict[str, _View] = {}
        self._cooldowns: dict[KeyState, float] = {
            "rate_limited": rate_limit_cooldown_s,
            "rejected": auth_cooldown_s,
            "exhausted": quota_cooldown_s,
        }
        self._clock = clock
        self._wall = wall
        self._day = quota_day(wall())
        #: ``(fingerprint, model) -> successful requests`` in ``_day``.
        self._used: dict[tuple[str, str], int] = {}
        #: Whether ``_used`` counts the whole of ``_day``: not on the day the pool was made, which
        #: started before it. A count short of the day is no daily limit (see `report_failure`).
        self._whole_day = False
        #: ``model -> requests per key per day``, as the provider last said.
        self._daily_limits: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._base.keys)

    @property
    def keys(self) -> tuple[str, ...]:
        """The key material, in order. For comparing two configurations, not for logging."""
        return tuple(k.key for k in self._base.keys)

    @property
    def cooldowns(self) -> dict[KeyState, float]:
        """The configured cooldown per failure class, so a rebuild can tell it was retuned."""
        return dict(self._cooldowns)

    @property
    def fingerprints(self) -> tuple[str, ...]:
        return tuple(k.fingerprint for k in self._base.keys)

    def _view(self, model: str | None) -> _View:
        if model is None or not self._per_model:
            return self._base
        view = self._views.get(model)
        if view is None:
            view = self._views[model] = _View(self.keys)
        return view

    def _blocked(self, key: _Key, model: str | None, now: float) -> tuple[bool, float]:
        """Whether ``key`` (from ``model``'s view) is out, and until when."""
        until = key.cooling_until if key.cooling(now) else None
        if model is not None:
            whole = self._base.by_fingerprint[key.fingerprint]
            if whole.cooling(now):
                until = max(until or 0.0, whole.cooling_until or 0.0)
        return until is not None, until or 0.0

    def acquire(
        self,
        exclude: frozenset[str] = frozenset(),
        *,
        model: str | None = None,
        order: tuple[str, ...] | None = None,
    ) -> Lease | None:
        """The next key to try, or ``None`` when there is nothing left to try.

        ``exclude`` is the fingerprints already attempted in *this* ask, so a failover never
        hands back the key that just failed. ``order``, when given, is the fingerprints in the
        order to try them instead of the rotation.

        When every eligible key is cooling, this returns the one whose cooldown expires soonest
        rather than nothing. A cooldown is a heuristic built out of one failed request, and the
        alternative is refusing to answer at all while somebody waits mid-interview -- so the
        pool would rather spend a request finding out it was wrong. ``None`` means every key is
        in ``exclude``, which is a real exhaustion the caller must report.
        """
        view = self._view(model)
        if not view.keys:
            return None
        now = self._clock()
        count = len(view.keys)
        if order is None:
            candidates = [view.keys[(view.cursor + i) % count] for i in range(count)]
        else:
            candidates = [view.by_fingerprint[fp] for fp in order if fp in view.by_fingerprint]
        soonest: _Key | None = None
        soonest_until = 0.0
        for key in candidates:
            if key.fingerprint in exclude:
                continue
            blocked, until = self._blocked(key, model, now)
            if not blocked:
                if order is None:
                    view.cursor = (view.keys.index(key) + 1) % count
                view.warned = False
                return Lease(key.key, key.fingerprint, model=model)
            if soonest is None or until < soonest_until:
                soonest, soonest_until = key, until

        if soonest is None:
            return None
        if not view.warned:
            view.warned = True
            logger.warning(
                "every %s API key is cooling down%s (%d key(s)); trying %s anyway",
                self.provider,
                f" for {model}" if model else "",
                count,
                soonest.fingerprint,
            )
        return Lease(soonest.key, soonest.fingerprint, probe=True, model=model)

    def report_ok(self, lease: Lease) -> None:
        """This key worked. Clears its failure count, so a flaky key is not punished forever."""
        whole = self._base.by_fingerprint.get(lease.fingerprint)
        if whole is None:
            return
        # It answered, so it is not a rejected key, whatever it was asked for.
        whole.clear()
        if lease.model is not None:
            self._view(lease.model).by_fingerprint[lease.fingerprint].clear()
            self._roll()
            slot = (lease.fingerprint, lease.model)
            self._used[slot] = self._used.get(slot, 0) + 1

    def report_failure(
        self,
        lease: Lease,
        code: str,
        *,
        retry_after: float | None = None,
        detail: str | None = None,
        daily_limit: int | None = None,
        day_window: bool = False,
    ) -> bool:
        """Record a failure. Returns whether it was the key's fault, and so cooled it.

        The return value is what the engine's failover decision hangs off, so the taxonomy lives
        here in one place rather than as a condition at the call site. ``daily_limit`` is the
        provider's own figure for a daily quota this request ran into, when it gave one.
        """
        fault = _KEY_FAULTS.get(code)
        if fault is None or lease.fingerprint not in self._base.by_fingerprint:
            return False
        view = self._base if fault == "rejected" else self._view(lease.model)
        key = view.by_fingerprint[lease.fingerprint]
        key.failures += 1
        key.state = fault
        key.last_error = detail or code
        cooldown = min(
            self._cooldowns[fault] if retry_after is None else retry_after, MAX_COOLDOWN_S
        )
        if fault == "exhausted" and lease.model is not None and daily_limit and self._per_model:
            # The provider's own count says this model is spent for the day, and spending it
            # costs nothing else (see the class): out until the day turns, not for a guess
            # that would have a background job walk back into it every fifteen minutes.
            cooldown = max(cooldown, seconds_to_next_day(self._wall()))
        key.cooling_until = self._clock() + cooldown
        if fault == "exhausted" and lease.model is not None and daily_limit:
            self.learn_daily_limit(lease.model, daily_limit)
            # Spent, by the provider's count: what this process counted may be short of it
            # (a restart, another process on the same project).
            self._roll()
            slot = (lease.fingerprint, lease.model)
            self._used[slot] = max(self._used.get(slot, 0), daily_limit)
        if day_window and lease.model is not None:
            # A daily cap (Groq's tokens or requests per day). In requests, it is what this key
            # managed today -- unless the provider said so outright. Kept to the largest seen.
            # A count that started partway through the day (a restart) is not the key's day:
            # after a restart on keys that were nearly spent it is 1, and a background job
            # keeping to half of 1 gets nothing, today and every day after. Not learned then;
            # the key still cools, as for any limit.
            self._roll()
            slot = (lease.fingerprint, lease.model)
            counted = self._used.get(slot, 0) if self._whole_day else 0
            # A handful of requests is not a day's worth either: the key reached the provider's
            # cap on what it did before this pool's day turned (see `MIN_COUNTED_DAY`).
            limit = daily_limit or (counted if counted >= MIN_COUNTED_DAY else 0)
            if limit:
                self.learn_daily_limit(
                    lease.model, max(limit, self._daily_limits.get(lease.model, 0))
                )
                # This key is at its day's end, whatever this process counted.
                self._used[slot] = max(self._used.get(slot, 0), limit)
        # A rate limit is routine and self-healing; a rejected or exhausted key needs a human,
        # so it is the louder of the two.
        log = logger.info if fault == "rate_limited" else logger.warning
        log(
            "%s key %s is %s%s for %.0fs: %s",
            self.provider,
            key.fingerprint,
            fault,
            f" for {lease.model}" if lease.model and fault != "rejected" else "",
            cooldown,
            key.last_error,
        )
        return True

    # ------------------------------------------------------------------ the day's requests

    def _roll(self) -> None:
        day = quota_day(self._wall())
        if day != self._day:
            self._day = day
            self._used.clear()
            self._whole_day = True

    def used_today(self, key_fingerprint: str, model: str) -> int:
        """Successful requests this key has made to ``model`` this quota day, as counted here."""
        self._roll()
        return self._used.get((key_fingerprint, model), 0)

    def daily_limit(self, model: str) -> int | None:
        """``model``'s requests per key per day, if the provider has said."""
        return self._daily_limits.get(model)

    def learn_daily_limit(self, model: str, limit: int) -> None:
        if limit > 0 and self._daily_limits.get(model) != limit:
            self._daily_limits[model] = limit
            logger.info(
                "%s says %s allows %d requests per key per day", self.provider, model, limit
            )

    # ------------------------------------------------------------------ the pool as a whole

    def ready_in(self, model: str | None = None) -> float:
        """Seconds until some key is back in rotation for ``model``: 0 when one is now."""
        view = self._view(model)
        now = self._clock()
        waits = []
        for key in view.keys:
            blocked, until = self._blocked(key, model, now)
            waits.append(until - now if blocked else 0.0)
        return max(0.0, min(waits)) if waits else 0.0

    def spent(self, model: str | None = None) -> bool:
        """Whether every key is out for ``model`` for something a short wait will not fix.

        True when each key is cooling as exhausted or rejected. A single rate-limited key among
        them means a background job is better off waiting a minute than giving up.
        """
        view = self._view(model)
        now = self._clock()

        def out(key: _Key) -> bool:
            whole = self._base.by_fingerprint[key.fingerprint]
            if whole.cooling(now) and whole.state in ("exhausted", "rejected"):
                return True
            return key.cooling(now) and key.state in ("exhausted", "rejected")

        return bool(view.keys) and all(out(k) for k in view.keys)

    def clear_cooldown(self, key_fingerprint: str) -> bool:
        """Put a key back in rotation now, for an operator who has just fixed the billing."""
        if key_fingerprint not in self._base.by_fingerprint:
            return False
        for view in (self._base, *self._views.values()):
            view.by_fingerprint[key_fingerprint].clear()
        return True

    def adopt(self, previous: KeyPool) -> None:
        """Carry health over from the pool this one replaces, by fingerprint.

        A config change that does not touch a provider's keys reuses its pool outright. This is
        for the change that *does*: adding a fourth key must not forget that the second one is
        rate limited, or the next ask walks straight back into the limit that was just recorded.
        """
        pairs = [(self._base, previous._base)] + [
            (self._view(model), view) for model, view in previous._views.items()
        ]
        for mine, theirs in pairs:
            for key in mine.keys:
                before = theirs.by_fingerprint.get(key.fingerprint)
                if before is not None:
                    key.copy_from(before)
        mine_fps = set(self.fingerprints)
        self._day = previous._day
        self._whole_day = previous._whole_day
        self._used = {slot: n for slot, n in previous._used.items() if slot[0] in mine_fps}
        self._daily_limits = dict(previous._daily_limits)

    def _worst(self, whole: _Key, now: float) -> tuple[_Key, str | None]:
        """What to show for one key: key-wide trouble first, else the model cooling longest."""
        if whole.cooling(now):
            return whole, None
        worst: tuple[_Key, str | None] = (whole, None)
        for model, view in self._views.items():
            key = view.by_fingerprint[whole.fingerprint]
            if key.cooling(now) and (key.cooling_until or 0) > (worst[0].cooling_until or 0):
                worst = (key, model)
        return worst

    def health(self) -> tuple[KeyHealth, ...]:
        """Every key, in rotation order, with no key material."""
        now = self._clock()
        out = []
        for whole in self._base.keys:
            key, model = self._worst(whole, now)
            cooling = key.cooling(now)
            error = key.last_error
            if model is not None and error:
                error = f"{model}: {error}"
            out.append(
                KeyHealth(
                    fingerprint=whole.fingerprint,
                    state=key.state,
                    cooling_for_s=round(key.cooling_until - now, 1)
                    if cooling and key.cooling_until is not None
                    else None,
                    failures=key.failures,
                    last_error=error,
                    ending=key_ending(whole.key),
                )
            )
        return tuple(out)

    def counts(self) -> dict[str, int]:
        """``{"ok": n, "cooling": m}`` for ``/healthz``, which is unauthenticated.

        Counts only. A fingerprint is not secret, but it is an inventory of somebody's provider
        accounts and it belongs behind the admin API with the rest of the configuration. A key
        counts as cooling when it is out key-wide, or out for every model it has been asked for.
        """
        now = self._clock()
        cooling = 0
        for whole in self._base.keys:
            views = [v.by_fingerprint[whole.fingerprint] for v in self._views.values()]
            if whole.cooling(now) or (views and all(k.cooling(now) for k in views)):
                cooling += 1
        return {"ok": len(self._base.keys) - cooling, "cooling": cooling}
