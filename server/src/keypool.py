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
from email.utils import parsedate_to_datetime
from typing import Literal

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


class KeyPool:
    """One provider's keys, in round-robin order, with a cooldown per key."""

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
    ) -> None:
        self.provider = provider
        self._keys = [_Key(k) for k in keys]
        self._by_fingerprint = {k.fingerprint: k for k in self._keys}
        self._cooldowns: dict[KeyState, float] = {
            "rate_limited": rate_limit_cooldown_s,
            "rejected": auth_cooldown_s,
            "exhausted": quota_cooldown_s,
        }
        self._clock = clock
        self._cursor = 0
        #: So "every key is cooling" is logged once per episode rather than once per ask.
        self._warned_all_cooling = False

    def __len__(self) -> int:
        return len(self._keys)

    @property
    def keys(self) -> tuple[str, ...]:
        """The key material, in order. For comparing two configurations, not for logging."""
        return tuple(k.key for k in self._keys)

    @property
    def cooldowns(self) -> dict[KeyState, float]:
        """The configured cooldown per failure class, so a rebuild can tell it was retuned."""
        return dict(self._cooldowns)

    @property
    def fingerprints(self) -> tuple[str, ...]:
        return tuple(k.fingerprint for k in self._keys)

    def acquire(self, exclude: frozenset[str] = frozenset()) -> Lease | None:
        """The next key to try, or ``None`` when there is nothing left to try.

        ``exclude`` is the fingerprints already attempted in *this* ask, so a failover never
        hands back the key that just failed.

        When every eligible key is cooling, this returns the one whose cooldown expires soonest
        rather than nothing. A cooldown is a heuristic built out of one failed request, and the
        alternative is refusing to answer at all while somebody waits mid-interview -- so the
        pool would rather spend a request finding out it was wrong. ``None`` means every key is
        in ``exclude``, which is a real exhaustion the caller must report.
        """
        if not self._keys:
            return None
        now = self._clock()
        count = len(self._keys)
        soonest: _Key | None = None
        for offset in range(count):
            key = self._keys[(self._cursor + offset) % count]
            if key.fingerprint in exclude:
                continue
            if not key.cooling(now):
                self._cursor = (self._cursor + offset + 1) % count
                self._warned_all_cooling = False
                return Lease(key.key, key.fingerprint)
            if soonest is None or (key.cooling_until or 0) < (soonest.cooling_until or 0):
                soonest = key

        if soonest is None:
            return None
        if not self._warned_all_cooling:
            self._warned_all_cooling = True
            logger.warning(
                "every %s API key is cooling down (%d key(s)); trying %s anyway",
                self.provider,
                count,
                soonest.fingerprint,
            )
        return Lease(soonest.key, soonest.fingerprint, probe=True)

    def report_ok(self, lease: Lease) -> None:
        """This key worked. Clears its failure count, so a flaky key is not punished forever."""
        key = self._by_fingerprint.get(lease.fingerprint)
        if key is None:
            return
        key.failures = 0
        key.last_error = None
        key.state = "ok"
        key.cooling_until = None

    def report_failure(
        self,
        lease: Lease,
        code: str,
        *,
        retry_after: float | None = None,
        detail: str | None = None,
    ) -> bool:
        """Record a failure. Returns whether it was the key's fault, and so cooled it.

        The return value is what the engine's failover decision hangs off, so the taxonomy lives
        here in one place rather than as a condition at the call site.
        """
        fault = _KEY_FAULTS.get(code)
        key = self._by_fingerprint.get(lease.fingerprint)
        if fault is None or key is None:
            return False
        key.failures += 1
        key.state = fault
        key.last_error = detail or code
        cooldown = self._cooldowns[fault] if retry_after is None else retry_after
        key.cooling_until = self._clock() + min(cooldown, MAX_COOLDOWN_S)
        # A rate limit is routine and self-healing; a rejected or exhausted key needs a human,
        # so it is the louder of the two.
        log = logger.info if fault == "rate_limited" else logger.warning
        log(
            "%s key %s is %s for %.0fs: %s",
            self.provider,
            key.fingerprint,
            fault,
            min(cooldown, MAX_COOLDOWN_S),
            key.last_error,
        )
        return True

    def ready_in(self) -> float:
        """Seconds until some key is back in rotation: 0 when one is in rotation now."""
        now = self._clock()
        waits = [(k.cooling_until or now) - now if k.cooling(now) else 0.0 for k in self._keys]
        return max(0.0, min(waits)) if waits else 0.0

    def spent(self) -> bool:
        """Whether every key is out for something a short wait will not fix.

        True when each key is cooling as exhausted or rejected. A single rate-limited key among
        them means a background job is better off waiting a minute than giving up.
        """
        now = self._clock()
        return bool(self._keys) and all(
            k.cooling(now) and k.state in ("exhausted", "rejected") for k in self._keys
        )

    def clear_cooldown(self, key_fingerprint: str) -> bool:
        """Put a key back in rotation now, for an operator who has just fixed the billing."""
        key = self._by_fingerprint.get(key_fingerprint)
        if key is None:
            return False
        key.cooling_until = None
        key.state = "ok"
        key.failures = 0
        key.last_error = None
        return True

    def adopt(self, previous: KeyPool) -> None:
        """Carry health over from the pool this one replaces, by fingerprint.

        A config change that does not touch a provider's keys reuses its pool outright. This is
        for the change that *does*: adding a fourth key must not forget that the second one is
        rate limited, or the next ask walks straight back into the limit that was just recorded.
        """
        for key in self._keys:
            before = previous._by_fingerprint.get(key.fingerprint)
            if before is None:
                continue
            key.state = before.state
            key.cooling_until = before.cooling_until
            key.failures = before.failures
            key.last_error = before.last_error

    def health(self) -> tuple[KeyHealth, ...]:
        """Every key, in rotation order, with no key material."""
        now = self._clock()
        out = []
        for key in self._keys:
            cooling = key.cooling(now)
            out.append(
                KeyHealth(
                    fingerprint=key.fingerprint,
                    state=key.state,
                    cooling_for_s=round(key.cooling_until - now, 1)
                    if cooling and key.cooling_until is not None
                    else None,
                    failures=key.failures,
                    last_error=key.last_error,
                    ending=key_ending(key.key),
                )
            )
        return tuple(out)

    def counts(self) -> dict[str, int]:
        """``{"ok": n, "cooling": m}`` for ``/healthz``, which is unauthenticated.

        Counts only. A fingerprint is not secret, but it is an inventory of somebody's provider
        accounts and it belongs behind the admin API with the rest of the configuration.
        """
        now = self._clock()
        cooling = sum(1 for key in self._keys if key.cooling(now))
        return {"ok": len(self._keys) - cooling, "cooling": cooling}
