"""Login, bearer tokens, and the guards on the admin routes.

The first authentication in this server, and it exists for one reason: the answer settings and
the provider keys can now be changed over HTTP, and that is not something to leave open.

**Tokens are opaque and stored, not signed.** A login mints 256 bits from ``secrets`` and keeps
only the SHA-256. Hashing a token with argon2 would be theatre -- there is no low-entropy guess
to slow down -- and 50-100ms of deliberate CPU on *every* admin request, on the event loop that
also runs the audio path. A signed token would need no table, but then logout could not revoke,
a demoted admin would keep access until expiry, and the signing secret would be one more thing
to either persist or lose on restart.

**Both argon2 calls go off the loop.** This is the moment ``passwords.py`` was written for:
argon2id at default parameters is 50-100ms of CPU by design, and this process is also
transcribing audio in real time. ``asyncio.to_thread`` for the verify and for the rehash.

**A login is rate limited, and that is not politeness.** The endpoint is unauthenticated and
each attempt burns a core. Without a limit, a loop against it is a denial of service against
transcription for every live session -- a worse outcome than anything it could do to an account.
Hence a per-(email, peer) window *and* a semaphore, so concurrent attempts cannot claim every
core at once.

**An unknown email costs exactly what a wrong password costs.** Same 401 body, same code path,
same thread hop, verified against a throwaway hash. Anything else is a user-enumeration oracle
readable off the response time.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import secrets
import time
from collections import deque
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from passwords import hash_password, needs_rehash, verify_password
from store.control import (
    NEEDS_MIGRATION,
    NO_DATABASE,
    STORE_UNAVAILABLE,
    Account,
    ControlStore,
    IssuedToken,
)

logger = logging.getLogger(__name__)

#: 32 bytes -> a 43-character urlsafe string. Far past anything brute-forceable, and short
#: enough to paste into a header by hand.
TOKEN_BYTES = 32

#: What a 503 tells the operator, by why. Every one of these names the next command to run:
#: this is the error a new deployment hits first, and "503" alone sends people reading code.
UNAVAILABLE_HELP = {
    NO_DATABASE: (
        "this server has no database, so there is nothing to log in to and no stored "
        "configuration. Set MS_DATABASE_URL, run `uv run alembic -c server/alembic.ini "
        "upgrade head`, then create an admin with `uv run python server/src/adduser.py`."
    ),
    NEEDS_MIGRATION: (
        "the database schema does not match this build, so it is not being written to. Run "
        "`uv run alembic -c server/alembic.ini upgrade head`."
    ),
    STORE_UNAVAILABLE: "the database is configured but could not be reached.",
}


def hash_token(token: str) -> str:
    """The stored form of a bearer token."""
    return hashlib.sha256(token.encode()).hexdigest()


def new_token() -> str:
    return secrets.token_urlsafe(TOKEN_BYTES)


def error(status: int, code: str, message: str, headers: dict[str, str] | None = None):
    """An ``HTTPException`` carrying the project's ``{code, message}`` pair.

    Rather than FastAPI's ``{"detail": ...}``, so an HTTP client sees the same error shape the
    WebSocket protocol already uses, and the codes are the ones the README documents.
    """
    return HTTPException(status, detail={"code": code, "message": message}, headers=headers)


class LoginThrottle:
    """A sliding window of failures per (email, peer), plus a cap on concurrent hashing.

    In-process state, which is correct here: ``main.py`` pins uvicorn to one worker. If that
    ever changes this becomes per-worker and the limit multiplies, which is a note in the
    README rather than a reason to reach for Redis.
    """

    def __init__(
        self,
        *,
        limit: int = 5,
        window_s: float = 60.0,
        concurrency: int = 2,
        clock=time.monotonic,
    ) -> None:
        self._limit = limit
        self._window_s = window_s
        self._clock = clock
        self._failures: dict[tuple[str, str], deque[float]] = {}
        #: Bounds how many argon2 verifications can be in flight. Two, so a burst of logins
        #: cannot take the cores the transcriber needs.
        self.gate = asyncio.Semaphore(concurrency)

    def retry_after(self, key: tuple[str, str]) -> float | None:
        """Seconds to wait, or ``None`` when the attempt is allowed."""
        attempts = self._failures.get(key)
        if not attempts:
            return None
        now = self._clock()
        while attempts and now - attempts[0] > self._window_s:
            attempts.popleft()
        if len(attempts) < self._limit:
            return None
        return self._window_s - (now - attempts[0])

    def record_failure(self, key: tuple[str, str]) -> None:
        self._failures.setdefault(key, deque()).append(self._clock())

    def clear(self, key: tuple[str, str]) -> None:
        """A success forgives the failures before it, so a fat-fingered password does not lock
        somebody out of their own server for the next minute."""
        self._failures.pop(key, None)


#: A valid hash of nothing in particular, verified against when the email is unknown so that
#: path costs the same as a wrong password. Built on first use rather than at import: argon2 is
#: 50-100ms, and this module is imported by the routes and by `adduser.py`.
_dummy_hash: str | None = None


def _verify(password_hash: str | None, password: str) -> tuple[bool, str | None]:
    """``(matched, upgraded hash or None)``. Runs in a thread; see the module docstring."""
    global _dummy_hash
    if password_hash is None:
        if _dummy_hash is None:
            _dummy_hash = hash_password(secrets.token_urlsafe(16))
        verify_password(_dummy_hash, password)
        return False, None
    if not verify_password(password_hash, password):
        return False, None
    # argon2's cost parameters are expected to rise; this is where an old hash is upgraded.
    return True, hash_password(password) if needs_rehash(password_hash) else None


async def login(
    control: ControlStore,
    *,
    email: str,
    password: str,
    ttl_s: int,
    throttle: LoginThrottle | None = None,
    peer: str = "",
    now: datetime | None = None,
) -> tuple[Account, IssuedToken]:
    """Authenticate and issue a token, or raise the 401/429 the route should return."""
    now = now or datetime.now(UTC)
    key = (email.strip().lower(), peer)

    if throttle is not None:
        wait = throttle.retry_after(key)
        if wait is not None:
            raise error(
                429,
                "rate_limited",
                "too many failed logins; wait a moment and try again",
                headers={"Retry-After": str(int(wait) + 1)},
            )

    gate = throttle.gate if throttle is not None else contextlib.nullcontext()
    async with gate:
        credentials = await control.credentials_for(email)
        matched, upgraded = await asyncio.to_thread(
            _verify, credentials.password_hash if credentials else None, password
        )

    if not matched or credentials is None:
        if throttle is not None:
            throttle.record_failure(key)
        # One message for both "no such account" and "wrong password".
        raise error(401, "bad_credentials", "that email and password do not match")

    if throttle is not None:
        throttle.clear(key)
    if not credentials.account.approved:
        # After the password, never before: only someone who knows it learns that the account
        # exists and is waiting. Not 401 either -- the credentials are right.
        raise error(
            403,
            "pending_approval",
            "your account is waiting for an administrator to approve it. You can sign in once "
            "they have.",
        )
    if upgraded is not None:
        # Best effort: a failure here costs an upgrade, not a login.
        with contextlib.suppress(Exception):
            await control.store_password_hash(credentials.account.id, upgraded)

    token = new_token()
    expires_at = now + timedelta(seconds=ttl_s)
    await control.issue_token(
        credentials.account.id, token_hash=hash_token(token), expires_at=expires_at, now=now
    )
    logger.info("login: %s (%s)", credentials.account.email, credentials.account.role)
    return credentials.account, IssuedToken(token=token, expires_at=expires_at)


async def check_password(
    control: ControlStore,
    account: Account,
    password: str,
    *,
    throttle: LoginThrottle | None = None,
    peer: str = "",
) -> None:
    """Confirm a signed-in account's current password, or raise the 403/429 the route returns.

    For changing it: a token alone must not be enough to take the account over. Throttled and
    gated exactly like a login, under the same key, so this is not a second, unthrottled way to
    guess a password. 403 rather than 401: the token is fine, and a client that signs out on
    any 401 must not do so over a typo.
    """
    key = (account.email.strip().lower(), peer)
    if throttle is not None:
        wait = throttle.retry_after(key)
        if wait is not None:
            raise error(
                429,
                "rate_limited",
                "too many wrong passwords; wait a moment and try again",
                headers={"Retry-After": str(int(wait) + 1)},
            )
    gate = throttle.gate if throttle is not None else contextlib.nullcontext()
    async with gate:
        credentials = await control.credentials_for(account.email)
        matched, _ = await asyncio.to_thread(
            _verify, credentials.password_hash if credentials else None, password
        )
    if not matched:
        if throttle is not None:
            throttle.record_failure(key)
        raise error(403, "wrong_password", "your current password is not right")
    if throttle is not None:
        throttle.clear(key)


# ------------------------------------------------------------------ dependencies
#
# The first `Depends` in this server. Worth the exception: these run before three different
# handlers and the alternative is the same six lines at the top of each.


def control_store(request: Request) -> ControlStore:
    """The control plane, or a 503 that says what to do about it."""
    control = request.app.state.control
    if not control.available:
        reason = control.unavailable_reason or NO_DATABASE
        # 503 rather than 404: the route exists, the capability does not -- the same
        # "configured or not" axis /healthz already reports `null` on.
        raise error(503, reason, UNAVAILABLE_HELP.get(reason, "the database is unavailable"))
    return control


def bearer_token(request: Request) -> str:
    """The presented token, or a 401.

    Parsed by hand rather than with ``fastapi.security.HTTPBearer`` so the failure carries this
    project's ``{code, message}`` body instead of FastAPI's ``{"detail": ...}``.
    """
    header = request.headers.get("authorization", "")
    scheme, _, raw = header.partition(" ")
    token = raw.strip()
    if scheme.lower() != "bearer" or not token:
        raise error(
            401,
            "not_authenticated",
            "send `Authorization: Bearer <token>` from POST /v1/auth/login",
        )
    return token


async def current_account(
    request: Request, control: Annotated[ControlStore, Depends(control_store)]
) -> Account:
    """Whoever presented the bearer token, or a 401."""
    account = await control.account_for_token(hash_token(bearer_token(request)))
    if account is None:
        # Expired, revoked and never-existed are one answer on purpose: distinguishing them
        # tells a caller which tokens were real.
        raise error(401, "not_authenticated", "that token is not valid; log in again")
    return account


async def require_admin(account: Annotated[Account, Depends(current_account)]) -> Account:
    """Reading the configuration is for any account; changing it is not."""
    if not account.is_admin:
        raise error(403, "forbidden", "this needs an admin account")
    return account


async def require_prompt_sets(account: Annotated[Account, Depends(current_account)]) -> Account:
    """Prompt sets are part of the Pro and Max plans. An admin is held to its plan too."""
    if not account.has_prompt_sets:
        raise error(
            403,
            "plan_required",
            "prompt sets are part of the Pro and Max plans. An administrator can change your plan.",
        )
    return account


async def require_coach(account: Annotated[Account, Depends(current_account)]) -> Account:
    """The Interview Coach is part of the Max plan. An admin is held to its plan too."""
    if not account.has_coach:
        raise error(
            403,
            "plan_required",
            "the Interview Coach is part of the Max plan. An administrator can change your plan.",
        )
    return account


#: The guards as annotations, which is both the current FastAPI idiom and the form that
#: does not put a function call in a default argument. Routes declare these and nothing else.
ControlDep = Annotated[ControlStore, Depends(control_store)]
AccountDep = Annotated[Account, Depends(current_account)]
AdminDep = Annotated[Account, Depends(require_admin)]
PromptSetsDep = Annotated[Account, Depends(require_prompt_sets)]
CoachDep = Annotated[Account, Depends(require_coach)]
