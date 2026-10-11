"""The control plane's boundary: accounts, tokens, and the stored answer configuration.

``persistence.py`` is to this what the audio path is to the admin API, and the split between
them is the same one the package docstring describes: this module is dependency-free and safe
to import anywhere, while ``control_db.py`` holds the SQLAlchemy. The routes import only this.

**Unlike ``SessionRecorder``, the methods here may raise.** That is the important difference
between the two halves. A recorder is called from the audio path, where a database failure must
never be allowed to matter, so every method swallows. These are called from an HTTP request,
which can answer 503 -- and a config write that silently did nothing would be far worse than an
error, because the operator would walk away believing the model had changed.

Everything is keyed off ``available``: no database configured, a schema this build does not
match, or a store that failed to open all produce :data:`NULL_CONTROL`, whose every method
raises :class:`ControlUnavailable` with a reason the routes turn into a 503. So a server with no
``MS_DATABASE_URL`` has no admin API at all -- not a broken one -- and no login, which is the
same statement from the other end.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol


class ControlUnavailable(RuntimeError):
    """No usable control store. ``reason`` is one of the strings below."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


#: Why the control plane is unavailable, in the order an operator meets them.
NO_DATABASE = "no_database"
NEEDS_MIGRATION = "needs_migration"
STORE_UNAVAILABLE = "store_unavailable"


@dataclass(frozen=True, slots=True)
class StoredLlmConfig:
    """The ``llm_config`` row, as the rest of the server sees it.

    ``overrides`` and ``api_keys`` are separate all the way out to the API, so that the rule
    "never log the keys" has exactly one subject. Neither is validated here -- that is
    ``llm_config.validate_stored``, which runs on the way out of this boundary.
    """

    overrides: dict[str, Any] = field(default_factory=dict)
    api_keys: dict[str, list[str]] = field(default_factory=dict)
    updated_at: datetime | None = None
    #: The admin who last wrote it, by email, or ``None`` when the account has since been
    #: deleted (the column is ``ON DELETE SET NULL``) or the row was written by hand.
    updated_by: str | None = None

    def merged(self) -> dict[str, Any]:
        """One map, for the merge into ``Settings``. Never logged; it contains the keys."""
        return {**self.overrides, **self.api_keys}


@dataclass(frozen=True, slots=True)
class Account:
    """A logged-in user. Carries no password material, by construction."""

    id: uuid.UUID
    email: str
    name: str
    role: str

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


@dataclass(frozen=True, slots=True)
class Credentials:
    """An account plus the stored hash, for the login path and nowhere else."""

    account: Account
    password_hash: str


@dataclass(frozen=True, slots=True)
class IssuedToken:
    """A freshly minted bearer token. The only time the token itself exists outside a client."""

    token: str
    expires_at: datetime


class ControlStore(Protocol):
    """Reads and writes for the admin API. May raise; see the module docstring."""

    #: Whether anything here will work. False for every reason in one flag, with
    #: `unavailable_reason` saying which.
    available: bool
    unavailable_reason: str | None

    # ------------------------------------------------------------------ configuration

    async def load_llm_config(self) -> StoredLlmConfig | None:
        """The stored configuration, or ``None`` when no row has ever been written."""

    async def patch_llm_config(
        self,
        overrides: dict[str, Any],
        *,
        by: uuid.UUID | None,
        now: datetime | None = None,
    ) -> StoredLlmConfig:
        """Merge ``overrides`` into the stored map and return the whole row as it now is.

        Merge, not replace, and in one statement: two admins writing different fields at the
        same time must not lose each other's, and the caller applies what came *back* rather
        than what it sent.
        """

    async def clear_llm_overrides(
        self, fields: list[str] | None = None, *, by: uuid.UUID | None, now: datetime | None = None
    ) -> StoredLlmConfig:
        """Drop the named overrides, or every one of them when ``fields`` is ``None``."""

    async def set_provider_keys(
        self,
        field_name: str,
        keys: list[str],
        *,
        by: uuid.UUID | None,
        now: datetime | None = None,
    ) -> StoredLlmConfig:
        """Replace one provider's key list. ``field_name`` is a ``Settings`` field name."""

    # ------------------------------------------------------------------ accounts and tokens

    async def credentials_for(self, email: str) -> Credentials | None:
        """The account and stored hash for ``email``, or ``None``.

        The caller must spend the same time on ``None`` as on a wrong password; see
        ``auth.py``.
        """

    async def store_password_hash(self, user_id: uuid.UUID, password_hash: str) -> None:
        """Upgrade a stored hash whose argon2 parameters have fallen behind."""

    async def issue_token(
        self, user_id: uuid.UUID, *, token_hash: str, expires_at: datetime, now: datetime | None
    ) -> None:
        """Record a token. The token itself never reaches this layer -- only its hash."""

    async def account_for_token(
        self, token_hash: str, *, now: datetime | None = None
    ) -> Account | None:
        """Whose token this is, if it exists and has not expired."""

    async def revoke_token(self, token_hash: str) -> None:
        """Log out. Idempotent: an unknown or already-revoked token is not an error."""

    async def prune_expired_tokens(self, *, now: datetime | None = None) -> int:
        """Delete expired tokens, returning how many. Called once at startup.

        Housekeeping rather than security -- an expired token already authenticates nobody.
        But a table that only grows is a table somebody eventually has to explain.
        """


class NullControlStore:
    """What the server installs when there is no usable control plane.

    A class rather than ``None`` for the same reason as ``NullPersistence``: the call sites stay
    unconditional, and "not configured" and "configured but unusable" are the same shape to
    everything downstream -- distinguishable only by ``unavailable_reason``, which is exactly
    what the route needs to write a useful 503.
    """

    def __init__(self, reason: str = NO_DATABASE) -> None:
        self.available = False
        self.unavailable_reason = reason

    def _fail(self):
        raise ControlUnavailable(self.unavailable_reason or NO_DATABASE)

    async def load_llm_config(self) -> StoredLlmConfig | None:
        # The one method that answers instead of raising: "no database" and "no row yet" mean
        # the same thing to the startup path -- the environment applies -- and making startup
        # catch an exception for the normal case would invite catching too much.
        return None

    async def patch_llm_config(self, overrides, *, by, now=None):
        self._fail()

    async def clear_llm_overrides(self, fields=None, *, by, now=None):
        self._fail()

    async def set_provider_keys(self, field_name, keys, *, by, now=None):
        self._fail()

    async def credentials_for(self, email):
        self._fail()

    async def store_password_hash(self, user_id, password_hash):
        self._fail()

    async def issue_token(self, user_id, *, token_hash, expires_at, now):
        self._fail()

    async def account_for_token(self, token_hash, *, now=None):
        self._fail()

    async def revoke_token(self, token_hash):
        self._fail()

    async def prune_expired_tokens(self, *, now=None) -> int:
        return 0


#: One shared instance for the common case. Holds no state.
NULL_CONTROL = NullControlStore()
