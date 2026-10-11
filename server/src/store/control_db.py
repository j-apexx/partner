"""The control plane against Postgres: the config row, accounts and tokens.

Shares the engine ``Database`` already owns -- one pool, one ``pool_pre_ping``, one
``statement_timeout``, one revision check. A second engine for the admin API would duplicate all
four and, worse, duplicate the notion of "the store is unusable", which is the part that must
not drift.

Every write to the config row is a single statement with ``RETURNING``, never
read-modify-write. Two admins editing different settings at the same moment is not a far-fetched
case for a config API, and the loser of a read-modify-write race does not fail -- it silently
reverts the other's change. ``jsonb ||`` and ``jsonb - key`` do the merge inside Postgres, and
the caller applies the row that came back.

Unlike ``db.py``, these run inside an HTTP request rather than the background writer, and they
are allowed to raise: see ``control.py``.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import ARRAY, Text, cast, delete, select, text, update
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from store.control import Account, Credentials, StoredLlmConfig
from store.models import AuthToken, LlmConfig, User

logger = logging.getLogger(__name__)

#: The single row's primary key. Pinned by a CHECK in the schema.
CONFIG_ID = 1


class PostgresControlStore:
    """Reads and writes behind the admin API."""

    available = True
    unavailable_reason = None

    def __init__(self, engine: AsyncEngine) -> None:
        self._session = async_sessionmaker(engine, expire_on_commit=False)

    # ------------------------------------------------------------------ configuration

    async def load_llm_config(self) -> StoredLlmConfig | None:
        async with self._session() as session:
            row = (
                await session.execute(
                    select(LlmConfig, User.email)
                    .outerjoin(User, LlmConfig.updated_by == User.id)
                    .where(LlmConfig.id == CONFIG_ID)
                )
            ).first()
        if row is None:
            return None
        config, email = row
        return _stored(config, email)

    async def patch_llm_config(
        self,
        overrides: dict[str, Any],
        *,
        by: uuid.UUID | None,
        now: datetime | None = None,
    ) -> StoredLlmConfig:
        return await self._write(overrides_patch=overrides, by=by, now=now)

    async def clear_llm_overrides(
        self, fields: list[str] | None = None, *, by: uuid.UUID | None, now: datetime | None = None
    ) -> StoredLlmConfig:
        return await self._write(remove=fields, remove_all=fields is None, by=by, now=now)

    async def set_provider_keys(
        self,
        field_name: str,
        keys: list[str],
        *,
        by: uuid.UUID | None,
        now: datetime | None = None,
    ) -> StoredLlmConfig:
        return await self._write(keys_patch={field_name: keys}, by=by, now=now)

    async def _write(
        self,
        *,
        by: uuid.UUID | None,
        now: datetime | None = None,
        overrides_patch: dict[str, Any] | None = None,
        keys_patch: dict[str, list[str]] | None = None,
        remove: list[str] | None = None,
        remove_all: bool = False,
    ) -> StoredLlmConfig:
        """One upsert covering every shape of edit, so they cannot diverge.

        ``now`` is bound from Python rather than ``now()``, which is this schema's rule for
        every timestamp (see ``models.py``) and here also means a test can pin it.
        """
        now = now or datetime.now(UTC)
        overrides_expr = LlmConfig.overrides
        keys_expr = LlmConfig.api_keys
        if remove_all:
            # An empty object rather than a DELETE: the row carries who cleared it and when,
            # which is the one thing an operator asks after an unexpected change.
            overrides_expr = _EMPTY
            keys_expr = _EMPTY
        if remove:
            # `jsonb - text[]` drops each named key, and is a no-op for one that is not there,
            # which is what makes DELETE idempotent with no prior SELECT. The cast is required:
            # `jsonb - text` means something else (and `- integer` something else again).
            names = cast(remove, ARRAY(Text))
            overrides_expr = overrides_expr.op("-", return_type=JSONB)(names)
            keys_expr = keys_expr.op("-", return_type=JSONB)(names)
        if overrides_patch:
            overrides_expr = overrides_expr.op("||", return_type=JSONB)(
                cast(overrides_patch, JSONB)
            )
        if keys_patch:
            keys_expr = keys_expr.op("||", return_type=JSONB)(cast(keys_patch, JSONB))

        statement = (
            insert(LlmConfig)
            .values(
                id=CONFIG_ID,
                overrides=overrides_patch or {},
                api_keys=keys_patch or {},
                updated_at=now,
                updated_by=by,
            )
            .on_conflict_do_update(
                index_elements=["id"],
                set_={
                    "overrides": overrides_expr,
                    "api_keys": keys_expr,
                    "updated_at": now,
                    "updated_by": by,
                },
            )
            .returning(LlmConfig)
        )
        async with self._session() as session, session.begin():
            config = (await session.execute(statement)).scalar_one()
            email = None
            if config.updated_by is not None:
                email = await session.scalar(select(User.email).where(User.id == config.updated_by))
            return _stored(config, email)

    # ------------------------------------------------------------------ accounts and tokens

    async def credentials_for(self, email: str) -> Credentials | None:
        async with self._session() as session:
            user = await session.scalar(select(User).where(User.email == email.strip().lower()))
        if user is None:
            return None
        return Credentials(account=_account(user), password_hash=user.password_hash)

    async def store_password_hash(self, user_id: uuid.UUID, password_hash: str) -> None:
        async with self._session() as session, session.begin():
            await session.execute(
                update(User).where(User.id == user_id).values(password_hash=password_hash)
            )

    async def issue_token(
        self,
        user_id: uuid.UUID,
        *,
        token_hash: str,
        expires_at: datetime,
        now: datetime | None = None,
    ) -> None:
        now = now or datetime.now(UTC)
        async with self._session() as session, session.begin():
            session.add(
                AuthToken(
                    user_id=user_id,
                    token_hash=token_hash,
                    created_at=now,
                    expires_at=expires_at,
                )
            )

    async def account_for_token(
        self, token_hash: str, *, now: datetime | None = None
    ) -> Account | None:
        now = now or datetime.now(UTC)
        async with self._session() as session, session.begin():
            user = await session.scalar(
                select(User)
                .join(AuthToken, AuthToken.user_id == User.id)
                .where(AuthToken.token_hash == token_hash, AuthToken.expires_at > now)
            )
            if user is None:
                return None
            # Not for authorisation -- it is how an operator tells a live session from an
            # abandoned one. One cheap UPDATE on an indexed equality.
            await session.execute(
                update(AuthToken).where(AuthToken.token_hash == token_hash).values(last_used_at=now)
            )
            return _account(user)

    async def revoke_token(self, token_hash: str) -> None:
        async with self._session() as session, session.begin():
            await session.execute(delete(AuthToken).where(AuthToken.token_hash == token_hash))

    async def prune_expired_tokens(self, *, now: datetime | None = None) -> int:
        """Housekeeping, called at startup. Expired tokens authenticate nobody, but a table
        that only grows is a table somebody eventually has to explain."""
        now = now or datetime.now(UTC)
        async with self._session() as session, session.begin():
            result = await session.execute(delete(AuthToken).where(AuthToken.expires_at <= now))
            return result.rowcount or 0


#: `'{}'::jsonb`, for the clear-everything path.
_EMPTY = text("'{}'::jsonb")


def _stored(config: LlmConfig, email: str | None) -> StoredLlmConfig:
    return StoredLlmConfig(
        overrides=dict(config.overrides or {}),
        api_keys={k: list(v or []) for k, v in (config.api_keys or {}).items()},
        updated_at=config.updated_at,
        updated_by=email,
    )


def _account(user: User) -> Account:
    return Account(id=user.id, email=user.email, name=user.name, role=user.role)
