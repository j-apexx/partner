"""The control plane against Postgres: the config row, accounts, tokens and the meeting record.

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
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import ARRAY, Text, cast, delete, func, select, text, tuple_, update
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import selectinload

from store.control import (
    COACH_ACTIVE_STATUSES,
    Account,
    AskRow,
    CoachEventRow,
    CoachRunRow,
    CoachRunSummary,
    ConnectionRow,
    Credentials,
    LastAdmin,
    MeetingDetail,
    MeetingOverviewRow,
    MeetingRow,
    ProfileRow,
    PromptSetRow,
    PromptSetVersionRow,
    StageRow,
    StoredLlmConfig,
    TurnRow,
    UserRow,
)
from store.models import (
    AnswerStage,
    Ask,
    AuthToken,
    CoachEvent,
    CoachRun,
    Connection,
    LlmConfig,
    Meeting,
    MeetingOverview,
    Profile,
    PromptSet,
    PromptSetVersion,
    TranscriptTurn,
    User,
)
from transcript import SOURCE_SCREEN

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
                .where(
                    AuthToken.token_hash == token_hash,
                    AuthToken.expires_at > now,
                    # A pending account is never issued a token; this keeps one that was put
                    # back to waiting from using a token it had.
                    User.approved_at.is_not(None),
                )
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

    async def revoke_tokens_for(self, user_id: uuid.UUID) -> int:
        async with self._session() as session, session.begin():
            result = await session.execute(delete(AuthToken).where(AuthToken.user_id == user_id))
            return result.rowcount or 0

    async def prune_expired_tokens(self, *, now: datetime | None = None) -> int:
        """Housekeeping, called at startup. Expired tokens authenticate nobody, but a table
        that only grows is a table somebody eventually has to explain."""
        now = now or datetime.now(UTC)
        async with self._session() as session, session.begin():
            result = await session.execute(delete(AuthToken).where(AuthToken.expires_at <= now))
            return result.rowcount or 0

    # ------------------------------------------------------------------ users

    async def list_users(self) -> list[UserRow]:
        async with self._session() as session:
            rows = (await session.execute(_users_select())).all()
        return [_user_row(user, last_login_at, active) for user, last_login_at, active in rows]

    async def create_user(
        self,
        *,
        email: str,
        name: str,
        role: str,
        password_hash: str,
        approved: bool = True,
        now: datetime | None = None,
    ) -> UserRow | None:
        now = now or datetime.now(UTC)
        statement = (
            insert(User)
            .values(
                email=email,
                name=name,
                password_hash=password_hash,
                role=role,
                approved_at=now if approved else None,
                created_at=now,
                updated_at=now,
            )
            # The unique index decides, not a prior SELECT: two creates of the same address at
            # the same moment would both pass a read-then-write check. Same reasoning, and the
            # same statement, as `adduser.py`.
            .on_conflict_do_nothing(index_elements=["email"])
            .returning(User)
        )
        async with self._session() as session, session.begin():
            user = (await session.execute(statement)).scalar_one_or_none()
            if user is None:
                return None
            # A brand-new account has no tokens, so the aggregate is known without asking.
            return _user_row(user, None, 0)

    async def update_user(
        self,
        user_id: uuid.UUID,
        *,
        name: str | None = None,
        role: str | None = None,
        password_hash: str | None = None,
        approved: bool | None = None,
        plan: str | None = None,
        now: datetime | None = None,
    ) -> UserRow | None:
        now = now or datetime.now(UTC)
        values: dict[str, object] = {"updated_at": now}
        if plan is not None:
            values["plan"] = plan
        if approved is True:
            # The first approval is the one worth keeping: approving twice is not news.
            values["approved_at"] = func.coalesce(User.approved_at, now)
        elif approved is False:
            values["approved_at"] = None
        if name is not None:
            values["name"] = name
        if role is not None:
            values["role"] = role
        if password_hash is not None:
            values["password_hash"] = password_hash

        async with self._session() as session, session.begin():
            if role == "user":
                await _refuse_to_strand_the_server(session, user_id)
            result = await session.execute(update(User).where(User.id == user_id).values(**values))
            if not result.rowcount:
                return None
            return await _one_user(session, user_id)

    async def delete_user(self, user_id: uuid.UUID) -> bool:
        async with self._session() as session, session.begin():
            await _refuse_to_strand_the_server(session, user_id)
            result = await session.execute(delete(User).where(User.id == user_id))
            return bool(result.rowcount)

    # ------------------------------------------------------------------ profiles

    async def list_profiles(self, owner_id: uuid.UUID) -> list[ProfileRow]:
        async with self._session() as session:
            profiles = (
                await session.scalars(
                    select(Profile)
                    .where(Profile.user_id == owner_id)
                    .order_by(Profile.updated_at.desc(), Profile.id)
                )
            ).all()
        return [_profile_row(profile) for profile in profiles]

    async def get_profile(self, profile_id: uuid.UUID, *, owner_id: uuid.UUID) -> ProfileRow | None:
        async with self._session() as session:
            profile = await session.scalar(
                select(Profile).where(Profile.id == profile_id, Profile.user_id == owner_id)
            )
        return None if profile is None else _profile_row(profile)

    async def create_profile(
        self, owner_id: uuid.UUID, *, title: str, content: str, now: datetime | None = None
    ) -> ProfileRow:
        now = now or datetime.now(UTC)
        profile = Profile(
            user_id=owner_id, title=title, content=content, created_at=now, updated_at=now
        )
        async with self._session() as session, session.begin():
            session.add(profile)
            await session.flush()
            return _profile_row(profile)

    async def update_profile(
        self,
        profile_id: uuid.UUID,
        *,
        owner_id: uuid.UUID,
        title: str | None = None,
        content: str | None = None,
        now: datetime | None = None,
    ) -> ProfileRow | None:
        values: dict[str, Any] = {"updated_at": now or datetime.now(UTC)}
        if title is not None:
            values["title"] = title
        if content is not None:
            values["content"] = content
        async with self._session() as session, session.begin():
            profile = await session.scalar(
                update(Profile)
                .where(Profile.id == profile_id, Profile.user_id == owner_id)
                .values(**values)
                .returning(Profile)
            )
            return None if profile is None else _profile_row(profile)

    async def delete_profile(self, profile_id: uuid.UUID, *, owner_id: uuid.UUID) -> bool:
        async with self._session() as session, session.begin():
            result = await session.execute(
                delete(Profile).where(Profile.id == profile_id, Profile.user_id == owner_id)
            )
            return bool(result.rowcount)

    # ------------------------------------------------------------------ prompt sets

    async def list_prompt_sets(self, owner_id: uuid.UUID) -> list[PromptSetRow]:
        async with self._session() as session:
            rows = (
                await session.scalars(
                    select(PromptSet)
                    .where(PromptSet.user_id == owner_id)
                    .order_by(PromptSet.updated_at.desc(), PromptSet.id)
                )
            ).all()
        return [_prompt_set_row(row) for row in rows]

    async def get_prompt_set(
        self, prompt_set_id: uuid.UUID, *, owner_id: uuid.UUID
    ) -> PromptSetRow | None:
        async with self._session() as session:
            row = await session.scalar(
                select(PromptSet).where(
                    PromptSet.id == prompt_set_id, PromptSet.user_id == owner_id
                )
            )
        return None if row is None else _prompt_set_row(row)

    async def create_prompt_set(
        self,
        owner_id: uuid.UUID,
        *,
        tag: str,
        answer_contract: str,
        quick_contract: str,
        now: datetime | None = None,
    ) -> PromptSetRow:
        now = now or datetime.now(UTC)
        row = PromptSet(
            user_id=owner_id,
            tag=tag,
            answer_contract=answer_contract,
            quick_contract=quick_contract,
            created_at=now,
            updated_at=now,
        )
        async with self._session() as session, session.begin():
            session.add(row)
            await session.flush()
            return _prompt_set_row(row)

    async def update_prompt_set(
        self,
        prompt_set_id: uuid.UUID,
        *,
        owner_id: uuid.UUID,
        tag: str | None = None,
        answer_contract: str | None = None,
        quick_contract: str | None = None,
        source: str = "manual",
        coach_run_id: uuid.UUID | None = None,
        now: datetime | None = None,
    ) -> PromptSetRow | None:
        now = now or datetime.now(UTC)
        values: dict[str, Any] = {"updated_at": now}
        if tag is not None:
            values["tag"] = tag
        if answer_contract is not None:
            values["answer_contract"] = answer_contract
        if quick_contract is not None:
            values["quick_contract"] = quick_contract
        async with self._session() as session, session.begin():
            # Locked first, so two writers to one set number their versions one after the
            # other rather than both taking the same `version_no`.
            before = await session.scalar(
                select(PromptSet)
                .where(PromptSet.id == prompt_set_id, PromptSet.user_id == owner_id)
                .with_for_update()
            )
            if before is None:
                return None
            last = await session.scalar(
                select(func.max(PromptSetVersion.version_no)).where(
                    PromptSetVersion.prompt_set_id == prompt_set_id
                )
            )
            version_no = last or 0
            if last is None:
                # The set's first recorded change: keep what it said before it.
                version_no += 1
                session.add(
                    PromptSetVersion(
                        prompt_set_id=prompt_set_id,
                        user_id=owner_id,
                        version_no=version_no,
                        tag=before.tag,
                        answer_contract=before.answer_contract,
                        quick_contract=before.quick_contract,
                        source="initial",
                        created_at=before.updated_at,
                    )
                )
            row = await session.scalar(
                update(PromptSet)
                .where(PromptSet.id == prompt_set_id, PromptSet.user_id == owner_id)
                .values(**values)
                .returning(PromptSet)
                .execution_options(populate_existing=True)
            )
            version = PromptSetVersion(
                prompt_set_id=prompt_set_id,
                user_id=owner_id,
                version_no=version_no + 1,
                tag=row.tag,
                answer_contract=row.answer_contract,
                quick_contract=row.quick_contract,
                source=source,
                coach_run_id=coach_run_id,
                created_at=now,
            )
            session.add(version)
            await session.flush()
            return replace(_prompt_set_row(row), version_id=version.id)

    async def delete_prompt_set(self, prompt_set_id: uuid.UUID, *, owner_id: uuid.UUID) -> bool:
        async with self._session() as session, session.begin():
            result = await session.execute(
                delete(PromptSet).where(
                    PromptSet.id == prompt_set_id, PromptSet.user_id == owner_id
                )
            )
            return bool(result.rowcount)

    async def list_prompt_set_versions(
        self, prompt_set_id: uuid.UUID, *, owner_id: uuid.UUID
    ) -> list[PromptSetVersionRow] | None:
        async with self._session() as session:
            owned = await session.scalar(
                select(PromptSet.id).where(
                    PromptSet.id == prompt_set_id, PromptSet.user_id == owner_id
                )
            )
            if owned is None:
                return None
            rows = (
                await session.scalars(
                    select(PromptSetVersion)
                    .where(PromptSetVersion.prompt_set_id == prompt_set_id)
                    .order_by(PromptSetVersion.version_no.desc())
                )
            ).all()
        return [_version_row(row) for row in rows]

    async def get_prompt_set_version(
        self, version_id: uuid.UUID, *, owner_id: uuid.UUID
    ) -> PromptSetVersionRow | None:
        async with self._session() as session:
            row = await session.scalar(
                select(PromptSetVersion).where(
                    PromptSetVersion.id == version_id, PromptSetVersion.user_id == owner_id
                )
            )
        return None if row is None else _version_row(row)

    # ------------------------------------------------------------------ the interview coach

    async def create_coach_run(
        self,
        owner_id: uuid.UUID,
        *,
        prompt_set_id: uuid.UUID,
        prompt_set_tag: str,
        profile_title: str,
        profile_content: str,
        transcript: str,
        baseline_answer_contract: str,
        baseline_quick_contract: str,
        options: dict,
        now: datetime | None = None,
    ) -> CoachRunRow:
        now = now or datetime.now(UTC)
        row = CoachRun(
            user_id=owner_id,
            prompt_set_id=prompt_set_id,
            prompt_set_tag=prompt_set_tag,
            status="queued",
            phase="intake",
            profile_title=profile_title,
            profile_content=profile_content,
            transcript=transcript,
            baseline_answer_contract=baseline_answer_contract,
            baseline_quick_contract=baseline_quick_contract,
            options=options,
            state={},
            usage={},
            created_at=now,
            updated_at=now,
        )
        async with self._session() as session, session.begin():
            session.add(row)
            await session.flush()
            return _coach_run_row(row)

    async def get_coach_run(
        self, run_id: uuid.UUID, *, owner_id: uuid.UUID | None = None
    ) -> CoachRunRow | None:
        query = select(CoachRun).where(CoachRun.id == run_id)
        if owner_id is not None:
            query = query.where(CoachRun.user_id == owner_id)
        async with self._session() as session:
            row = await session.scalar(query)
        return None if row is None else _coach_run_row(row)

    async def list_coach_runs(
        self, owner_id: uuid.UUID, *, limit: int = 100
    ) -> list[CoachRunSummary]:
        async with self._session() as session:
            rows = (
                await session.execute(
                    select(
                        CoachRun.id,
                        CoachRun.prompt_set_id,
                        CoachRun.prompt_set_tag,
                        CoachRun.status,
                        CoachRun.phase,
                        CoachRun.profile_title,
                        CoachRun.state["summary"],
                        CoachRun.error,
                        CoachRun.applied_version_id,
                        CoachRun.created_at,
                        CoachRun.updated_at,
                        CoachRun.finished_at,
                        CoachRun.options["session_id"].astext,
                    )
                    .where(CoachRun.user_id == owner_id)
                    .order_by(CoachRun.created_at.desc(), CoachRun.id)
                    .limit(limit)
                )
            ).all()
        return [
            CoachRunSummary(
                id=r[0],
                prompt_set_id=r[1],
                prompt_set_tag=r[2],
                status=r[3],
                phase=r[4],
                profile_title=r[5],
                summary=r[6] or {},
                error=r[7],
                applied_version_id=r[8],
                created_at=r[9],
                updated_at=r[10],
                finished_at=r[11],
                session_id=uuid.UUID(r[12]) if r[12] else None,
            )
            for r in rows
        ]

    async def list_finished_coach_runs_for_set(
        self, prompt_set_id: uuid.UUID, *, owner_id: uuid.UUID, limit: int
    ) -> list[CoachRunRow]:
        async with self._session() as session:
            rows = (
                await session.scalars(
                    select(CoachRun)
                    .where(
                        CoachRun.prompt_set_id == prompt_set_id,
                        CoachRun.user_id == owner_id,
                        CoachRun.status == "completed",
                    )
                    .order_by(CoachRun.created_at.desc())
                    .limit(limit)
                )
            ).all()
        return [_coach_run_row(row) for row in rows]

    async def update_coach_run(
        self,
        run_id: uuid.UUID,
        *,
        status: str | None = None,
        phase: str | None = None,
        state: dict | None = None,
        usage: dict | None = None,
        error: str | None = None,
        applied_version_id: uuid.UUID | None = None,
        finished: bool = False,
        now: datetime | None = None,
    ) -> None:
        now = now or datetime.now(UTC)
        values: dict[str, Any] = {"updated_at": now}
        for name, value in (
            ("status", status),
            ("phase", phase),
            ("state", state),
            ("usage", usage),
            ("error", error),
            ("applied_version_id", applied_version_id),
        ):
            if value is not None:
                values[name] = value
        if finished:
            values["finished_at"] = now
        async with self._session() as session, session.begin():
            await session.execute(update(CoachRun).where(CoachRun.id == run_id).values(**values))

    async def delete_coach_run(self, run_id: uuid.UUID, *, owner_id: uuid.UUID) -> bool:
        async with self._session() as session, session.begin():
            result = await session.execute(
                delete(CoachRun).where(CoachRun.id == run_id, CoachRun.user_id == owner_id)
            )
            return bool(result.rowcount)

    async def count_coach_runs_since(self, owner_id: uuid.UUID, since: datetime) -> int:
        async with self._session() as session:
            return int(
                await session.scalar(
                    select(func.count())
                    .select_from(CoachRun)
                    .where(CoachRun.user_id == owner_id, CoachRun.created_at >= since)
                )
                or 0
            )

    async def interrupt_coach_runs(self, *, now: datetime | None = None) -> int:
        async with self._session() as session, session.begin():
            result = await session.execute(
                update(CoachRun)
                .where(CoachRun.status.in_(sorted(COACH_ACTIVE_STATUSES)))
                .values(status="interrupted", updated_at=now or datetime.now(UTC))
            )
            return int(result.rowcount or 0)

    async def append_coach_events(self, run_id: uuid.UUID, events: list[CoachEventRow]) -> None:
        if not events:
            return
        async with self._session() as session, session.begin():
            await session.execute(
                insert(CoachEvent)
                .values(
                    [
                        {
                            "run_id": run_id,
                            "seq": event.seq,
                            "type": event.type,
                            "payload": event.payload,
                            "at": event.at,
                        }
                        for event in events
                    ]
                )
                .on_conflict_do_nothing()
            )

    async def list_coach_events(
        self, run_id: uuid.UUID, *, after_seq: int = 0, limit: int = 10000
    ) -> list[CoachEventRow]:
        async with self._session() as session:
            rows = (
                await session.scalars(
                    select(CoachEvent)
                    .where(CoachEvent.run_id == run_id, CoachEvent.seq > after_seq)
                    .order_by(CoachEvent.seq)
                    .limit(limit)
                )
            ).all()
        return [
            CoachEventRow(seq=row.seq, type=row.type, payload=row.payload, at=row.at)
            for row in rows
        ]

    # ------------------------------------------------------------------ the meeting record

    async def list_meetings(
        self,
        *,
        limit: int,
        before: tuple[datetime, uuid.UUID] | None = None,
        user_id: uuid.UUID | None = None,
        include_hidden: bool = True,
    ) -> list[MeetingRow]:
        statement = _meetings_select().limit(limit)
        if user_id is not None:
            statement = statement.where(Meeting.user_id == user_id)
        if not include_hidden:
            statement = statement.where(Meeting.hidden_at.is_(None))
        if before is not None:
            # Row comparison, which is one index condition rather than the three-way OR a
            # hand-written keyset predicate turns into.
            statement = statement.where(tuple_(Meeting.started_at, Meeting.id) < tuple_(*before))
        async with self._session() as session:
            rows = (await session.execute(statement)).all()
        return [_meeting_row(*row) for row in rows]

    async def get_meeting(self, meeting_id: uuid.UUID) -> MeetingDetail | None:
        async with self._session() as session:
            row = (
                await session.execute(_meetings_select().where(Meeting.id == meeting_id))
            ).first()
            if row is None:
                return None
            connections = (
                await session.scalars(
                    select(Connection)
                    .where(Connection.meeting_id == meeting_id)
                    .order_by(Connection.seq)
                )
            ).all()
            asks = (
                await session.scalars(
                    select(Ask)
                    .where(Ask.meeting_id == meeting_id)
                    .order_by(Ask.started_at)
                    # One extra query for every stage of the page, rather than a join that
                    # repeats each ask's transcript once per stage.
                    .options(selectinload(Ask.stages))
                )
            ).all()
        return MeetingDetail(
            meeting=_meeting_row(*row),
            connections=tuple(_connection_row(c) for c in connections),
            asks=tuple(_ask_row(ask) for ask in asks),
        )

    async def list_turns(
        self,
        meeting_id: uuid.UUID,
        *,
        limit: int,
        after_turn_no: int | None = None,
        owner_id: uuid.UUID | None = None,
    ) -> list[TurnRow]:
        statement = (
            select(TranscriptTurn)
            .where(
                TranscriptTurn.meeting_id == meeting_id,
                # Screen readings are kept in the transcript for the answer models only; the
                # session pages show what was said.
                TranscriptTurn.source != SOURCE_SCREEN,
            )
            # `turn_no` and nothing else, which is also the primary key order -- so this page
            # is an index scan and never a sort. See models.py for why no timestamp will do.
            .order_by(TranscriptTurn.turn_no)
            .limit(limit)
        )
        if after_turn_no is not None:
            statement = statement.where(TranscriptTurn.turn_no > after_turn_no)
        if owner_id is not None:
            # An EXISTS rather than a join: the page is still driven by the `transcript_turns`
            # primary key, with one indexed lookup of the meeting bolted on, so scoping the
            # read costs nothing per row.
            statement = statement.where(
                select(Meeting.id)
                .where(
                    Meeting.id == meeting_id,
                    Meeting.user_id == owner_id,
                    Meeting.hidden_at.is_(None),
                )
                .exists()
            )
        async with self._session() as session:
            turns = (await session.scalars(statement)).all()
        return [
            TurnRow(
                turn_no=turn.turn_no,
                source=turn.source,
                text=turn.text_,
                start_s=turn.start_s,
                end_s=turn.end_s,
                reason=turn.reason,
                at=turn.at,
            )
            for turn in turns
        ]

    async def delete_meeting(
        self, meeting_id: uuid.UUID, *, owner_id: uuid.UUID | None = None
    ) -> bool:
        statement = delete(Meeting).where(Meeting.id == meeting_id)
        if owner_id is not None:
            statement = statement.where(Meeting.user_id == owner_id)
        async with self._session() as session, session.begin():
            result = await session.execute(statement)
            return bool(result.rowcount)

    async def hide_meeting(
        self, meeting_id: uuid.UUID, *, owner_id: uuid.UUID, now: datetime | None = None
    ) -> bool:
        statement = (
            update(Meeting)
            .where(
                Meeting.id == meeting_id,
                Meeting.user_id == owner_id,
                Meeting.hidden_at.is_(None),
            )
            .values(hidden_at=now or func.now())
        )
        async with self._session() as session, session.begin():
            result = await session.execute(statement)
            return bool(result.rowcount)

    async def get_meeting_overview(self, meeting_id: uuid.UUID) -> MeetingOverviewRow | None:
        async with self._session() as session:
            row = await session.get(MeetingOverview, meeting_id)
        if row is None:
            return None
        return MeetingOverviewRow(
            meeting_id=row.meeting_id,
            status=row.status,
            overview=row.overview,
            error=row.error,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def put_meeting_overview(
        self,
        meeting_id: uuid.UUID,
        *,
        status: str,
        overview: dict | None = None,
        error: str | None = None,
        now: datetime | None = None,
    ) -> None:
        now = now or datetime.now(UTC)
        values = {"status": status, "overview": overview, "error": error, "updated_at": now}
        statement = (
            insert(MeetingOverview)
            .values(meeting_id=meeting_id, created_at=now, **values)
            .on_conflict_do_update(index_elements=["meeting_id"], set_=values)
        )
        try:
            async with self._session() as session, session.begin():
                await session.execute(statement)
        except IntegrityError:
            # The meeting was deleted while its overview was being written.
            logger.info("meeting %s is gone; its overview was not stored", meeting_id)


#: `'{}'::jsonb`, for the clear-everything path.
_EMPTY = text("'{}'::jsonb")


async def _refuse_to_strand_the_server(session, user_id: uuid.UUID) -> None:
    """Raise :class:`LastAdmin` if removing or demoting ``user_id`` leaves no admin.

    ``FOR UPDATE`` on the admin rows, and that is the whole point of the function: a plain
    count -- in Python or inside the statement -- lets two admins delete each other at the same
    moment, both having seen two admins, leaving a server whose provider keys and answer
    settings nobody can ever change again. Admins are a handful of rows, so the lock is free.
    """
    admins = set(
        (await session.scalars(select(User.id).where(User.role == "admin").with_for_update())).all()
    )
    if user_id in admins and len(admins) == 1:
        raise LastAdmin("this is the last admin account")


def _users_select():
    """Every account with its token activity. One query, one outer join to an aggregate."""
    tokens = (
        select(
            AuthToken.user_id.label("user_id"),
            func.max(AuthToken.created_at).label("last_login_at"),
            func.count().label("active_tokens"),
        )
        # Expired tokens are pruned at startup but not continuously, so the filter is here
        # rather than assumed: a count that includes them would report somebody as signed in
        # for as long as the row survives.
        .where(AuthToken.expires_at > func.now())
        .group_by(AuthToken.user_id)
        .subquery()
    )
    return (
        select(User, tokens.c.last_login_at, tokens.c.active_tokens)
        .outerjoin(tokens, tokens.c.user_id == User.id)
        .order_by(User.created_at, User.email)
    )


async def _one_user(session, user_id: uuid.UUID) -> UserRow | None:
    row = (await session.execute(_users_select().where(User.id == user_id))).first()
    return None if row is None else _user_row(*row)


def _meetings_select():
    """Meetings newest first, with the two counts the list shows.

    Correlated counts rather than joins with GROUP BY: each one is an index-only scan of a
    meeting's own rows (`connections_meeting_id_started_at_idx`, `asks_meeting_id_started_at_idx`),
    and a join would otherwise multiply the two counts by each other.
    """
    connections = (
        select(func.count())
        .select_from(Connection)
        .where(Connection.meeting_id == Meeting.id)
        .correlate(Meeting)
        .scalar_subquery()
    )
    asks = (
        select(func.count())
        .select_from(Ask)
        .where(Ask.meeting_id == Meeting.id)
        .correlate(Meeting)
        .scalar_subquery()
    )
    return (
        select(Meeting, User.email, connections, asks)
        .outerjoin(User, Meeting.user_id == User.id)
        # `id` breaks the tie, and is also the second half of the keyset cursor: two meetings
        # can share a `started_at`, and a page boundary inside such a pair would otherwise
        # either repeat a row or skip one.
        .order_by(Meeting.started_at.desc(), Meeting.id.desc())
    )


def _user_row(user: User, last_login_at: datetime | None, active_tokens: int | None) -> UserRow:
    return UserRow(
        id=user.id,
        email=user.email,
        name=user.name,
        role=user.role,
        created_at=user.created_at,
        updated_at=user.updated_at,
        last_login_at=last_login_at,
        active_tokens=int(active_tokens or 0),
        approved_at=user.approved_at,
        plan=user.plan,
    )


def _meeting_row(
    meeting: Meeting, user_email: str | None, connections: int, asks: int
) -> MeetingRow:
    return MeetingRow(
        id=meeting.id,
        client_session_id=meeting.client_session_id,
        user_id=meeting.user_id,
        user_email=user_email,
        started_at=meeting.started_at,
        ended_at=meeting.ended_at,
        turn_count=meeting.turn_count,
        connections=connections,
        asks=asks,
        profile_id=meeting.profile_id,
        profile_title=meeting.profile_title,
        profile_content=meeting.profile_content,
        hidden_at=meeting.hidden_at,
    )


def _profile_row(profile: Profile) -> ProfileRow:
    return ProfileRow(
        id=profile.id,
        title=profile.title,
        content=profile.content,
        created_at=profile.created_at,
        updated_at=profile.updated_at,
    )


def _prompt_set_row(row: PromptSet) -> PromptSetRow:
    return PromptSetRow(
        id=row.id,
        tag=row.tag,
        answer_contract=row.answer_contract,
        quick_contract=row.quick_contract,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _version_row(row: PromptSetVersion) -> PromptSetVersionRow:
    return PromptSetVersionRow(
        id=row.id,
        prompt_set_id=row.prompt_set_id,
        version_no=row.version_no,
        tag=row.tag,
        answer_contract=row.answer_contract,
        quick_contract=row.quick_contract,
        source=row.source,
        coach_run_id=row.coach_run_id,
        created_at=row.created_at,
    )


def _coach_run_row(row: CoachRun) -> CoachRunRow:
    return CoachRunRow(
        id=row.id,
        user_id=row.user_id,
        prompt_set_id=row.prompt_set_id,
        prompt_set_tag=row.prompt_set_tag,
        status=row.status,
        phase=row.phase,
        profile_title=row.profile_title,
        profile_content=row.profile_content,
        transcript=row.transcript,
        baseline_answer_contract=row.baseline_answer_contract,
        baseline_quick_contract=row.baseline_quick_contract,
        options=dict(row.options or {}),
        state=dict(row.state or {}),
        usage=dict(row.usage or {}),
        error=row.error,
        applied_version_id=row.applied_version_id,
        created_at=row.created_at,
        updated_at=row.updated_at,
        finished_at=row.finished_at,
    )


def _connection_row(connection: Connection) -> ConnectionRow:
    return ConnectionRow(
        id=connection.id,
        seq=connection.seq,
        started_at=connection.started_at,
        ended_at=connection.ended_at,
        client=connection.client,
        language=connection.language,
        sources=tuple(connection.sources or ()),
        whisper_model=connection.whisper_model,
        whisper_device=connection.whisper_device,
        whisper_compute_type=connection.whisper_compute_type,
        close_reason=connection.close_reason,
        audio=connection.audio,
    )


def _ask_row(ask: Ask) -> AskRow:
    return AskRow(
        id=ask.id,
        client_ask_id=ask.client_ask_id,
        question=ask.question,
        transcript=ask.transcript,
        transcript_source=ask.transcript_source,
        transcript_turns=ask.transcript_turns,
        transcript_omitted=ask.transcript_omitted,
        partials=tuple(ask.partials or ()),
        started_at=ask.started_at,
        ended_at=ask.ended_at,
        end_reason=ask.end_reason,
        quick_only=ask.quick_only,
        # Quick first, which is the order they appeared on the candidate's screen.
        stages=tuple(_stage_row(stage) for stage in sorted(ask.stages, key=_stage_order)),
    )


#: The order the stages ran in: the pre-answer, the screen analysis the answer proper waited
#: for, the answer proper, then its fallback.
_STAGE_ORDER = {"quick": 0, "screen": 1, "primary": 2, "fallback": 3}


def _stage_order(stage: AnswerStage) -> tuple[int, str]:
    return (_STAGE_ORDER.get(stage.stage, 4), stage.stage)


def _stage_row(stage: AnswerStage) -> StageRow:
    return StageRow(
        stage=stage.stage,
        provider=stage.provider,
        model=stage.model,
        key_fingerprint=stage.key_fingerprint,
        text=stage.text_,
        produced_chars=stage.produced_chars,
        received_chars=stage.received_chars,
        finish_reason=stage.finish_reason,
        reason=stage.reason,
        verdict=stage.verdict,
        clean=stage.clean,
        shown=stage.shown,
        started_at=stage.started_at,
        first_token_at=stage.first_token_at,
        ended_at=stage.ended_at,
        error_code=stage.error_code,
        error_message=stage.error_message,
        fallback_why=stage.fallback_why,
    )


def _stored(config: LlmConfig, email: str | None) -> StoredLlmConfig:
    return StoredLlmConfig(
        overrides=dict(config.overrides or {}),
        api_keys={k: list(v or []) for k, v in (config.api_keys or {}).items()},
        updated_at=config.updated_at,
        updated_by=email,
    )


def _account(user: User) -> Account:
    return Account(
        id=user.id,
        email=user.email,
        name=user.name,
        role=user.role,
        approved=user.approved_at is not None,
        plan=user.plan,
    )
