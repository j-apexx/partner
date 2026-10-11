"""Alembic environment.

Two things here are specific to this repository and worth knowing before editing.

**`server/src` is not importable by default.** The server is declared `package = false` in
`server/pyproject.toml` -- an application, not a library, whose modules import each other by
bare name because `main.py`'s own directory lands on `sys.path`. So this file reproduces that,
relative to its own `__file__` rather than via `prepend_sys_path`, which Alembic resolves
against the current working directory and which would therefore work from the repo root and
break anywhere else.

**The URL comes from `Settings`, not from `alembic.ini`.** `MS_DATABASE_URL` is the single
source of truth, which keeps the credential out of version control and means the migrations and
the server can never disagree about which database they are talking to. `Settings` has already
rewritten a bare `postgresql://` to the asyncpg driver by the time we read it, so migrations run
on the same async driver the server uses.
"""

from __future__ import annotations

import asyncio
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from config import Settings  # noqa: E402
from store.models import Base  # noqa: E402

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _database_url() -> str:
    url = Settings().database_url
    if not url:
        raise SystemExit(
            "MS_DATABASE_URL is not set, so there is no database to migrate. Set it in .env at "
            "the repository root, or in the environment:\n"
            "  export MS_DATABASE_URL=postgresql://user:pass@127.0.0.1:5432/meeting_support"
        )
    return url


def _run_migrations(connection: Connection) -> None:
    """Configure and run, synchronously, on a connection handed over by ``run_sync``.

    Both halves have to happen in here: ``context`` is module-global state that
    ``run_migrations`` reads back, so configuring in one ``run_sync`` and running in another
    would work by accident at best, and the transaction has to wrap the run.
    """
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        # Without these, autogenerate silently ignores a varchar->text change or a changed
        # server default, and the models drift away from the schema with `alembic check` clean.
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_offline() -> None:
    """Emit SQL to stdout instead of running it, for review or a DBA-gated deploy."""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def _run_async_migrations() -> None:
    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = _database_url()
    connectable = async_engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        # One connection, closed when we are done: a pool would outlive the migration and
        # hold the database open after the command has finished.
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(_run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
