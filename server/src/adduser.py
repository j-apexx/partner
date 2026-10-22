"""Create the accounts that can use the admin API.

    uv run python server/src/adduser.py --email you@example.com --name You --role admin
    uv run python server/src/adduser.py --email you@example.com --reset-password
    uv run python server/src/adduser.py --list
    uv run python server/src/adduser.py --if-none     # first admin only; prompts for the email

Run it from the repository root, like alembic: it reads the same ``.env`` the server does, and
``Settings(env_file=".env")`` resolves that against the working directory.

There is no bootstrap account and no default password -- the first admin is made here, by a
human, on purpose. Seeding one in a data migration was the alternative, and that puts a
password hash (and whoever generated it) in version control for good.

The password is never an argument: argv is visible to every process on the box and lands in
shell history. It is prompted for twice, and never echoed or logged.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import sys
from datetime import UTC, datetime

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import async_sessionmaker

from config import Settings
from passwords import MIN_PASSWORD_CHARS, hash_password
from store.db import Database, create_engine
from store.models import User


async def run(args: argparse.Namespace) -> int:
    settings = Settings()
    if not settings.database_url:
        print(
            "MS_DATABASE_URL is not set, so there is no users table to write to.\n"
            "Accounts, and the admin API they exist for, need Postgres:\n"
            "  export MS_DATABASE_URL=postgresql://user:pass@host:5432/meeting_support\n"
            "  uv run alembic -c server/alembic.ini upgrade head",
            file=sys.stderr,
        )
        return 2

    engine = create_engine(settings)
    try:
        # The same check the server makes at startup. Without it, a database that has never
        # been migrated fails here as "relation users does not exist", which sends people
        # reading SQLAlchemy tracebacks instead of running one command.
        database = Database(engine)
        await database.ping()
        if await database.applied_revision() is None:
            print(
                "this database has no schema yet. Run:\n"
                "  uv run alembic -c server/alembic.ini upgrade head",
                file=sys.stderr,
            )
            return 2

        sessions = async_sessionmaker(engine, expire_on_commit=False)
        if args.list:
            return await _list(sessions)
        if args.if_none:
            async with sessions() as session:
                if await session.scalar(select(User.id).limit(1)) is not None:
                    return 0
            print("no accounts yet -- create the first admin")
            if not args.email:
                args.email = input("email: ").strip()
                if not args.email:
                    print("an email is required", file=sys.stderr)
                    return 1
        return await _upsert(sessions, args)
    finally:
        await engine.dispose()


async def _list(sessions: async_sessionmaker) -> int:
    async with sessions() as session:
        users = (await session.scalars(select(User).order_by(User.email))).all()
    if not users:
        print("no accounts yet")
        return 0
    width = max(len(user.email) for user in users)
    for user in users:
        print(f"  {user.email:<{width}}  {user.role:<5}  {user.name}")
    return 0


async def _upsert(sessions: async_sessionmaker, args: argparse.Namespace) -> int:
    # Lowercased to match the `email = lower(email)` CHECK, which exists so that one address
    # cannot become two accounts.
    email = args.email.strip().lower()
    password = _prompt_password()
    if password is None:
        return 1
    now = datetime.now(UTC)
    # Hashing on the event loop is fine here and nowhere else: this is a one-shot CLI with no
    # audio path to stall. See the note in passwords.py.
    password_hash = hash_password(password)

    async with sessions() as session, session.begin():
        if args.reset_password:
            result = await session.execute(
                update(User)
                .where(User.email == email)
                .values(password_hash=password_hash, updated_at=now)
            )
            if not result.rowcount:
                print(f"no account for {email}", file=sys.stderr)
                return 1
            print(f"password reset for {email}")
            return 0

        statement = (
            insert(User)
            .values(
                email=email,
                name=args.name or email,
                password_hash=password_hash,
                role=args.role,
                # Made by an operator, so approved as it is made.
                approved_at=now,
                created_at=now,
                updated_at=now,
            )
            # An existing account is left exactly as it was, rather than silently having its
            # password or its role rewritten by a command that reads like a create.
            .on_conflict_do_nothing(index_elements=["email"])
            .returning(User.id)
        )
        created = (await session.execute(statement)).scalar_one_or_none()

    if created is None:
        print(
            f"{email} already exists; use --reset-password to change its password",
            file=sys.stderr,
        )
        return 1
    print(f"created {email} ({args.role})")
    return 0


def _prompt_password() -> str | None:
    first = getpass.getpass("password: ")
    if len(first) < MIN_PASSWORD_CHARS:
        print(f"use at least {MIN_PASSWORD_CHARS} characters", file=sys.stderr)
        return None
    if first != getpass.getpass("again: "):
        print("those do not match", file=sys.stderr)
        return None
    return first


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="adduser",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--email", help="the account's email address")
    parser.add_argument("--name", default="", help="display name (defaults to the email)")
    parser.add_argument(
        "--role",
        default="admin",
        choices=("admin", "user"),
        help="admin may change the configuration; user may only read it (admin)",
    )
    parser.add_argument(
        "--reset-password", action="store_true", help="set a new password for an existing account"
    )
    parser.add_argument("--list", action="store_true", help="list the accounts and exit")
    parser.add_argument(
        "--if-none",
        action="store_true",
        help="do nothing if any account exists; otherwise create one (prompting for the email)",
    )
    args = parser.parse_args()
    if not args.list and not args.if_none and not args.email:
        parser.error("--email is required (or --list, or --if-none)")
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
