"""Create the database in MS_DATABASE_URL if it does not exist. Run from the repo root.

uv run python server/src/createdb.py
"""

from __future__ import annotations

import asyncio
import sys

import asyncpg
from sqlalchemy.engine import make_url

from config import Settings


async def run() -> int:
    settings = Settings()
    if not settings.database_url:
        print(
            "MS_DATABASE_URL is not set, so there is no database to create.\n"
            "Set it in server/.env, for example:\n"
            "  MS_DATABASE_URL=postgresql://meeting:meeting@127.0.0.1:5432/meeting_support",
            file=sys.stderr,
        )
        return 2

    url = make_url(settings.database_url)
    name = url.database
    if not name:
        print("MS_DATABASE_URL names no database", file=sys.stderr)
        return 2
    connect = {
        "host": url.host,
        "port": url.port,
        "user": url.username,
        "password": url.password,
        "timeout": settings.db_connect_timeout_s,
    }

    # Try the target first: the role may not be allowed into the maintenance database.
    try:
        conn = await asyncpg.connect(database=name, **connect)
    except asyncpg.InvalidCatalogNameError:
        pass
    except (OSError, asyncpg.PostgresError) as exc:
        print(f"cannot connect to {settings.database_url_safe()}: {exc}", file=sys.stderr)
        return 1
    else:
        await conn.close()
        print(f"database {name} exists")
        return 0

    for maintenance in ("postgres", "template1"):
        try:
            conn = await asyncpg.connect(database=maintenance, **connect)
            break
        except asyncpg.InvalidCatalogNameError:
            continue
    else:
        print("could not reach a maintenance database (postgres or template1)", file=sys.stderr)
        return 1

    try:
        quoted = '"' + name.replace('"', '""') + '"'
        await conn.execute(f"CREATE DATABASE {quoted}")
    except asyncpg.InsufficientPrivilegeError:
        print(
            f"role {url.username} may not create databases. As a superuser, run:\n"
            f"  createdb -O {url.username} {name}",
            file=sys.stderr,
        )
        return 1
    finally:
        await conn.close()
    print(f"created database {name}")
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(run()))


if __name__ == "__main__":
    main()
