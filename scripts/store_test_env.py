"""Print the exports that let the store tests run against this machine's Postgres and Redis.

Used by `make test` and `make test-integration`:

    eval "$(uv run python scripts/store_test_env.py server/.env)"

The store tests truncate every table in the database they are given, so it is never the real
one: it is `<name>_test` on the same server, created if missing, and only when that server is
on this machine. Redis gets database 15 (14 if the real one is 15); the tests only touch the
keys of meetings they create.

MS_TEST_DATABASE_URL and MS_TEST_REDIS_URL, when already set, win. Prints nothing, and says why
on stderr, when there is nothing local to test against; the store tests are then skipped.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy.engine import make_url

LOCAL = {"127.0.0.1", "localhost", "::1"}
CREATEDB = Path(__file__).resolve().parents[1] / "server" / "src" / "createdb.py"


def skip(why: str) -> None:
    print(f"store tests skipped: {why}", file=sys.stderr)
    sys.exit(0)


def read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    return values


def main() -> None:
    if os.environ.get("MS_TEST_DATABASE_URL") and os.environ.get("MS_TEST_REDIS_URL"):
        return
    env_file = Path(sys.argv[1] if len(sys.argv) > 1 else "server/.env")
    values = read_env_file(env_file)
    database = os.environ.get("MS_DATABASE_URL") or values.get("MS_DATABASE_URL")
    redis = os.environ.get("MS_REDIS_URL") or values.get("MS_REDIS_URL")
    if not database or not redis:
        skip(f"MS_DATABASE_URL and MS_REDIS_URL are not both set in {env_file}")

    real_db = make_url(database)
    if real_db.host not in LOCAL or not real_db.database:
        skip("the database is not on this machine; set MS_TEST_DATABASE_URL to test against it")
    test_db = real_db.set(database=f"{real_db.database}_test")

    real_redis = urlsplit(redis)
    if real_redis.hostname not in LOCAL:
        skip("Redis is not on this machine; set MS_TEST_REDIS_URL to test against it")
    real_index = int(real_redis.path.lstrip("/") or 0)
    test_redis = urlunsplit(real_redis._replace(path=f"/{14 if real_index == 15 else 15}"))

    test_db_url = test_db.render_as_string(hide_password=False)
    created = subprocess.run(
        [sys.executable, str(CREATEDB)],
        env={**os.environ, "MS_DATABASE_URL": test_db_url},
        capture_output=True,
        text=True,
    )
    if created.returncode != 0:
        skip(f"could not create {test_db.database}: {created.stderr.strip()}")

    print(
        f"store tests: database {test_db.database}, Redis db {urlsplit(test_redis).path[1:]}",
        file=sys.stderr,
    )
    print(f"export MS_TEST_DATABASE_URL={shlex.quote(test_db_url)}")
    print(f"export MS_TEST_REDIS_URL={shlex.quote(test_redis)}")


if __name__ == "__main__":
    main()
