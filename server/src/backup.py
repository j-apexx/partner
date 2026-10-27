"""Database backups to Mega, every ``MS_BACKUP_INTERVAL_S`` while the server runs.

Each backup is ``scripts/mega_db.py --backup`` in a child process, not a call into it: pg_dump,
the upload and Mega's login proof of work are blocking and CPU-heavy, and this event loop also
carries live audio. The script holds a lock, so a backup started by hand (`make backup`) and
this loop never run at once.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sys
from pathlib import Path

from config import Settings

logger = logging.getLogger(__name__)

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "mega_db.py"
#: Lets the server finish starting (and load its models) before the first backup.
FIRST_DELAY_S = 60.0
#: A backup that has not finished in this long is stuck; it is killed and the next one tried.
TIMEOUT_S = 1800.0


async def backup_loop(settings: Settings) -> None:
    if not settings.backup_enabled():
        if settings.backup_interval_s > 0 and settings.database_url:
            logger.info("database backups are off: set MS_MEGA_EMAIL and MS_MEGA_PASSWORD")
        return
    logger.info(
        "backing up the database to Mega every %s",
        _minutes(settings.backup_interval_s),
    )
    await asyncio.sleep(FIRST_DELAY_S)
    while True:
        # Nothing may escape: a failed backup is logged and the next one still runs.
        try:
            await run_backup(settings)
        except Exception:
            logger.exception("database backup failed")
        await asyncio.sleep(settings.backup_interval_s)


async def run_backup(settings: Settings) -> bool:
    """One backup. Logs the script's output and returns whether it succeeded."""
    env = dict(os.environ)
    env.update(
        MS_DATABASE_URL=settings.database_url or "",
        MS_MEGA_EMAIL=settings.mega_email,
        MS_MEGA_PASSWORD=settings.mega_password.get_secret_value(),
        MS_MEGA_KEEP=str(settings.mega_keep),
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        str(SCRIPT),
        "--backup",
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), TIMEOUT_S)
    except (TimeoutError, asyncio.CancelledError) as stop:
        # Shutdown, or stuck. Killing it mid-upload is safe: Mega only lists a file once the
        # upload completes, and the previous backup is moved aside only after that.
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        await process.wait()
        if isinstance(stop, asyncio.CancelledError):
            raise
        logger.warning("database backup took over %s and was stopped", _minutes(TIMEOUT_S))
        return False
    text = output.decode(errors="replace").strip()
    if process.returncode == 0:
        logger.info("%s", text or "database backup done")
        return True
    logger.warning("database backup failed (exit %s): %s", process.returncode, text)
    return False


def _minutes(seconds: float) -> str:
    return f"{seconds / 60:g} min"
