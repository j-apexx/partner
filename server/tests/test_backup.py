from __future__ import annotations

import asyncio
import json

import pytest

import backup
from config import Settings

DB = "postgresql://u:p@127.0.0.1:5432/db"


def settings(**overrides) -> Settings:
    values = dict(database_url=DB, mega_email="me@example.com", mega_password="secret", mega_keep=7)
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_backups_need_the_database_and_the_mega_account():
    assert settings().backup_enabled()
    assert not settings(mega_password="").backup_enabled()
    assert not settings(mega_email=" ").backup_enabled()
    assert not settings(database_url="").backup_enabled()
    assert not settings(backup_interval_s=0).backup_enabled()


def test_the_password_stays_out_of_the_settings_repr():
    assert "secret" not in repr(settings())


async def test_the_loop_ends_at_once_when_backups_are_off():
    await asyncio.wait_for(backup.backup_loop(settings(mega_email="")), 1)


@pytest.fixture
def script(tmp_path, monkeypatch):
    """Stands in for mega_db.py: prints the variables it was given, exits with $EXIT."""
    path = tmp_path / "fake_mega_db.py"
    path.write_text(
        "import json, os, sys\n"
        "keys = ['MS_DATABASE_URL', 'MS_MEGA_EMAIL', 'MS_MEGA_PASSWORD', 'MS_MEGA_KEEP']\n"
        "print(json.dumps({'args': sys.argv[1:], **{k: os.environ[k] for k in keys}}))\n"
        "sys.exit(int(os.environ.get('EXIT', '0')))\n"
    )
    monkeypatch.setattr(backup, "SCRIPT", path)
    return path


async def test_a_backup_gets_the_account_and_database_from_the_settings(script, caplog):
    caplog.set_level("INFO", logger="backup")
    assert await backup.run_backup(settings())
    seen = json.loads(caplog.records[-1].getMessage())
    assert seen["args"] == ["--backup"]
    assert seen["MS_MEGA_EMAIL"] == "me@example.com"
    assert seen["MS_MEGA_PASSWORD"] == "secret"
    assert seen["MS_MEGA_KEEP"] == "7"
    assert seen["MS_DATABASE_URL"].endswith("@127.0.0.1:5432/db")


async def test_a_failed_backup_is_logged_and_reported(script, caplog, monkeypatch):
    monkeypatch.setenv("EXIT", "1")
    assert not await backup.run_backup(settings())
    assert caplog.records[-1].levelname == "WARNING"
    assert "exit 1" in caplog.records[-1].getMessage()


async def test_shutdown_kills_a_backup_in_progress(tmp_path, monkeypatch):
    slow = tmp_path / "slow.py"
    slow.write_text("import time\ntime.sleep(30)\n")
    monkeypatch.setattr(backup, "SCRIPT", slow)
    task = asyncio.create_task(backup.run_backup(settings()))
    await asyncio.sleep(0.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)


def test_the_script_is_where_the_loop_looks():
    assert backup.SCRIPT.is_file(), backup.SCRIPT
