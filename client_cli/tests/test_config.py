"""The MS_* environment overrides documented in .env.example actually take effect.

Worth testing rather than assuming: `MS_LANGUAGE` was silently dead for a while. The
ClientConfig field default read it, but argparse declared its own `--language` default and
`config_from_args` always passes that through, so the field default was never used. A flag
default and a field default reading the same variable is the trap; these tests catch it.
"""

from __future__ import annotations

import importlib

import pytest

_VARS = ("MS_SERVER", "MS_LANGUAGE")


def load(monkeypatch, **env):
    """Re-import config and cli, which read the environment at module scope."""
    for name in _VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    import config

    config = importlib.reload(config)
    import cli

    cli = importlib.reload(cli)
    return cli


@pytest.fixture(autouse=True)
def _restore_modules(monkeypatch):
    """Leave both modules reloaded from a clean environment, for other test files."""
    yield
    load(monkeypatch)


def config_from(monkeypatch, argv=(), **env):
    cli = load(monkeypatch, **env)
    return cli.config_from_args(cli.build_parser().parse_args(list(argv)))


def test_defaults_without_any_environment(monkeypatch):
    config = config_from(monkeypatch)
    assert config.server == "ws://127.0.0.1:8000/v1/stream"
    assert config.language == "en"
    assert "Senior Cloud Network Engineer" in config.system_prompt


def test_ms_server_is_honoured(monkeypatch):
    assert config_from(monkeypatch, MS_SERVER="ws://host:9/x").server == "ws://host:9/x"


def test_ms_language_is_honoured(monkeypatch):
    assert config_from(monkeypatch, MS_LANGUAGE="de").language == "de"


def test_ms_language_auto_still_means_detect(monkeypatch):
    assert config_from(monkeypatch, MS_LANGUAGE="auto").language is None


def test_the_system_prompt_is_a_constant_not_an_override(monkeypatch):
    """It is prose to be edited in config.py, not a value threaded through a shell."""
    config = config_from(monkeypatch, MS_SYSTEM_PROMPT="be brief")
    assert config.system_prompt != "be brief"
    assert "Senior Cloud Network Engineer" in config.system_prompt


@pytest.mark.parametrize(
    ("flag", "value", "attr", "env"),
    [
        (["--server", "ws://flag:1/x"], "ws://flag:1/x", "server", {"MS_SERVER": "ws://env:2/x"}),
        (["--language", "fr"], "fr", "language", {"MS_LANGUAGE": "de"}),
    ],
)
def test_a_flag_beats_the_environment(monkeypatch, flag, value, attr, env):
    assert getattr(config_from(monkeypatch, argv=flag, **env), attr) == value
