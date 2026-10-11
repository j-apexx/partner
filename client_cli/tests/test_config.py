"""Client settings come from constants and flags, and from nowhere else.

The client deliberately reads no environment variables and loads no `.env`. These tests pin
that down in both directions: the constants are what a bare run uses, flags override them,
and an `MS_*` variable in the environment is ignored rather than quietly taking effect.

The second half is worth keeping. `MS_LANGUAGE` was once read as the ClientConfig field
default while argparse declared its own `--language` default, so the variable looked
supported and silently did nothing. Asserting the environment is ignored is now the honest
contract, and it cannot drift back into a half-wired override without failing here.
"""

from __future__ import annotations

import pytest

from cli import build_parser, config_from_args
from config import DEFAULT_LANGUAGE, DEFAULT_SERVER, SYSTEM_PROMPT

_MS_VARS = ("MS_SERVER", "MS_LANGUAGE", "MS_SYSTEM_PROMPT")


def config_from(argv=()):
    return config_from_args(build_parser().parse_args(list(argv)))


# ---------------------------------------------------------------- constants


def test_a_bare_run_uses_the_constants():
    config = config_from()
    assert config.server == DEFAULT_SERVER == "ws://127.0.0.1:8000/v1/stream"
    assert config.language == DEFAULT_LANGUAGE == "en"
    assert config.system_prompt is SYSTEM_PROMPT
    assert "Senior Cloud Network Engineer" in config.system_prompt


def test_the_defaults_appear_in_help():
    """A default nobody can see is a default nobody trusts."""
    help_text = build_parser().format_help()
    assert DEFAULT_SERVER in help_text
    assert f"default: {DEFAULT_LANGUAGE}" in help_text


# ---------------------------------------------------------------- flags


def test_server_flag():
    assert config_from(["--server", "ws://host:9/x"]).server == "ws://host:9/x"


def test_language_flag():
    assert config_from(["--language", "de"]).language == "de"


@pytest.mark.parametrize("value", ["auto", ""])
def test_language_auto_means_detect(value):
    assert config_from(["--language", value]).language is None


def test_ask_key_flag():
    assert config_from(["--ask-key", "a"]).ask_key == "a"


# ---------------------------------------------------------------- no ambient config


@pytest.mark.parametrize("name", _MS_VARS)
def test_an_ms_environment_variable_is_ignored(monkeypatch, name):
    monkeypatch.setenv(name, "ws://should-be-ignored/x" if name == "MS_SERVER" else "xx")
    config = config_from()
    assert config.server == DEFAULT_SERVER
    assert config.language == DEFAULT_LANGUAGE
    assert config.system_prompt is SYSTEM_PROMPT


def test_config_module_reads_no_environment_variables():
    """Guards the contract at the source, not just its effect.

    Matched against call syntax rather than bare words, so prose in the module docstring
    about *not* reading the environment does not trip it.
    """
    import inspect
    import re

    import config

    source = inspect.getsource(config)
    assert "os.environ" not in source
    assert "os.getenv" not in source
    assert re.search(r"^\s*import os\b", source, re.M) is None
    assert re.search(r"^\s*from os\b", source, re.M) is None
