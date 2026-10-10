"""Entry point for the meeting-support CLI client.

    uv run python client_cli/src/main.py

Running the file puts its own directory on ``sys.path``, which is what makes the sibling
modules (``cli``, ``stream``, ``audio``, ...) importable by bare name.
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))

# Whisper emits curly quotes, em dashes and non-Latin script. The Windows console is cp1252 by
# default, where writing those raises UnicodeEncodeError mid-transcript.
os.environ.setdefault("PYTHONUTF8", "1")


def main() -> int:
    from cli import main as cli_main
    from render import configure_stdout

    configure_stdout()
    return cli_main()


if __name__ == "__main__":
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    sys.exit(main())
