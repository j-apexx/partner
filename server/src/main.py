"""Entry point for the meeting-support server.

    uv run python server/src/main.py --port 8000

Running the file puts its own directory on ``sys.path``, which is what makes the sibling
modules (``app``, ``config``, ``session``, ...) importable by bare name.
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))

# Must happen before numpy (and therefore OpenBLAS) is imported anywhere. CTranslate2 manages
# its own thread pool from `cpu_threads`; if OpenBLAS also spawns one thread per core for the
# mel-spectrogram matmul the two pools fight over the same cores and everything gets slower.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")


def main() -> None:
    import argparse
    import logging

    import uvicorn

    from config import Settings

    settings = Settings()
    parser = argparse.ArgumentParser(
        prog="server",
        description="Meeting-support server: local live transcription over WebSockets.",
    )
    parser.add_argument("--host", default=settings.host)
    parser.add_argument("--port", type=int, default=settings.port)
    parser.add_argument("--log-level", default=settings.log_level)
    parser.add_argument("--reload", action="store_true", help="developer autoreload")
    args = parser.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    if args.reload:
        # The reloader re-imports the app in a fresh subprocess, which does not inherit the
        # script directory that Python put on our sys.path. Hand it down explicitly.
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [_HERE, *filter(None, [os.environ.get("PYTHONPATH")])]
        )

    uvicorn.run(
        "app:app_factory",
        factory=True,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        reload=args.reload,
        reload_dirs=[_HERE] if args.reload else None,
        # One process only: each worker would load its own copy of the model.
        workers=1,
        # Off by default-on: compressing raw PCM frames 25x a second buys ~nothing and burns
        # the same CPU the model needs.
        ws_per_message_deflate=False,
        ws_max_queue=64,
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    # Tolerate being started as `python -m main` or from another directory.
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    main()
