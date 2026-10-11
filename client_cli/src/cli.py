"""Command line entry point."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import signal
import sys

from audio import AudioSourceError, has_hardware_capture, list_devices
from config import DEFAULT_SERVER, ClientConfig
from render import make_renderer
from stream import TranscriptionClient

logger = logging.getLogger(__name__)

EPILOG = """\
examples:
  uv run python client_cli/src/main.py                  capture mic + meeting audio
  uv run python client_cli/src/main.py --list-devices   show capture devices and exit
  uv run python client_cli/src/main.py --no-mic         only the other participants
  uv run python client_cli/src/main.py --wav-speaker meeting.wav   replay a file (testing)

note:
  For a clean transcript, use headphones. On laptop speakers your microphone also hears the
  other participants, so the same sentence can show up as both "They:" and "You:".
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="client_cli",
        description="Live transcription of your microphone and the meeting audio.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--server", default=DEFAULT_SERVER, help=f"server WebSocket URL (default: {DEFAULT_SERVER})"
    )
    parser.add_argument(
        "--language",
        default="en",
        help="language code, or 'auto' to detect (slower, and can flip between utterances)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "soundcard", "portaudio", "wav"),
        default="auto",
        help="capture backend (default: auto, which tries soundcard then portaudio)",
    )
    parser.add_argument(
        "--frame-ms", type=int, default=40, help="audio frame size sent to the server"
    )

    sources = parser.add_argument_group("sources")
    sources.add_argument("--no-mic", action="store_true", help="do not capture the microphone")
    sources.add_argument(
        "--no-speaker", action="store_true", help="do not capture the meeting audio"
    )
    sources.add_argument("--mic-device", help="input device name (substring match)")
    sources.add_argument("--speaker-device", help="output device to capture the loopback of")
    sources.add_argument("--list-devices", action="store_true", help="list devices and exit")

    testing = parser.add_argument_group("offline testing")
    testing.add_argument("--wav-mic", help="replay this WAV file as the microphone")
    testing.add_argument("--wav-speaker", help="replay this WAV file as the meeting audio")
    testing.add_argument("--wav-loop", action="store_true", help="replay the files on a loop")
    testing.add_argument(
        "--mic-delay", type=float, default=0.0, help="delay the mic replay by N seconds"
    )
    testing.add_argument(
        "--mic-gain", type=float, default=1.0, help="scale the mic replay (simulates echo)"
    )
    testing.add_argument(
        "--record-raw", metavar="DIR", help="also write the captured 16 kHz mono audio here"
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--plain", action="store_true", help="plain lines only, no live region (pipe-friendly)"
    )
    output.add_argument("-v", "--verbose", action="store_true", help="debug logging to stderr")
    return parser


def config_from_args(args: argparse.Namespace) -> ClientConfig:
    return ClientConfig(
        server=args.server,
        language=None if args.language in ("auto", "") else args.language,
        backend=args.backend,
        frame_ms=args.frame_ms,
        enable_mic=not args.no_mic,
        enable_speaker=not args.no_speaker,
        mic_device=args.mic_device,
        speaker_device=args.speaker_device,
        wav_mic=args.wav_mic,
        wav_speaker=args.wav_speaker,
        wav_loop=args.wav_loop,
        mic_delay=args.mic_delay,
        mic_gain=args.mic_gain,
        plain=args.plain,
        record_dir=args.record_raw,
        verbose=args.verbose,
    )


def _show_devices(backend: str) -> int:
    try:
        groups = list_devices("auto" if backend == "wav" else backend)
    except AudioSourceError as exc:
        print(f"cannot list devices: {exc}", file=sys.stderr)
        if not has_hardware_capture():
            print(
                "On this platform, replay files instead: --wav-mic FILE --wav-speaker FILE",
                file=sys.stderr,
            )
        return 1
    for title, items in groups.items():
        print(f"\n{title}:")
        for item in items or ["  (none)"]:
            print(f"  {item}")
    print()
    return 0


async def _run(config: ClientConfig) -> int:
    renderer = make_renderer(config.plain)
    client = TranscriptionClient(config, renderer)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, AttributeError):
            # Windows' proactor loop does not support add_signal_handler; KeyboardInterrupt
            # from the default handler is caught in main() instead.
            loop.add_signal_handler(sig, client.request_shutdown)

    code = await client.run()
    if config.verbose:
        stats = client.stats
        rtt = f"{stats.rtt * 1000:.0f}ms" if stats.rtt else "unknown"
        print(
            f"[{stats.finals} finals, {stats.partials} captions, "
            f"{stats.reconnects} reconnects, {stats.dropped_frames} frames dropped, "
            f"network round-trip {rtt}]",
            file=sys.stderr,
        )
    return code


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    if args.list_devices:
        return _show_devices(args.backend)

    if not 10 <= args.frame_ms <= 100:
        print("--frame-ms must be between 10 and 100", file=sys.stderr)
        return 2

    config = config_from_args(args)
    if not config.sources():
        print("nothing to do: both --no-mic and --no-speaker were given", file=sys.stderr)
        return 2

    try:
        return asyncio.run(_run(config))
    except KeyboardInterrupt:
        return 130
