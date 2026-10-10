"""Latency benchmark for the transcription backend.

The right ``MS_WHISPER_COMPUTE_TYPE`` is a property of the host, not a universal default.
``int8`` is usually the fastest choice, but only where the CPU has VNNI (AVX-512 / AMX); on an
AVX2-only machine the int8 GEMM falls back to a slower path and the requantisation overhead can
make ``int8_float32`` or even ``float32`` win. The only way to know is to measure.

    uv run python server/src/bench.py --audio meeting.wav

Note the shape of the result, not just the numbers: whisper always pads the encoder input to a
30-second window, so a 2-second utterance costs nearly as much as a 10-second one. Per-utterance
latency is dominated by a near-constant encoder pass.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
import wave
from dataclasses import dataclass

import numpy as np

from meeting_protocol import SAMPLE_RATE
from transcriber import FasterWhisperTranscriber, pcm_to_float32


@dataclass
class Row:
    model: str
    compute_type: str
    beam: int
    duration: float
    concurrency: int
    p50: float
    p95: float
    wall: float

    @property
    def rtf(self) -> float:
        """Real-time factor: below 1.0 means the model keeps up with a single stream."""
        return self.p50 / self.duration if self.duration else 0.0


def load_audio(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wav:
        if wav.getnchannels() != 1 or wav.getframerate() != SAMPLE_RATE:
            raise SystemExit(
                f"{path}: expected 16 kHz mono 16-bit WAV; convert it with\n"
                f"  ffmpeg -i {path} -ac 1 -ar 16000 -c:a pcm_s16le bench.wav"
            )
        if wav.getsampwidth() != 2:
            raise SystemExit(f"{path}: expected 16-bit PCM")
        return pcm_to_float32(wav.readframes(wav.getnframes()))


def percentile(values: list[float], pct: float) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100)[int(pct) - 1]


async def measure(
    transcriber: FasterWhisperTranscriber,
    audio: np.ndarray,
    *,
    concurrency: int,
    repeat: int,
    language: str | None,
) -> tuple[list[float], float]:
    latencies: list[float] = []
    started = time.monotonic()
    for _ in range(repeat):
        batch_start = time.monotonic()
        await asyncio.gather(
            *(transcriber.transcribe(audio, language=language) for _ in range(concurrency))
        )
        # Per-call latency inside a concurrent batch is what a user actually waits.
        latencies.append(time.monotonic() - batch_start)
    return latencies, time.monotonic() - started


async def run(args: argparse.Namespace) -> None:
    full = load_audio(args.audio)
    rows: list[Row] = []

    for model in args.models:
        for compute_type in args.compute_types:
            for beam in args.beams:
                transcriber = FasterWhisperTranscriber(
                    model_size=model,
                    device=args.device,
                    compute_type=compute_type,
                    cpu_threads=args.cpu_threads,
                    num_workers=max(args.concurrency),
                    beam_size=beam,
                    temperatures=[0.0],
                )
                print(f"loading {model} / {compute_type} / beam {beam} ...", flush=True)
                try:
                    await transcriber.load_async()
                except Exception as exc:  # unsupported compute type on this device
                    print(f"  skipped: {exc}", flush=True)
                    continue
                # One untimed call so the first-call allocations do not skew the numbers.
                await transcriber.transcribe(full[:SAMPLE_RATE], language=args.language)

                for duration in args.durations:
                    audio = full[: int(duration * SAMPLE_RATE)]
                    if audio.size < SAMPLE_RATE // 2:
                        continue
                    for concurrency in args.concurrency:
                        latencies, wall = await measure(
                            transcriber,
                            audio,
                            concurrency=concurrency,
                            repeat=args.repeat,
                            language=args.language,
                        )
                        rows.append(
                            Row(
                                model=model,
                                compute_type=compute_type,
                                beam=beam,
                                duration=duration,
                                concurrency=concurrency,
                                p50=statistics.median(latencies),
                                p95=percentile(latencies, 95),
                                wall=wall,
                            )
                        )
                        print(f"  {rows[-1]}", flush=True)
                transcriber.shutdown()

    print()
    header = (
        f"{'model':<10}{'compute':<14}{'beam':>5}{'audio':>7}"
        f"{'conc':>6}{'p50':>8}{'p95':>8}{'rtf':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in sorted(rows, key=lambda r: (r.duration, r.concurrency, r.p50)):
        print(
            f"{row.model:<10}{row.compute_type:<14}{row.beam:>5}{row.duration:>6.1f}s"
            f"{row.concurrency:>6}{row.p50:>7.2f}s{row.p95:>7.2f}s{row.rtf:>7.2f}"
        )
    if rows:
        best = min(rows, key=lambda r: r.p50)
        print(
            f"\nfastest configuration: MS_WHISPER_MODEL={best.model} "
            f"MS_WHISPER_COMPUTE_TYPE={best.compute_type} MS_BEAM_SIZE={best.beam}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="bench",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--audio", required=True, help="16 kHz mono 16-bit WAV of real speech")
    parser.add_argument("--models", default="small", help="comma-separated model sizes")
    parser.add_argument(
        "--compute-types",
        default="int8,int8_float32,float32",
        help="comma-separated CTranslate2 compute types",
    )
    parser.add_argument("--beams", default="1,5", help="comma-separated beam sizes")
    parser.add_argument(
        "--durations", default="2,5,10", help="comma-separated utterance lengths in seconds"
    )
    parser.add_argument("--concurrency", default="1,2", help="comma-separated concurrent calls")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--language", default="en")
    args = parser.parse_args()

    args.models = [s.strip() for s in args.models.split(",") if s.strip()]
    args.compute_types = [s.strip() for s in args.compute_types.split(",") if s.strip()]
    args.beams = [int(s) for s in args.beams.split(",") if s.strip()]
    args.durations = [float(s) for s in args.durations.split(",") if s.strip()]
    args.concurrency = [int(s) for s in args.concurrency.split(",") if s.strip()]

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
