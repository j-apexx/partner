"""Download the streaming caption model.

sherpa-onnx ships no download helper, so we fetch the release tarball ourselves.

    uv run python server/src/fetch_models.py            # the default caption model
    uv run python server/src/fetch_models.py --list     # what else is available

Models land in ``MS_CAPTION_MODEL_DIR`` (default ``models/``). The server degrades to
finals-only with a warning if the model is absent, so this is a setup step rather than a
hard prerequisite.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"


@dataclass(frozen=True)
class Model:
    name: str
    #: Download size in MB, for the progress line.
    size_mb: int
    note: str

    @property
    def url(self) -> str:
        return f"{RELEASE}/{self.name}.tar.bz2"


#: Streaming transducers usable by `captions.SherpaStreamingEngine`. All Apache-2.0 unless
#: noted. Lag figures were measured on an 8-vCPU AVX2 CPU with no GPU: they are audio-time
#: between a word being spoken and first appearing, excluding compute and network.
MODELS = {
    "x-asr-160ms": Model(
        "sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05",
        134,
        "default. ~258ms lag, RTF 0.136, punctuation + casing, en+zh",
    ),
    "x-asr-480ms": Model(
        "sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05",
        134,
        "more accurate, ~449ms lag, RTF 0.059. Drop-in swap for the above",
    ),
    "zipformer-en-20M": Model(
        "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
        44,
        "tiny and fast (RTF 0.024) but LibriSpeech-only, no punctuation or casing",
    ),
}

DEFAULT_MODEL = "x-asr-160ms"


def _report(done: int, total: int) -> None:
    if total <= 0:
        return
    pct = done * 100 // total
    sys.stderr.write(f"\r  {pct:3d}%  {done // 1048576} / {total // 1048576} MB")
    sys.stderr.flush()


def download(url: str, dest: Path) -> str:
    """Download to ``dest``, returning the SHA256 of what arrived."""
    digest = hashlib.sha256()
    with urllib.request.urlopen(url) as response:  # noqa: S310 - fixed https release URL
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        with dest.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                _report(done, total)
    sys.stderr.write("\n")
    return digest.hexdigest()


def extract(archive: Path, into: Path) -> Path:
    with tarfile.open(archive, "r:bz2") as tar:
        members = tar.getnames()
        if not members:
            raise SystemExit(f"{archive}: empty archive")
        root = Path(members[0]).parts[0]
        # Refuse anything that would escape the target directory.
        for name in members:
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise SystemExit(f"{archive}: refusing unsafe member {name!r}")
        tar.extractall(into, filter="data")
    return into / root


def fetch(key: str, model_dir: Path, force: bool = False) -> Path:
    try:
        model = MODELS[key]
    except KeyError:
        raise SystemExit(
            f"unknown model {key!r}; choose from {', '.join(MODELS)} or pass --list"
        ) from None

    target = model_dir / model.name
    if target.exists() and not force:
        print(f"already present: {target}")
        return target

    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading {model.name} ({model.size_mb} MB)\n  from {model.url}")
    with tempfile.TemporaryDirectory(dir=model_dir) as tmp:
        archive = Path(tmp) / "model.tar.bz2"
        sha = download(model.url, archive)
        print(f"  sha256 {sha}")
        extracted = extract(archive, Path(tmp))
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(extracted), str(target))

    print(f"ready: {target}")
    missing = [f for f in ("tokens.txt", "decoder.onnx") if not (target / f).exists()]
    if missing:
        print(f"  warning: expected files not found: {', '.join(missing)}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="fetch_models",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("model", nargs="?", default=DEFAULT_MODEL, help=f"({DEFAULT_MODEL})")
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("MS_CAPTION_MODEL_DIR", "models"),
        help="where to put it (MS_CAPTION_MODEL_DIR, default ./models)",
    )
    parser.add_argument("--force", action="store_true", help="re-download if already present")
    parser.add_argument("--list", action="store_true", help="list known models and exit")
    args = parser.parse_args()

    if args.list:
        width = max(len(k) for k in MODELS)
        for key, model in MODELS.items():
            marker = " *" if key == DEFAULT_MODEL else "  "
            print(f"{marker} {key:<{width}}  {model.size_mb:>4} MB  {model.note}")
        return

    fetch(args.model, Path(args.model_dir), force=args.force)


if __name__ == "__main__":
    main()
