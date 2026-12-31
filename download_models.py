#!/usr/bin/env python3
"""Download the Teto RVC v2 model and its helper models, then convert them to MLX safetensors.

Fetches five files from Hugging Face, checks each SHA-256, and converts them with
tetovox.convert into the safetensors the app loads:

    models/teto/KasaneTeto.index
    models/teto/teto.safetensors          (from KasaneTeto.pth)
    models/contentvec/contentvec.safetensors  (from pytorch_model.bin + config.json)
    models/rmvpe/rmvpe.safetensors        (from rmvpe.pt)

Downloads resume if interrupted, and already-verified files are skipped.

Usage:
    uv run download_models.py
    uv run download_models.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

HF = "https://huggingface.co"
USER_AGENT = "TetoVoxMLX-model-downloader/1.0"


@dataclass(frozen=True)
class Asset:
    path: str
    url: str
    size: int
    sha256: str

    def dest(self, models_dir: Path) -> Path:
        return models_dir / self.path


ASSETS = [
    Asset(
        "teto/KasaneTeto.pth",
        f"{HF}/SinsuSquid/Kasane-Teto-UTAU-RVC-v2/resolve/main/KasaneTeto.pth",
        55_175_254,
        "33d9e22aab50840c3ff6f591da994be243ef8010a0da4213acec5a7aadd7bd39",
    ),
    Asset(
        "teto/KasaneTeto.index",
        f"{HF}/SinsuSquid/Kasane-Teto-UTAU-RVC-v2/resolve/main/KasaneTeto.index",
        134_325_099,
        "43366af5b71ce9470f6daaa340b6b15ef92b83b84319a3092c0bba37396cdfee",
    ),
    Asset(
        "contentvec/pytorch_model.bin",
        f"{HF}/lengyue233/content-vec-best/resolve/main/pytorch_model.bin",
        378_342_945,
        "d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e",
    ),
    Asset(
        "contentvec/config.json",
        f"{HF}/lengyue233/content-vec-best/resolve/main/config.json",
        1_388,
        "2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b",
    ),
    Asset(
        "rmvpe/rmvpe.pt",
        f"{HF}/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
        181_184_272,
        "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193",
    ),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} GiB"


def download(asset: Asset, models_dir: Path, force: bool) -> None:
    dest = asset.dest(models_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if not force and dest.exists():
        if dest.stat().st_size == asset.size and sha256_file(dest) == asset.sha256:
            print(f"ok    {asset.path} (already downloaded)")
            return
        print(f"stale {asset.path}; downloading again")

    part = dest.with_name(dest.name + ".part")
    if force and part.exists():
        part.unlink()

    have = part.stat().st_size if part.exists() else 0
    if have > asset.size:
        part.unlink()
        have = 0

    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"

    print(f"get   {asset.path} ({_human(asset.size)})")
    try:
        request = urllib.request.Request(asset.url, headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            if have and response.status != 206:
                have = 0
            with part.open("ab" if have else "wb") as fh:
                done = have
                started = time.monotonic()
                last = 0.0
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    now = time.monotonic()
                    if now - last >= 0.2 or done >= asset.size:
                        last = now
                        elapsed = max(now - started, 1e-6)
                        rate = (done - have) / elapsed
                        pct = 100.0 * done / asset.size if asset.size else 100.0
                        eta = (asset.size - done) / rate if rate > 0 else 0.0
                        sys.stdout.write(
                            f"\r      {pct:5.1f}%  {_human(done)} / {_human(asset.size)}"
                            f"  {_human(rate)}/s  eta {eta:4.0f}s "
                        )
                        sys.stdout.flush()
            sys.stdout.write("\n")
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and have:
            pass
        else:
            raise RuntimeError(f"download failed for {asset.url}: HTTP {exc.code}") from exc

    if part.stat().st_size != asset.size:
        raise RuntimeError(
            f"size mismatch for {asset.path}: got {part.stat().st_size}, expected {asset.size}"
        )
    digest = sha256_file(part)
    if digest != asset.sha256:
        part.unlink()
        raise RuntimeError(
            f"checksum mismatch for {asset.path}: got {digest}, expected {asset.sha256}"
        )
    part.replace(dest)
    print(f"ok    {asset.path}")


def convert(models_dir: Path, force: bool) -> None:
    from tetovox.convert import convert_hubert, convert_rmvpe, convert_rvc

    jobs = [
        (
            models_dir / "teto/KasaneTeto.pth",
            models_dir / "teto/teto.safetensors",
            lambda src, dst: convert_rvc(src, dst),
        ),
        (
            models_dir / "contentvec/pytorch_model.bin",
            models_dir / "contentvec/contentvec.safetensors",
            lambda src, dst: convert_hubert(src.parent, dst),
        ),
        (
            models_dir / "rmvpe/rmvpe.pt",
            models_dir / "rmvpe/rmvpe.safetensors",
            lambda src, dst: convert_rmvpe(src, dst),
        ),
    ]
    for src, dst, fn in jobs:
        if not src.exists():
            raise FileNotFoundError(f"missing download: {src}")
        label = dst.relative_to(models_dir)
        if (
            not force
            and dst.exists()
            and dst.stat().st_mtime >= src.stat().st_mtime
        ):
            print(f"ok    {label} (already converted)")
            continue
        print(f"conv  {label} ...", end=" ", flush=True)
        started = time.monotonic()
        fn(src, dst)
        print(f"done ({time.monotonic() - started:.1f}s, {_human(dst.stat().st_size)})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--models-dir", default=str(ROOT / "models"), help="where models live (default: ./models)"
    )
    parser.add_argument(
        "--force", action="store_true", help="re-download and reconvert everything"
    )
    args = parser.parse_args(argv)
    models_dir = Path(args.models_dir).expanduser().resolve()

    try:
        for asset in ASSETS:
            download(asset, models_dir, args.force)
        convert(models_dir, args.force)
    except KeyboardInterrupt:
        print("\ninterrupted; rerun to resume", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"models ready in {models_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
