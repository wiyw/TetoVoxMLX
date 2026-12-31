#!/usr/bin/env python3
"""Convert PyTorch model checkpoints to MLX safetensors.

Examples:
    python convert_model.py rvc models/teto/KasaneTeto.pth models/teto/teto.safetensors
    python convert_model.py hubert models/contentvec models/contentvec/contentvec.safetensors
    python convert_model.py rmvpe models/rmvpe/rmvpe.pt models/rmvpe/rmvpe.safetensors
    python convert_model.py all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from tetovox.convert import (  # noqa: E402
    convert_all,
    convert_hubert,
    convert_rmvpe,
    convert_rvc,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("rvc", help="RVC v2 .pth -> safetensors")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--keep-posterior", action="store_true", help="keep enc_q weights")

    p = sub.add_parser("hubert", help="HuBERT/ContentVec checkpoint -> safetensors")
    p.add_argument("src", help="checkpoint file or HuggingFace model folder")
    p.add_argument("dst")
    p.add_argument("--drop-final-proj", action="store_true")

    p = sub.add_parser("rmvpe", help="RMVPE -> safetensors")
    p.add_argument("src")
    p.add_argument("dst")

    p = sub.add_parser("all", help="convert the standard models/ layout")
    p.add_argument("--models-dir", default="models")

    args = parser.parse_args()
    if args.command == "rvc":
        result = convert_rvc(args.src, args.dst, keep_posterior=args.keep_posterior)
    elif args.command == "hubert":
        result = convert_hubert(args.src, args.dst, drop_final_proj=args.drop_final_proj)
    elif args.command == "rmvpe":
        result = convert_rmvpe(args.src, args.dst)
    else:
        result = convert_all(args.models_dir)
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
