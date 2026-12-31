#!/usr/bin/env bash
# Start the live Teto voice changer (mic -> BlackHole 2ch).
# Missing models are downloaded automatically on the first run.
# Arguments are passed through to live.py, e.g.:
#   ./start.sh --pitch 12 --output "MacBook Air Speakers"
set -euo pipefail
cd "$(dirname "$0")"

need_models=1
for arg in "$@"; do
    case "$arg" in
        --list-devices|-h|--help) need_models=0 ;;
    esac
done

if [[ "$need_models" == 1 ]]; then
    if [[ ! -f models/teto/teto.safetensors || ! -f models/teto/KasaneTeto.index \
          || ! -f models/contentvec/contentvec.safetensors || ! -f models/rmvpe/rmvpe.safetensors ]]; then
        echo "Models missing; downloading them now (~1.1 GB, one time)..."
        uv run download_models.py
    fi
fi

exec uv run live.py "$@"
