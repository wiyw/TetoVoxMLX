#!/usr/bin/env bash
# Start the live Teto voice changer (mic -> BlackHole 2ch).
# All arguments are passed through to live.py, e.g.:
#   ./start.sh --pitch 12 --output "MacBook Air Speakers"
set -euo pipefail
cd "$(dirname "$0")"
exec uv run live.py "$@"
