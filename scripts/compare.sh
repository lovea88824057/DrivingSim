#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
py=$(config_path sparsedrive_python)
dest="${RUN_DIR:-runs/$(date +%Y%m%d-%H%M%S)}"
"$py" -m drivingsim compare --config "$cfg" --out "$dest" "$@"
echo "Replay: $(realpath "$dest/index.html")"
