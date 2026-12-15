#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$(config_path sg_python)" -m drivingsim generate --config "$cfg" \
  --out "${RUN_DIR:-runs/twins-$(date +%Y%m%d-%H%M%S)}" \
  --recipe "${1:-examples/twins.json}"
