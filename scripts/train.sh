#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
case "${1:-}" in
  sparsedrive) script=tools/closed_loop/train_drivingsim.py ;;
  simwam) script=wsl/train_drivingsim.py ;;
  *) echo 'Usage: bash scripts/train.sh sparsedrive|simwam [--smoke]' >&2; exit 2 ;;
esac
name=$1
shift
out="${RUN_DIR:-runs/train-$name-$(date +%Y%m%d-%H%M%S)}"
"$(config_path "${name}_python")" -u "$(config_path "${name}_root")/$script" --config "$cfg" --out "$out" "$@"
echo "Training results: $(realpath "$out")"
