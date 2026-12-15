#!/usr/bin/env bash
# Train each model in its own environment and compare before / after on the same cases.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
train_args=()
if [[ "${1:-}" == "--smoke" ]]; then
  train_args+=(--smoke)
  shift
fi
out="${RUN_DIR:-runs/experiment-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
RUN_DIR="$out/base" bash scripts/compare.sh "$@"
for name in sparsedrive simwam; do
  RUN_DIR="$out/train-$name" bash scripts/train.sh "$name" "${train_args[@]}"
done
RUN_DIR="$out/updated" bash scripts/compare.sh "$@" \
  --sparsedrive-patch "$out/train-sparsedrive/adapter.pt" \
  --simwam-patch "$out/train-simwam/longitudinal.pt"
"$(config_path sparsedrive_python)" -m drivingsim report --out "$out/base" --after "$out/updated"
echo "Open: $(realpath "$out/base/comparison.html")"
