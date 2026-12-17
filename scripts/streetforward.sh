#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
export SF_ROOT="${SF_ROOT:-$PWD/../streetforward}"
export SF_CHECKPOINT="${SF_CHECKPOINT:-$SF_ROOT/ckpts/streetforward}"
export PYTHONPATH="${SF_DEPS:-$HOME/drivingsim_sf/deps}:$PWD:$SF_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
export MAX_JOBS="${MAX_JOBS:-2}"
key=sg_python
if [[ "${1:-}" == simwam ]]; then key=simwam_python; fi
python_bin="${SF_PYTHON:-$(config_path "$key")}"
export PATH="$CUDA_HOME/bin:$(dirname "$python_bin"):$PATH"
# Each Python environment passes its own include paths to ninja.
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/drivingsim_sf/$key}"
exec "$python_bin" -m drivingsim.forward "$@"
