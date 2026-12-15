#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
for key in sparsedrive_python simwam_python; do
  py=$(config_path "$key")
  "$py" -m pip install -e . --no-build-isolation --no-deps --disable-pip-version-check
  "$py" -c 'import drivingsim; print(drivingsim.__file__)'
done
