# Source after switching to the repository root. Keep Python venv symlinks intact.
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cfg="${DRIVINGSIM_CONFIG:-waymo002.json}"
config_path() {
  python3 - "$cfg" "$1" <<'PY'
import json
import sys
from pathlib import Path
file = Path(sys.argv[1]).expanduser().resolve()
value = json.loads(file.read_text(encoding="utf-8"))[sys.argv[2]]
print((file.parent / Path(value).expanduser()).absolute())
PY
}
