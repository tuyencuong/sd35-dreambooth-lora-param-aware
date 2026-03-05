#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

"$PYTHON_BIN" -m py_compile "$REPO_ROOT"/src/*.py
"$PYTHON_BIN" "$REPO_ROOT/src/train.py" --help >/dev/null
REPO_ROOT_ENV="$REPO_ROOT" "$PYTHON_BIN" - <<'PY'
import os
from pathlib import Path
root = Path(os.environ["REPO_ROOT_ENV"])
required = [
    root / "README.md",
    root / "LICENSE",
    root / "requirements.txt",
    root / "src" / "train.py",
    root / "configs" / "accelerate_single_gpu.yaml",
]
missing = [str(p) for p in required if not p.exists()]
if missing:
    raise SystemExit(f"Missing required files: {missing}")
print("Release verification checks passed.")
PY
