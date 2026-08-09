#!/usr/bin/env bash
# BE-R3-001 / BE-R3-002 — optional real-machine smoke (NOT default CI).
# Usage: scripts/smoke-r3.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v mynah >/dev/null 2>&1 && [[ ! -x .venv/bin/mynah ]]; then
  echo "SKIP: mynah not installed"
  exit 2
fi
MYNAH="$(command -v mynah 2>/dev/null || echo "$ROOT/.venv/bin/mynah")"

echo "==> doctor --json"
"$MYNAH" doctor --json | python3 -c 'import json,sys; d=json.load(sys.stdin); assert "overall" in d'
echo "==> version --json"
"$MYNAH" version --json | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d.get("backend_api",0)>=1'
echo "OK: backend R3 smoke (does not run in GitHub Actions by default)."
