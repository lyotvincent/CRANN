#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/backend"
exec python -m uvicorn app.main:app --reload --host 0.0.0.0 --port "${PORT:-8001}"
