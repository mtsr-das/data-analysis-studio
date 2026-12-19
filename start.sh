#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "=== Data Analysis Studio v2.1 ==="
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install --quiet -r backend/requirements.txt

echo "Starting FastAPI backend on http://127.0.0.1:8000 ..."
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload &
BACK_PID=$!

cleanup() {
  echo "Stopping services..."
  kill "$BACK_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if [ "${1:-}" = "--with-frontend" ] && command -v npm >/dev/null 2>&1; then
  cd "$ROOT_DIR/frontend"
  [ -d "node_modules" ] || npm install
  echo "Starting Vite frontend on http://localhost:5173 ..."
  npm run dev
else
  echo "Backend ready. To also start the frontend dev server, run: ./start.sh --with-frontend"
  wait "$BACK_PID"
fi
