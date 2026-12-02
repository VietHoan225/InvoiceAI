#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_HOST="${INVOICEAI_BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${INVOICEAI_BACKEND_PORT:-8000}"
FRONTEND_PORT="${INVOICEAI_FRONTEND_PORT:-3000}"
MODEL_DIR="${INVOICEAI_MODEL_PATH:-$ROOT_DIR/artifacts/exported/baseline-t4}"

resolve_python() {
  if [[ -n "${INVOICEAI_PYTHON:-}" ]]; then
    echo "$INVOICEAI_PYTHON"
    return
  fi
  if command -v conda >/dev/null 2>&1; then
    local conda_base
    conda_base="$(conda info --base 2>/dev/null || true)"
    if [[ -n "$conda_base" && -x "$conda_base/envs/invoiceai/bin/python" ]]; then
      echo "$conda_base/envs/invoiceai/bin/python"
      return
    fi
  fi
  if [[ -x "$HOME/miniconda3/envs/invoiceai/bin/python" ]]; then
    echo "$HOME/miniconda3/envs/invoiceai/bin/python"
    return
  fi
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    echo "$ROOT_DIR/.venv/bin/python"
    return
  fi
  command -v python3
}

PYTHON_BIN="$(resolve_python)"
BACKEND_PID=""

cleanup() {
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo ""
    echo "Stopping InvoiceAI backend (PID $BACKEND_PID)..."
    kill "$BACKEND_PID" 2>/dev/null || true
    wait "$BACKEND_PID" 2>/dev/null || true
  fi
}

trap cleanup EXIT INT TERM

echo "Starting InvoiceAI backend with $PYTHON_BIN on http://$BACKEND_HOST:$BACKEND_PORT ..."
"$PYTHON_BIN" -m invoice_ai.cli serve \
  --host "$BACKEND_HOST" \
  --port "$BACKEND_PORT" \
  --model "$MODEL_DIR" &
BACKEND_PID=$!

echo "Starting InvoiceAI frontend on http://localhost:$FRONTEND_PORT ..."
cd "$ROOT_DIR/frontend"
INVOICEAI_BACKEND_URL="http://$BACKEND_HOST:$BACKEND_PORT" \
  npm run dev -- --port "$FRONTEND_PORT"

