#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Blackfrost AI
# SPDX-License-Identifier: Apache-2.0
#
# Serve an exported Inkling-2-Mini-Derisked Flare core via the pure-Rust Helios runtime.
#
# Usage:
#   CORE_PATH=/path/to/exported/core bash recipes/dgx-spark-inkling2-mini-derisked/serve.sh
#   HOST=127.0.0.1 PORT=8000 MEMORY_LIMIT=-24G CORE_PATH=... bash .../serve.sh
set -euo pipefail

FLARE_BIN="${FLARE_BIN:-flare}"
if ! command -v "$FLARE_BIN" >/dev/null 2>&1 && [[ ! -x "$FLARE_BIN" ]]; then
  for candidate in \
    "$HOME/flare-local-inference/flare-cli/target/release/flare" \
    "$HOME/hyperflare-inference/flare-cli/target/release/flare"; do
    if [[ -x "$candidate" ]]; then
      FLARE_BIN="$candidate"
      break
    fi
  done
fi

if ! command -v "$FLARE_BIN" >/dev/null 2>&1 && [[ ! -x "$FLARE_BIN" ]]; then
  echo "error: flare binary not found. Set FLARE_BIN=/path/to/flare or add it to PATH." >&2
  exit 1
fi

if [[ -z "${CORE_PATH:-}" ]]; then
  echo "error: set CORE_PATH to the cache entry directory printed by export.sh" >&2
  exit 1
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
GPUS="${GPUS:-0}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Inkling-2-Mini-Derisked}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-7}"
PREFIX_CACHE_MEMORY="${PREFIX_CACHE_MEMORY:-2G}"
MEMORY_LIMIT="${MEMORY_LIMIT:--24G}"

if [[ -d "$HOME/.local/lib" ]]; then
  export LD_LIBRARY_PATH="$HOME/.local/lib:${LD_LIBRARY_PATH:-}"
fi

exec "$FLARE_BIN" run "$CORE_PATH" \
  --gpus "$GPUS" \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --max-concurrency "$MAX_CONCURRENCY" \
  --mtp-draft-tokens "$MTP_DRAFT_TOKENS" \
  --prefix-cache-memory "$PREFIX_CACHE_MEMORY" \
  --memory-limit "$MEMORY_LIMIT" \
  "$@"
