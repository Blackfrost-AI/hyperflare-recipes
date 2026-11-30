#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Blackfrost AI
# SPDX-License-Identifier: Apache-2.0
#
# Serve an exported Inkling-2-Mini / Inkling-2-Mini-Derisked / Zero-Cool-Mini Flare core
# via the pure-Rust Helios runtime.
#
# Usage:
#   CORE_PATH=/path/to/exported/core bash recipes/dgx-spark-inkling2-mini-derisked/serve.sh
#   CORE_PATH=... SERVED_MODEL_NAME=Zero-Cool-Mini HOST=127.0.0.1 PORT=8000 bash .../serve.sh
#   CORE_PATH=... MTP_ADAPTIVE_VERIFICATION=off bash .../serve.sh   # force fixed width-8 drafting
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
MTP_ADAPTIVE_VERIFICATION="${MTP_ADAPTIVE_VERIFICATION:-on}"
PREFIX_CACHE_MEMORY="${PREFIX_CACHE_MEMORY:-2G}"
MEMORY_LIMIT="${MEMORY_LIMIT:--24G}"

if [[ -d "$HOME/.local/lib" ]]; then
  export LD_LIBRARY_PATH="$HOME/.local/lib:${LD_LIBRARY_PATH:-}"
fi

CMD=(
  "$FLARE_BIN" run "$CORE_PATH"
  --gpus "$GPUS"
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$SERVED_MODEL_NAME"
  --max-concurrency "$MAX_CONCURRENCY"
  --mtp-draft-tokens "$MTP_DRAFT_TOKENS"
  --prefix-cache-memory "$PREFIX_CACHE_MEMORY"
  --memory-limit "$MEMORY_LIMIT"
)

if [[ "$MTP_ADAPTIVE_VERIFICATION" == "off" || "$MTP_ADAPTIVE_VERIFICATION" == "0" ]]; then
  CMD+=(--no-mtp-adaptive-verification)
fi

exec "${CMD[@]}" "$@"
