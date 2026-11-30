#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Blackfrost AI
# SPDX-License-Identifier: Apache-2.0
#
# Export Blackfrost-AI/Inkling-2-Mini-Derisked into a native Flare/Helios runtime core
# optimized for a single NVIDIA DGX Spark (GB10, SM121) with NVFP4 draft & Markov heads.
#
# Usage:
#   bash recipes/dgx-spark-inkling2-mini-derisked/export.sh
#   MODEL_SOURCE=/path/to/local/checkpoint bash recipes/dgx-spark-inkling2-mini-derisked/export.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

MODEL_SOURCE="${MODEL_SOURCE:-inkling-2-mini-derisked}"
GPUS="${GPUS:-0}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-8192}"
AUTOTUNE_EFFORT="${AUTOTUNE_EFFORT:-default}"
COMPILE_WORKERS="${COMPILE_WORKERS:-6}"
REPO_ID="${REPO_ID:-Blackfrost-AI/Inkling-2-Mini-Derisked}"
EXTRA_ARGS=("$@")

# Pick up userspace liburing / cargo / CUDA paths when present
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
if [[ -d "$HOME/.local/lib/pkgconfig" ]]; then
  export PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
fi
if [[ -d "$HOME/.local/lib" ]]; then
  export LD_LIBRARY_PATH="$HOME/.local/lib:${LD_LIBRARY_PATH:-}"
  export LIBRARY_PATH="$HOME/.local/lib:${LIBRARY_PATH:-}"
fi
if [[ -d "$HOME/.local/include" ]]; then
  export CPATH="$HOME/.local/include:${CPATH:-}"
fi

PY="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "error: .venv not found at $REPO_ROOT/.venv — run 'uv sync --locked' first." >&2
  exit 1
fi

cd "$REPO_ROOT"
exec "$PY" -m hyperflare_recipes.cli export "$MODEL_SOURCE" \
  --gpus "$GPUS" \
  --max-concurrency "$MAX_CONCURRENCY" \
  --prefill-chunk-size "$PREFILL_CHUNK_SIZE" \
  --autotune-effort "$AUTOTUNE_EFFORT" \
  --compile-workers "$COMPILE_WORKERS" \
  --draft-head-quantization nvfp4 \
  --markov-head-quantization nvfp4 \
  --repo-id "$REPO_ID" \
  "${EXTRA_ARGS[@]}"
