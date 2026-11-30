#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Blackfrost AI
# SPDX-License-Identifier: Apache-2.0
#
# Export Stock Inkling-2-Mini or Blackfrost AI's Inkling-2-Mini-Derisked / Zero-Cool-Mini
# into a native Flare/Helios runtime core optimized for NVIDIA DGX Spark (GB10, SM121)
# with NVFP4-quantized DSpark draft & Markov heads.
#
# Usage:
#   # Stock upstream Inkling-2-Mini (Thinking Machines):
#   MODEL_SOURCE=inkling-2-mini bash recipes/dgx-spark-inkling2-mini-derisked/export.sh
#
#   # Blackfrost AI — Inkling-2-Mini-Derisked (default):
#   MODEL_SOURCE=inkling-2-mini-derisked bash recipes/dgx-spark-inkling2-mini-derisked/export.sh
#
#   # Blackfrost AI — Zero-Cool-Mini (Cyber-Tuned):
#   MODEL_SOURCE=zero-cool-mini bash recipes/dgx-spark-inkling2-mini-derisked/export.sh
#
#   # Local checkpoint directory override:
#   MODEL_SOURCE=/path/to/checkpoint REPO_ID=Blackfrost-AI/Zero-Cool-Mini \
#     bash recipes/dgx-spark-inkling2-mini-derisked/export.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

MODEL_SOURCE="${MODEL_SOURCE:-inkling-2-mini-derisked}"
GPUS="${GPUS:-0}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-8192}"
AUTOTUNE_EFFORT="${AUTOTUNE_EFFORT:-default}"
COMPILE_WORKERS="${COMPILE_WORKERS:-6}"

# Custom GB10 DSpark speculative drafting defaults:
# Quantize both the draft vocabulary head and Markov transition head to NVFP4 (~4x less
# LPDDR5X traffic per draft token). Set either to "none" to keep BF16 checkpoint precision.
DRAFT_HEAD_QUANTIZATION="${DRAFT_HEAD_QUANTIZATION:-nvfp4}"
MARKOV_HEAD_QUANTIZATION="${MARKOV_HEAD_QUANTIZATION:-nvfp4}"

if [[ -z "${REPO_ID:-}" ]]; then
  case "$MODEL_SOURCE" in
    inkling-2-mini)          REPO_ID="thinkingmachines/Inkling-2-Mini" ;;
    inkling-2-mini-derisked) REPO_ID="Blackfrost-AI/Inkling-2-Mini-Derisked" ;;
    zero-cool-mini)          REPO_ID="Blackfrost-AI/Zero-Cool-Mini" ;;
    *)                       REPO_ID="Blackfrost-AI/$(basename -- "$MODEL_SOURCE")" ;;
  esac
fi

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

CMD=(
  "$PY" -m hyperflare_recipes.cli export "$MODEL_SOURCE"
  --gpus "$GPUS"
  --max-concurrency "$MAX_CONCURRENCY"
  --prefill-chunk-size "$PREFILL_CHUNK_SIZE"
  --autotune-effort "$AUTOTUNE_EFFORT"
  --compile-workers "$COMPILE_WORKERS"
  --repo-id "$REPO_ID"
)

if [[ "$DRAFT_HEAD_QUANTIZATION" != "none" ]]; then
  CMD+=(--draft-head-quantization "$DRAFT_HEAD_QUANTIZATION")
fi
if [[ "$MARKOV_HEAD_QUANTIZATION" != "none" ]]; then
  CMD+=(--markov-head-quantization "$MARKOV_HEAD_QUANTIZATION")
fi

cd "$REPO_ROOT"
exec "${CMD[@]}" "${EXTRA_ARGS[@]}"
