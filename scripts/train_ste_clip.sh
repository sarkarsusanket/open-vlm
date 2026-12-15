#!/usr/bin/env bash
# Train ST-CLIP (12-epoch CLIP base + 3D-RoPE spatio-temporal encoder, last-50% towers)
# on the unified change-detect captioning data. Pinned to GPUs 1 and 2.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=/data/susanket/conda/bin/python3
CUDA_VISIBLE_DEVICES=1,2 $PY src/ste_main.py "$@" 2>&1 | tee /tmp/opencode/ste_train.log
