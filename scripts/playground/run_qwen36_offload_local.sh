#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="/home/tarunvir/ai-server/.venv-sglang-0.5.12"
MODEL_PATH="/home/tarunvir/models/Qwen3.6-35B-A3B-FP8"

# FlashInfer JIT shells out to `ninja`, so keep the venv bin directory on PATH.
export PATH="${VENV}/bin:${PATH}"

# Run against this checkout instead of the installed wheel in the venv.
export PYTHONPATH="${REPO_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}"

exec "${VENV}/bin/python" -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --quantization fp8 \
  --load-format auto \
  --attention-backend triton \
  --fp8-gemm-backend triton \
  --moe-runner-backend triton \
  --cpu-offload-gb 20 \
  --kv-cache-dtype fp8_e4m3 \
  --context-length 131072 \
  --max-total-tokens 131072 \
  --host 127.0.0.1 \
  --port 30000 \
  --skip-server-warmup \
  --disable-cuda-graph \
  --log-level info
