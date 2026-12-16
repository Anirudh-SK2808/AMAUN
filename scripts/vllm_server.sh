#!/bin/bash
# C6 (D-031): start the vLLM scoring server for one backbone, in its own environment.
#
#   scripts/vllm_server.sh <local model path or HF id> <revision> [port] [gpu_memory_utilization]
#
# Runtime LoRA loading is enabled (the study loads each adapter it scores); rank up to 64 covers
# rank-r and lossless rank-2r fused adapters.  Greedy decoding is requested per call.
# --language-model-only sets every modality limit to 0 for Gemma 4 / Ministral 3 (checked against
# vLLM 0.35.0: ignored for text-only Qwen); request logging is off by default in 0.35.0.
# --generation-config vllm: no checkpoint sampling defaults (Qwen2.5 ships repetition_penalty 1.1);
# every field the HF path sets is sent per request (VLLMClient.generate).
# --host 127.0.0.1: runtime LoRA loading reads any local path a caller names, so only this host.
set -euo pipefail
MODEL=${1:?model path or id}
REVISION=${2:-main}
PORT=${3:-8100}
GPU_UTIL=${4:-0.35}
cd "$(dirname "$0")/.."
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
exec .venv-vllm/bin/vllm serve "$MODEL" --revision "$REVISION" --served-model-name base \
  --dtype bfloat16 --enable-lora --max-lora-rank 64 --max-loras 8 --max-cpu-loras 16 \
  --gpu-memory-utilization "$GPU_UTIL" --max-model-len 2048 --seed 0 --host 127.0.0.1 --port "$PORT" \
  --language-model-only --generation-config vllm
