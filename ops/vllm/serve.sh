#!/usr/bin/env bash
# Start vLLM's OpenAI-compatible server for the support agent (Linux or WSL2, NVIDIA GPU).
# Defaults fit a 4 GB card (RTX 3050). Override any of them from the environment:
#   VLLM_MODEL=Qwen/Qwen2.5-3B-Instruct-AWQ VLLM_MAX_LEN=4096 ops/vllm/serve.sh
set -euo pipefail

MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-1.5B-Instruct-AWQ}"   # 3B AWQ loads but leaves no KV cache on 4 GB
PORT="${VLLM_PORT:-8001}"                 # the agent API uses 8000
MAX_LEN="${VLLM_MAX_LEN:-8192}"           # policy + tool schemas are ~5k tokens; long chats can overflow
GPU_UTIL="${VLLM_GPU_UTIL:-0.95}"         # laptop: the iGPU drives the display, so the 3050 is nearly all ours
TOOL_PARSER="${VLLM_TOOL_PARSER:-hermes}" # Qwen2.5 / Qwen3 emit Hermes-style tool calls

args=(serve "$MODEL"
  --host 0.0.0.0 --port "$PORT"
  --max-model-len "$MAX_LEN"
  --gpu-memory-utilization "$GPU_UTIL"
  --max-num-seqs "${VLLM_MAX_SEQS:-4}"    # few parallel sequences: KV cache is tiny on 4 GB
  --enforce-eager                         # skip CUDA graphs: saves ~0.5 GB VRAM, costs some speed
  --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER"
  --served-model-name "$MODEL")
if [[ -n "${VLLM_API_KEY:-}" ]]; then args+=(--api-key "$VLLM_API_KEY"); fi

echo "vLLM: $MODEL on :$PORT (max_len=$MAX_LEN, gpu_util=$GPU_UTIL)"
exec vllm "${args[@]}"
