# Self-hosting the agent model with vLLM

vLLM serves an open-weights model on your own GPU behind an OpenAI-compatible API. The agent
talks to it through LiteLLM as `hosted_vllm/<model>`, so nothing else in the code changes:
retries, fallbacks to Gemini/OpenRouter, the circuit breaker, metrics and evals all work the same.

## What fits on an RTX 3050 (4 GB)

vLLM preallocates GPU memory for the model weights plus a KV cache, and this agent sends a long
prompt (policy + 16 tool schemas, about 5k tokens) on every turn. On 4 GB that means a small,
4-bit (AWQ) model and a short context:

| Model | Weights | Notes |
|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct-AWQ` (default) | ~1.1 GB | Runs on the RTX 3050 laptop GPU at 8192 context, 1.9 GB VRAM in total. |
| `Qwen/Qwen2.5-3B-Instruct-AWQ` | ~2.0 GB | Loads, but on 4 GB leaves no room for the KV cache (tested at 0.85 and 1.0 memory utilisation). Needs 6 GB+. |

Expect a much lower success rate than Gemini 3.5 Flash: 1.5-3B models often skip policy checks
or call tools with wrong arguments. That's the point of measuring it with the same evals
(`--agent-model hosted_vllm/...`) instead of guessing. Keep Gemini as a fallback.

## Requirements

- **Linux, or Windows with WSL2.** vLLM does not run on native Windows or macOS.
  On Windows: `wsl --install -d Ubuntu-24.04` in an admin PowerShell, reboot, then run
  everything below inside Ubuntu. Install only the normal NVIDIA Windows driver; WSL2 shares it.
  Don't install a Linux NVIDIA driver inside WSL.
- `nvidia-smi` works (inside WSL on Windows) and shows the RTX 3050.
- Python 3.11-3.13 and about 15 GB of free disk (vLLM + PyTorch + CUDA libraries + model).

## Install and start (no Docker)

```bash
cd ~/support-agent-evals
python3 -m venv ~/.venvs/vllm          # separate venv: vLLM pins its own torch version
~/.venvs/vllm/bin/pip install -U pip
~/.venvs/vllm/bin/pip install vllm     # pulls PyTorch + CUDA libraries (several GB)
PATH=~/.venvs/vllm/bin:$PATH ops/vllm/serve.sh
```

The first start downloads the model from Hugging Face. When it prints
`Application startup complete`, check it from another terminal (generates nothing):

```bash
make vllm-check
```

## Install and start (Docker)

With Docker Desktop (WSL2 backend) or Docker + NVIDIA Container Toolkit on Linux:

```bash
docker compose --profile gpu up vllm
```

## Point the agent at it

In `.env`:

```bash
VLLM_API_BASE=http://localhost:8001/v1           # app in Docker + vLLM on host: http://host.docker.internal:8001/v1
                                                 # both in compose (--profile gpu): http://vllm:8000/v1
DEFAULT_MODEL=hosted_vllm/Qwen/Qwen2.5-1.5B-Instruct-AWQ
```

`DEFAULT_MODEL` makes the service use vLLM for every session that doesn't ask for a model.
Leave it empty to keep Gemini as primary and only pick vLLM per request
(`"model": "hosted_vllm/Qwen/Qwen2.5-1.5B-Instruct-AWQ"` in `/v1/chat`).
If vLLM is down, the fallbacks in `config/service.yaml` take over and `/readyz` still answers.

To add vLLM as a *fallback* instead (e.g. when the Gemini free quota runs out), put
`hosted_vllm/<model>` in `fallbacks:`. It is skipped automatically when `VLLM_API_BASE` is unset.

Other entry points:

```bash
python scripts/chat.py --model hosted_vllm/Qwen/Qwen2.5-1.5B-Instruct-AWQ      # terminal chat
python -m evals.run --split dev --limit 5 --agent-model hosted_vllm/Qwen/Qwen2.5-1.5B-Instruct-AWQ \
    --out results/vllm-qwen3b                                                  # evals: no quota used
```

Self-hosted runs don't touch the Gemini quota for the agent, but the simulated user still
uses `USER_MODEL` (Gemini) unless you also set `--user-model hosted_vllm/...`.

## Monitoring

vLLM exposes Prometheus metrics at `:8001/metrics`; `ops/prometheus.yml` already scrapes them
(job `vllm`). Useful series: `vllm:num_requests_running`, `vllm:num_requests_waiting`,
`vllm:kv_cache_usage_perc`, `vllm:generation_tokens_total`.

## Is it worth it?

`make breakeven ARGS="--tokens-per-s <measured>"` compares your GPU's power + hardware cost with
API list prices. On the free tier the API costs $0, so the case for self-hosting is no daily
quota, no rate limits and data staying on your machine, not money.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA out of memory` / no KV cache at startup | Lower `VLLM_MAX_LEN` (4096), or use a smaller model. Close games/browsers using the GPU. |
| GPU disappears (`nvidia-smi` fails, "GPU access blocked by the operating system") | Laptop on battery or after sleep: plug in the charger, set GPU mode to Standard/Ultimate (Armoury Crate), restart Windows. Sleep doesn't bring it back. |
| `max_model_len ... larger than KV cache` | Same as above: lower `VLLM_MAX_LEN`. |
| Agent errors `context length exceeded` | Long conversation outgrew `VLLM_MAX_LEN`. Raise it if memory allows, or accept it: the fallback takes the turn. |
| Tool calls come back as plain text | Check `--enable-auto-tool-choice --tool-call-parser hermes` are set (they are in `serve.sh`). |
| `nvidia-smi` not found in WSL | Update the Windows NVIDIA driver and WSL (`wsl --update`). |
