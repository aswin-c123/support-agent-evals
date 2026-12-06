"""Check a running vLLM server without generating anything: is it up, which model, GPU cache use.

    python -m ops.vllm.check            # uses VLLM_API_BASE or http://localhost:8001/v1

Lists /v1/models and reads a few /metrics lines. No tokens are generated.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from support_agent.llm import DEFAULT_VLLM_API_BASE  # noqa: E402

WATCH = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
         "vllm:gpu_cache_usage_perc")


def main() -> int:
    base = (os.environ.get("VLLM_API_BASE") or DEFAULT_VLLM_API_BASE).rstrip("/")
    headers = {"Authorization": f"Bearer {os.environ.get('VLLM_API_KEY') or 'EMPTY'}"}
    try:
        req = urllib.request.Request(f"{base}/models", headers=headers)
        models = json.load(urllib.request.urlopen(req, timeout=5))
    except Exception as e:  # noqa: BLE001
        print(f"vLLM not reachable at {base}: {e}")
        return 1
    ids = [m["id"] for m in models.get("data", [])]
    print(f"vLLM up at {base}; serving: {', '.join(ids) or '(none)'}")
    print(f"Use it with: DEFAULT_MODEL=hosted_vllm/{ids[0] if ids else '<model>'}")
    root = base[:-3] if base.endswith("/v1") else base
    try:
        text = urllib.request.urlopen(f"{root}/metrics", timeout=5).read().decode()
        for line in text.splitlines():
            if line.startswith(WATCH):
                print(" ", line)
    except Exception as e:  # noqa: BLE001
        print(f"(no /metrics: {e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
