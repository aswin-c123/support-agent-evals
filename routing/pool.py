"""Model pool and price table (Project 03, M0)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS_PATH = ROOT / "config" / "models.yaml"


@dataclass(frozen=True)
class PoolModel:
    name: str
    tier: str
    input_per_1m: float
    output_per_1m: float
    note: str = ""

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_1m + output_tokens * self.output_per_1m) / 1e6


def load_pool(path: Path = MODELS_PATH) -> dict[str, PoolModel]:
    data = yaml.safe_load(Path(path).read_text())
    if not data.get("prices_checked"):
        raise ValueError(f"{path}: prices_checked date is required")
    return {m["name"]: PoolModel(**m) for m in data["models"]}


def call(model: str, prompt: str, pool: dict[str, PoolModel] | None = None, **kwargs) -> dict:
    """Send one prompt to any pool model: (output, input_tokens, output_tokens, cost, latency)."""
    from support_agent.llm import complete

    pool = pool or load_pool()
    if model not in pool:
        raise KeyError(f"{model} is not in the pool: {sorted(pool)}")
    start = time.time()
    resp = complete(model=model, messages=[{"role": "user", "content": prompt}], **kwargs)
    return {"output": resp.content, "input_tokens": resp.prompt_tokens, "output_tokens": resp.completion_tokens,
            "cost": pool[model].cost(resp.prompt_tokens, resp.completion_tokens),
            "latency_s": round(time.time() - start, 3)}
