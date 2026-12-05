"""Versioned prompt registry: prompts/<name>/<version>.yaml (template + model + params)."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROMPTS_DIR = Path(os.environ.get("PROMPTS_DIR", Path(__file__).resolve().parents[2] / "prompts"))
DEFAULT_AGENT_PROMPT = os.environ.get("AGENT_PROMPT_VERSION", "v1")


@dataclass
class PromptSpec:
    id: str
    template: str
    model: str
    params: dict = field(default_factory=dict)
    max_steps_per_turn: int = 15
    exemplars: str | None = None
    exemplars_k: int = 2
    tool_descriptions: dict = field(default_factory=dict)
    description: str = ""

    @property
    def version(self) -> str:
        return self.id.split("/")[-1]

    def render(self, **kwargs) -> str:
        return self.template.format(**kwargs)

    def tool_schemas(self, base: list[dict]) -> list[dict]:
        """Base tool schemas with this version's description overrides applied."""
        if not self.tool_descriptions:
            return base
        out = copy.deepcopy(base)
        for t in out:
            name = t["function"]["name"]
            if name in self.tool_descriptions:
                t["function"]["description"] = self.tool_descriptions[name]
        return out


def load_prompt(name: str = "agent", version: str | None = None) -> PromptSpec:
    version = version or DEFAULT_AGENT_PROMPT
    path = PROMPTS_DIR / name / f"{version}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in (PROMPTS_DIR / name).glob("*.yaml"))
        raise FileNotFoundError(f"No prompt {name}/{version}. Available: {available}")
    data = yaml.safe_load(path.read_text())
    unknown = set(data) - set(PromptSpec.__dataclass_fields__)
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    spec = PromptSpec(**data)
    if spec.id != f"{name}/{version}":
        raise ValueError(f"{path}: id {spec.id!r} should be {name}/{version!r}")
    return spec
