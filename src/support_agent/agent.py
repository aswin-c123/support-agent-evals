"""The support agent: a plain loop of model call -> tool calls -> tool results -> repeat.

The prompt, model and params come from a versioned prompt file (prompts/agent/<v>.yaml).
Every step is logged to the trajectory so graders can inspect it later.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .llm import LLMResponse, complete
from .prompts import PromptSpec, load_prompt
from .tools import TOOL_SCHEMAS, RetailTools

ModelFn = Callable[..., LLMResponse]
POLICY_PATH = Path(__file__).resolve().parents[2] / "data" / "retail" / "policy.md"
GIVE_UP_TEXT = "Sorry, I wasn't able to finish that. Let me transfer you to a human agent."


@dataclass
class AgentConfig:
    model: str | None = None              # overrides the prompt file's model
    temperature: float | None = None      # overrides the prompt file's temperature
    prompt_version: str | None = None     # default: AGENT_PROMPT_VERSION env or v1
    max_steps_per_turn: int | None = None


def load_policy(path: str | Path = POLICY_PATH) -> str:
    return Path(path).read_text()


@dataclass
class Agent:
    config: AgentConfig
    policy: str
    tools: RetailTools
    model_fn: ModelFn = complete
    task_id: str | None = None            # used to keep a task's own exemplar out of its prompt
    spec: PromptSpec | None = None
    messages: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.spec = self.spec or load_prompt("agent", self.config.prompt_version)
        self.model = self.config.model or self.spec.model
        self.temperature = (self.config.temperature if self.config.temperature is not None
                            else self.spec.params.get("temperature", 0.0))
        self.max_steps = self.config.max_steps_per_turn or self.spec.max_steps_per_turn
        self.tool_schemas = self.spec.tool_schemas(TOOL_SCHEMAS)
        self.system_prompt = self.spec.render(policy=self.policy)
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self._exemplars_added = False

    @property
    def prompt_version(self) -> str:
        return self.spec.version

    def _maybe_add_exemplars(self, first_user_text: str) -> None:
        if self._exemplars_added or not self.spec.exemplars:
            return
        from .exemplars import ExemplarStore
        store = ExemplarStore.load(Path(__file__).resolve().parents[2] / self.spec.exemplars)
        hits = store.search(first_user_text, k=self.spec.exemplars_k, exclude_task=self.task_id)
        self.messages[0]["content"] = self.system_prompt + ExemplarStore.format(hits)
        self._exemplars_added = True

    def respond(self, user_text: str, log: list[dict], cache_tag: str = "") -> str:
        """Handle one user message. Runs tool calls until the model replies with text."""
        self._maybe_add_exemplars(user_text)
        self.messages.append({"role": "user", "content": user_text})
        for step in range(self.max_steps):
            resp = self.model_fn(
                model=self.model,
                messages=self.messages,
                tools=self.tool_schemas,
                temperature=self.temperature,
                cache_tag=f"{cache_tag}:s{step}",
            )
            usage = {k: getattr(resp, k, None) for k in
                     ("prompt_tokens", "completion_tokens", "cost", "latency_s", "cached", "model", "fallback_used")}
            if not resp.tool_calls:
                text = resp.content or ""
                self.messages.append({"role": "assistant", "content": text})
                log.append({"role": "assistant", "content": text, "usage": usage})
                return text

            self.messages.append(
                {
                    "role": "assistant",
                    "content": resp.content,
                    "tool_calls": [
                        {"id": tc["id"], "type": "function",
                         "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])}}
                        for tc in resp.tool_calls
                    ],
                }
            )
            log.append({"role": "assistant", "content": resp.content, "tool_calls": resp.tool_calls, "usage": usage})
            for tc in resp.tool_calls:
                output, is_error = self.tools.call(tc["name"], tc["arguments"])
                self.messages.append(
                    {"role": "tool", "tool_call_id": tc["id"], "name": tc["name"], "content": output}
                )
                log.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["name"],
                            "arguments": tc["arguments"], "content": output, "error": is_error})
        log.append({"role": "assistant", "content": GIVE_UP_TEXT, "max_steps_hit": True})
        self.messages.append({"role": "assistant", "content": GIVE_UP_TEXT})
        return GIVE_UP_TEXT
