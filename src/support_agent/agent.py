"""The support agent: a plain loop of model call -> tool calls -> tool results -> repeat.

Every step is logged to the trajectory so graders can inspect it later.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .db import RetailDB
from .llm import LLMResponse, complete
from .tools import TOOL_SCHEMAS, RetailTools

PROMPT_VERSION = "v1"

AGENT_INSTRUCTIONS = """You are a customer service agent for an online retail store.
Help the user by following the policy below exactly. Use tools to look up and change data.
Never make up information that did not come from the user or a tool.
Make at most one tool call at a time. Don't reply to the user and call a tool in the same turn.

<policy>
{policy}
</policy>"""

ModelFn = Callable[..., LLMResponse]


@dataclass
class AgentConfig:
    model: str
    temperature: float = 0.0
    max_steps_per_turn: int = 15
    prompt_version: str = PROMPT_VERSION


@dataclass
class Agent:
    config: AgentConfig
    policy: str
    tools: RetailTools
    model_fn: ModelFn = complete
    messages: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.messages = [{"role": "system", "content": AGENT_INSTRUCTIONS.format(policy=self.policy)}]

    def respond(self, user_text: str, log: list[dict], cache_tag: str = "") -> str:
        """Handle one user message. Runs tool calls until the model replies with text."""
        self.messages.append({"role": "user", "content": user_text})
        for _ in range(self.config.max_steps_per_turn):
            resp = self.model_fn(
                model=self.config.model,
                messages=self.messages,
                tools=TOOL_SCHEMAS,
                temperature=self.config.temperature,
                cache_tag=cache_tag,
            )
            usage = {k: getattr(resp, k) for k in ("prompt_tokens", "completion_tokens", "cost", "latency_s", "cached")}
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
        text = "Sorry, I wasn't able to finish that. Let me transfer you to a human agent."
        log.append({"role": "assistant", "content": text, "max_steps_hit": True})
        self.messages.append({"role": "assistant", "content": text})
        return text


def load_policy(path: str | Path) -> str:
    return Path(path).read_text()


def now() -> float:
    return time.time()
