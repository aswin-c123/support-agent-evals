"""Simulated customer (an LLM given the task's scenario), as in tau-bench."""

from __future__ import annotations

from dataclasses import dataclass, field

from .llm import complete

STOP_TOKENS = ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")

USER_SYSTEM = """You are playing a customer contacting an online store's support agent.
Stay in character and follow these instructions.

<scenario>
{scenario}
</scenario>

Rules:
- Write only the customer's next message, in plain conversational text.
- Reveal information a little at a time, only when it's needed or asked for.
- Never invent information that isn't in the scenario. If asked for something you don't know, say you don't know.
- Don't repeat the scenario word for word; use your own words.
- When your goal is fully handled, reply with only ###STOP###.
- If you are transferred to a human agent, reply with only ###TRANSFER###.
- If the scenario doesn't give you enough information to continue, reply with only ###OUT-OF-SCOPE###."""


def format_scenario(user_scenario: dict) -> str:
    ins = user_scenario.get("instructions") or {}
    parts = []
    if user_scenario.get("persona"):
        parts.append(f"Persona: {user_scenario['persona']}")
    for key, label in (("reason_for_call", "Reason for contacting"), ("known_info", "What you know"),
                       ("unknown_info", "What you don't know"), ("task_instructions", "How to behave")):
        if ins.get(key):
            parts.append(f"{label}: {ins[key]}")
    return "\n".join(parts)


@dataclass
class SimulatedUser:
    model: str
    scenario: str
    temperature: float = 0.0
    model_fn: object = complete
    messages: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.messages = [{"role": "system", "content": USER_SYSTEM.format(scenario=self.scenario)}]

    def reply(self, agent_text: str, cache_tag: str = "") -> str:
        # From the simulator's point of view, the agent is the "user" speaking to it.
        self.messages.append({"role": "user", "content": agent_text})
        resp = self.model_fn(model=self.model, messages=self.messages, temperature=self.temperature,
                             cache_tag=cache_tag)
        text = (resp.content or "").strip()
        self.messages.append({"role": "assistant", "content": text})
        return text

    @staticmethod
    def is_done(text: str) -> bool:
        return any(tok in text for tok in STOP_TOKENS)
