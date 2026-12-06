"""Talk to the support agent in your terminal (you play the customer).

    python scripts/chat.py                 # live model from prompts/agent/v1.yaml
    python scripts/chat.py --mock          # fake model, no API calls (checks the plumbing)
    python scripts/chat.py --model gemini/gemma-4-26b-a4b-it

Each run starts from a fresh copy of the store. Tool calls are printed so you can see
what the agent looked up or changed. Type "quit" to stop. Try:
    Hi, my email is noah.brown7922@example.com. What orders do I have?
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> int:
    from dotenv import load_dotenv

    from support_agent.agent import Agent, AgentConfig, load_policy
    from support_agent.db import RetailDB
    from support_agent.llm import LLMError, LLMResponse
    from support_agent.tools import RetailTools

    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None)
    p.add_argument("--prompt-version", default=None)
    p.add_argument("--mock", action="store_true")
    a = p.parse_args(argv)

    kwargs = {}
    if a.mock:
        kwargs["model_fn"] = lambda **kw: LLMResponse(content="(mock) Hi! What's the email on your account?")
    db = RetailDB.from_json(ROOT / "data" / "retail" / "db.json")
    agent = Agent(AgentConfig(model=a.model, prompt_version=a.prompt_version), load_policy(), RetailTools(db), **kwargs)
    print(f"Agent ready: model {agent.model}, prompt {agent.prompt_version}. Type 'quit' to stop.\n")
    print("Agent: Hi! How can I help you today?")
    total_cost = 0.0
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("quit", "exit", "q"):
            break
        if not text:
            continue
        log: list[dict] = []
        try:
            reply = agent.respond(text, log, cache_tag="chat")
        except LLMError as e:
            agent.messages.pop()
            print(f"[model error: {e.error_class}] {str(e)[:300]}")
            continue
        for m in log:
            if m["role"] == "tool":
                status = "ERROR " if m.get("error") else ""
                print(f"  [tool] {m['name']}({json.dumps(m['arguments'])}) -> {status}{str(m['content'])[:160]}")
            if m.get("usage"):
                total_cost += m["usage"].get("cost") or 0.0
        calls = sum(1 for m in log if m.get("usage"))
        print(f"\nAgent: {reply}\n  ({calls} model calls this turn, ${total_cost:.4f} so far at list price)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
