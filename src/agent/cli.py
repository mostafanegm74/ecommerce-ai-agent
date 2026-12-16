"""Ask the agent from the terminal.

    python -m agent.cli "Compare revenue in October vs November"
    python -m agent.cli            # interactive
    python -m agent.cli --trace "Where is order 1042?"
"""
from __future__ import annotations

import argparse
import json

from .agent import Agent


def show(agent: Agent, question: str, history: list, trace: bool) -> str:
    r = agent.run(question, history=history)
    if trace:
        for i, s in enumerate(r.steps, 1):
            out = s.output if isinstance(s.output, str) else json.dumps(s.output, default=str)
            print(f"  [{i}] {s.tool}({json.dumps(s.arguments)}) -> {out[:160]}{'...' if len(out) > 160 else ''}")
    print(r.answer)
    if r.pending_tickets:
        print(f"(draft tickets waiting for approval: {', '.join(r.pending_tickets)})")
    return r.answer


def main() -> None:
    ap = argparse.ArgumentParser(description="E-commerce AI agent")
    ap.add_argument("question", nargs="*")
    ap.add_argument("--trace", action="store_true", help="print every tool call")
    a = ap.parse_args()
    agent = Agent()
    if a.question:
        show(agent, " ".join(a.question), [], a.trace)
        return
    print(f"Model: {agent.model.name}. Ask about sales, orders or store policies (empty line to quit).")
    history: list[tuple[str, str]] = []
    while (q := input("> ").strip()):
        history.append((q, show(agent, q, history[-5:], a.trace)))


if __name__ == "__main__":
    main()
