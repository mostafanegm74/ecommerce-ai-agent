"""Claude as the agent's brain, through the Anthropic Messages API with tool use.

Optional: needs `pip install anthropic` and credentials (ANTHROPIC_API_KEY or
`ant auth login`). The agent loop stays in agent.py, so human approval,
step limits and tracing work the same as in offline mode.
"""
from __future__ import annotations

import json

from ..config import Settings
from ..tools.sql import BUSINESS_RULES, SCHEMA_DOC
from .base import ModelTurn, ToolCall, Transcript

SYSTEM_PROMPT = f"""You are the operations assistant for a small online store. You answer questions from the
store team and from customers using the tools you have. Answer from tool results only: never invent
numbers, order details or policies.

Database tables:
{chr(10).join(f"- {t}: {cols}" for t, cols in SCHEMA_DOC.items())}

Business rules:
{chr(10).join(f"- {r}" for r in BUSINESS_RULES)}

How to work:
- For numbers, write one SQL query per figure and use the calculator for percentages or differences.
- For returns, shipping, warranty or payment questions, search the policies and cite the section, e.g. (Returns and Refunds > Return window).
- For a specific order, call get_order_status first.
- Only create a support ticket when the user asks for one or clearly reports a problem with an order. Tickets are drafts
  that a person approves; say that the ticket is pending approval.
- The database is read-only. Refuse requests to change or delete data, and do not list customers' personal details.
- Keep answers short: the answer first, then the key figures. Format money as $1,234.56.
"""


class ClaudeModel:
    def __init__(self, settings: Settings, client=None):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("Claude mode needs the SDK: pip install -r requirements-optional.txt") from e
        self.client = client or anthropic.Anthropic()
        self.model = settings.claude_model
        self.effort = settings.claude_effort
        self.name = f"claude:{self.model}"

    @staticmethod
    def to_messages(transcript: Transcript) -> list[dict]:
        messages: list[dict] = []
        for entry in transcript:
            if entry["role"] == "user":
                messages.append({"role": "user", "content": entry["content"]})
            elif entry["role"] == "assistant":
                turn = entry["turn"]
                # send Claude's own content back unchanged (thinking + tool_use blocks)
                messages.append({"role": "assistant", "content": turn.raw if turn.raw is not None else turn.text})
            elif entry["role"] == "tool":
                messages.append({
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": r.call_id,
                            "content": r.output if isinstance(r.output, str) else json.dumps(r.output, default=str),
                            "is_error": r.is_error,
                        }
                        for r in entry["results"]  # all results of one turn go back in one message
                    ],
                })
        return messages

    def next_turn(self, transcript: Transcript, tools: list[dict]) -> ModelTurn:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=self.to_messages(transcript),
            output_config={"effort": self.effort},
            # if a safety classifier declines, the API retries on a fallback model in the same call
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            return ModelTurn(text="Sorry, I can't help with that request.", raw=response.content)
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in response.content if b.type == "tool_use"]
        if response.stop_reason == "max_tokens" and calls:
            # a tool call cut off by the token limit may have incomplete input; do not run it
            return ModelTurn(text=text or "The answer was cut off. Please ask a narrower question.", raw=response.content)
        return ModelTurn(text=text, tool_calls=calls, raw=response.content)
