"""A fake model that replays a fixed list of turns. Used in tests to drive the
agent loop through exact scenarios (multi-step, tool errors, loops)."""
from __future__ import annotations

from .base import ModelTurn, ToolCall, Transcript


class ScriptedModel:
    name = "scripted"

    def __init__(self, turns: list[ModelTurn | dict]):
        self.turns = [t if isinstance(t, ModelTurn) else self._from_dict(t, i) for i, t in enumerate(turns)]
        self.calls = 0
        self.seen: list[Transcript] = []

    @staticmethod
    def _from_dict(d: dict, i: int) -> ModelTurn:
        calls = [ToolCall(f"call_{i}_{j}", c["name"], c.get("arguments", {})) for j, c in enumerate(d.get("tool_calls", []))]
        return ModelTurn(text=d.get("text", ""), tool_calls=calls)

    def next_turn(self, transcript: Transcript, tools: list[dict]) -> ModelTurn:
        self.seen.append(list(transcript))
        turn = self.turns[min(self.calls, len(self.turns) - 1)]
        self.calls += 1
        return turn
