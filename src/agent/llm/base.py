"""Provider-neutral types shared by the agent loop and the models."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ModelTurn:
    """One reply from a model: optional text plus zero or more tool calls."""
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None  # provider-specific content, sent back unchanged on the next request


@dataclass
class ToolResult:
    call_id: str
    name: str
    output: Any
    is_error: bool = False


# A transcript is a list of these entries:
#   {"role": "user", "content": str}
#   {"role": "assistant", "turn": ModelTurn}
#   {"role": "tool", "results": list[ToolResult]}
Transcript = list[dict]


class ChatModel(Protocol):
    name: str

    def next_turn(self, transcript: Transcript, tools: list[dict]) -> ModelTurn:
        ...
