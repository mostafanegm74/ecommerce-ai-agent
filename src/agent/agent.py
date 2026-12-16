"""The agent loop: ask the model, run the tools it calls, repeat until it answers.

The loop is the same for every model (offline planner, Claude, or a scripted
fake in tests). It adds the things a production agent needs:
- a step limit, so a confused model cannot loop forever;
- tool errors returned to the model as error results, so it can recover;
- a check that stops the same failing call from being repeated;
- a full trace of every step (tool, input, output, time) for the UI and logs;
- write tools that only create drafts for a human to approve.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from .config import Settings
from .errors import ToolError
from .llm.base import ChatModel, ModelTurn, ToolResult, Transcript
from .tools import Toolbox


@dataclass
class Step:
    tool: str
    arguments: dict
    output: Any
    is_error: bool
    ms: float


@dataclass
class AgentResult:
    answer: str
    steps: list[Step] = field(default_factory=list)
    stop_reason: str = "answered"  # answered | max_steps | repeated_error | model_error
    model: str = ""
    pending_tickets: list[str] = field(default_factory=list)

    @property
    def tools_used(self) -> list[str]:
        return [s.tool for s in self.steps]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tools_used"] = self.tools_used
        return d


def build_model(settings: Settings, toolbox: Toolbox) -> ChatModel:
    if settings.model == "claude":
        from .llm.claude import ClaudeModel

        return ClaudeModel(settings)
    from .llm.rule_based import RuleBasedModel

    return RuleBasedModel(toolbox, settings)


class Agent:
    def __init__(self, settings: Settings | None = None, model: ChatModel | None = None, toolbox: Toolbox | None = None):
        self.settings = settings or Settings()
        self.toolbox = toolbox or Toolbox(self.settings)
        self.model = model or build_model(self.settings, self.toolbox)

    def _run_tool(self, name: str, args: dict) -> tuple[Any, bool]:
        if name not in self.toolbox:
            return f"Unknown tool '{name}'. Available: {', '.join(self.toolbox.tools)}", True
        try:
            return self.toolbox[name].func(**(args or {})), False
        except ToolError as e:
            return str(e), True
        except TypeError as e:  # wrong or missing arguments
            return f"Bad arguments for {name}: {e}", True

    def run(self, question: str, history: list[tuple[str, str]] | None = None) -> AgentResult:
        transcript: Transcript = []
        for user_msg, answer in history or []:
            transcript.append({"role": "user", "content": user_msg})
            transcript.append({"role": "assistant", "turn": ModelTurn(text=answer)})
        transcript.append({"role": "user", "content": question})

        result = AgentResult(answer="", model=self.model.name)
        error_counts: dict[str, int] = {}
        specs = self.toolbox.specs()

        for _ in range(self.settings.max_steps):
            try:
                turn = self.model.next_turn(transcript, specs)
            except Exception as e:  # network, auth, refusal ...
                result.answer = f"Sorry, the model could not answer right now ({type(e).__name__}: {e})."
                result.stop_reason = "model_error"
                return result
            transcript.append({"role": "assistant", "turn": turn})
            if not turn.tool_calls:
                result.answer = turn.text.strip()
                return result

            results = []
            for call in turn.tool_calls:
                t0 = time.perf_counter()
                output, is_error = self._run_tool(call.name, call.arguments)
                ms = round((time.perf_counter() - t0) * 1000, 1)
                result.steps.append(Step(call.name, call.arguments, output, is_error, ms))
                results.append(ToolResult(call.id, call.name, output, is_error))
                if not is_error and isinstance(output, dict) and output.get("status") == "pending_approval":
                    result.pending_tickets.append(output["ticket_id"])
                if is_error:
                    key = call.name + json.dumps(call.arguments, sort_keys=True, default=str)
                    error_counts[key] = error_counts.get(key, 0) + 1
                    if error_counts[key] >= 3:
                        result.answer = f"I stopped because the same {call.name} call kept failing: {output}"
                        result.stop_reason = "repeated_error"
                        return result
            transcript.append({"role": "tool", "results": results})

        result.answer = (
            f"I could not finish within {self.settings.max_steps} steps. "
            "Try a narrower question, e.g. one month or one product."
        )
        result.stop_reason = "max_steps"
        return result
