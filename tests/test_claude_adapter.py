"""The Claude adapter, with a fake client: checks the request shape and the
message conversion without a network call or API key."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("anthropic")

from agent import Agent  # noqa: E402
from agent.llm.base import ModelTurn, ToolCall, ToolResult  # noqa: E402
from agent.llm.claude import ClaudeModel  # noqa: E402


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kw):
        self.requests.append(kw)
        return self.responses.pop(0)


def text(t):
    return NS(type="text", text=t)


def tool_use(id, name, inp):
    return NS(type="tool_use", id=id, name=name, input=inp)


def test_to_messages_keeps_raw_content_and_groups_tool_results():
    raw = [tool_use("tu_1", "calculator", {"expression": "1+1"}), tool_use("tu_2", "calculator", {"expression": "2+2"})]
    transcript = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "turn": ModelTurn(tool_calls=[ToolCall("tu_1", "calculator", {}), ToolCall("tu_2", "calculator", {})], raw=raw)},
        {"role": "tool", "results": [ToolResult("tu_1", "calculator", {"result": 2}), ToolResult("tu_2", "calculator", "boom", True)]},
    ]
    msgs = ClaudeModel.to_messages(transcript)
    assert msgs[1] == {"role": "assistant", "content": raw}
    assert len(msgs) == 3 and [b["tool_use_id"] for b in msgs[2]["content"]] == ["tu_1", "tu_2"]
    assert msgs[2]["content"][1]["is_error"] is True


def test_full_loop_with_fake_claude(settings):
    fake = FakeClient([
        NS(stop_reason="tool_use", content=[tool_use("tu_1", "calculator", {"expression": "15/100*2400"})]),
        NS(stop_reason="end_turn", content=[text("15% of 2400 is 360.")]),
    ])
    settings.model = "claude"
    agent = Agent(settings, model=ClaudeModel(settings, client=fake))
    r = agent.run("What's 15% of 2400?")
    assert r.answer == "15% of 2400 is 360." and r.tools_used == ["calculator"]
    req = fake.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["fallbacks"] == "default" and req["output_config"]["effort"] == "medium"
    assert {t["name"] for t in req["tools"]} >= {"sql_query", "calculator"}
    assert all(t["strict"] for t in req["tools"])
    assert "tool_choice" not in req
    second = fake.requests[1]["messages"]
    assert second[-1]["content"][0]["type"] == "tool_result"


def test_refusal_and_cut_off_tool_call_are_not_run(settings):
    fake = FakeClient([NS(stop_reason="refusal", content=[])])
    m = ClaudeModel(settings, client=fake)
    assert m.next_turn([{"role": "user", "content": "x"}], []).tool_calls == []
    fake = FakeClient([NS(stop_reason="max_tokens", content=[tool_use("tu", "sql_query", {"query": "SEL"})])])
    turn = ClaudeModel(settings, client=fake).next_turn([{"role": "user", "content": "x"}], [])
    assert turn.tool_calls == [] and "cut off" in turn.text
