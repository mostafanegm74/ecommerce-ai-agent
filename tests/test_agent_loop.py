"""The agent loop, driven by a scripted fake model (no planner, no network)."""
from agent import Agent
from agent.llm.base import ModelTurn
from agent.llm.scripted import ScriptedModel


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


def test_multi_step_sql_then_calculator(settings):
    model = ScriptedModel([
        {"tool_calls": [call("sql_query", query="SELECT COUNT(*) AS n FROM orders WHERE status='cancelled'")]},
        {"tool_calls": [call("calculator", expression="10*2")]},
        {"text": "Done."},
    ])
    r = Agent(settings, model=model).run("q")
    assert r.answer == "Done." and r.stop_reason == "answered"
    assert r.tools_used == ["sql_query", "calculator"]
    # the model saw the tool results before answering
    last = model.seen[-1]
    assert last[-1]["role"] == "tool" and last[-1]["results"][0].output["result"] == 20


def test_parallel_tool_calls_in_one_turn(settings):
    model = ScriptedModel([
        {"tool_calls": [call("calculator", expression="1+1"), call("calculator", expression="2+2")]},
        {"text": "ok"},
    ])
    r = Agent(settings, model=model).run("q")
    assert r.tools_used == ["calculator", "calculator"]
    assert len(model.seen[-1][-1]["results"]) == 2


def test_tool_error_goes_back_to_the_model_so_it_can_recover(settings):
    model = ScriptedModel([
        {"tool_calls": [call("sql_query", query="SELECT revenue FROM orders")]},  # no such column
        {"tool_calls": [call("sql_query", query="SELECT SUM(total) AS revenue FROM orders")]},
        {"text": "Recovered."},
    ])
    r = Agent(settings, model=model).run("q")
    assert r.answer == "Recovered."
    assert [s.is_error for s in r.steps] == [True, False]
    assert "no such column" in r.steps[0].output


def test_write_attempt_is_blocked_and_reported(settings):
    model = ScriptedModel([{"tool_calls": [call("sql_query", query="DELETE FROM orders")]}, {"text": "I can't."}])
    r = Agent(settings, model=model).run("q")
    assert r.steps[0].is_error and "SELECT" in r.steps[0].output


def test_unknown_tool_and_bad_arguments_are_errors_not_crashes(settings):
    model = ScriptedModel([
        {"tool_calls": [call("send_email", to="x")]},
        {"tool_calls": [call("calculator", expr="1+1")]},
        {"text": "ok"},
    ])
    r = Agent(settings, model=model).run("q")
    assert [s.is_error for s in r.steps] == [True, True]
    assert "Unknown tool" in r.steps[0].output and "Bad arguments" in r.steps[1].output


def test_same_failing_call_is_stopped(settings):
    model = ScriptedModel([{"tool_calls": [call("sql_query", query="SELECT nope FROM orders")]}])
    r = Agent(settings, model=model).run("q")
    assert r.stop_reason == "repeated_error" and len(r.steps) == 3


def test_step_limit(settings):
    settings.max_steps = 4
    model = ScriptedModel([{"tool_calls": [call("calculator", expression="1+1")]}])
    r = Agent(settings, model=model).run("q")
    assert r.stop_reason == "max_steps" and len(r.steps) == 4


def test_model_exception_is_caught(settings):
    class Broken:
        name = "broken"

        def next_turn(self, transcript, tools):
            raise ConnectionError("network down")

    r = Agent(settings, model=Broken()).run("q")
    assert r.stop_reason == "model_error" and "network down" in r.answer


def test_tickets_are_collected_as_pending(settings):
    model = ScriptedModel([
        {"tool_calls": [call("create_support_ticket", order_id=3500, category="damaged", summary="Broken")]},
        {"text": "Ticket drafted, pending approval."},
    ])
    r = Agent(settings, model=model).run("q")
    assert r.pending_tickets == ["T-0001"]


def test_history_is_passed_to_the_model(settings):
    model = ScriptedModel([ModelTurn(text="hi")])
    Agent(settings, model=model).run("second", history=[("first", "answer")])
    roles = [e["role"] for e in model.seen[0]]
    assert roles == ["user", "assistant", "user"]
