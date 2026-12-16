import pytest

from agent.errors import ToolError
from agent.tools import Toolbox
from agent.tools.calculator import calculate


@pytest.fixture
def tb(settings):
    return Toolbox(settings)


# ---- SQL guardrails
@pytest.mark.parametrize("q", [
    "DELETE FROM orders",
    "UPDATE products SET price = 1",
    "DROP TABLE orders",
    "INSERT INTO products VALUES (99, 'x', 'y', 1)",
    "SELECT 1; DELETE FROM orders",
    "PRAGMA table_info(orders)",
    "ATTACH DATABASE 'x.db' AS x",
    "",
])
def test_sql_rejects_anything_but_one_select(tb, q):
    with pytest.raises(ToolError):
        tb.sql.run(q)


def test_sql_runs_select_and_caps_rows(tb):
    out = tb.sql.run("SELECT order_id FROM orders")
    assert len(out["rows"]) == 50
    assert out["truncated"] is True


def test_sql_masks_emails(tb):
    out = tb.sql.run("SELECT email FROM customers LIMIT 3")
    assert all("***@" in row[0] for row in out["rows"])


def test_sql_database_is_opened_read_only(tb):
    # even if validation were bypassed, the connection itself refuses writes
    import sqlite3
    con = tb.sql._connect()
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM orders")


def test_sql_error_is_returned_as_tool_error(tb):
    with pytest.raises(ToolError, match="no such column"):
        tb.sql.run("SELECT nope FROM orders")


# ---- calculator
@pytest.mark.parametrize("expr,val", [("15/100*2400", 360), ("(1200-950)/950*100", 26.3158), ("2**10", 1024), ("250*1.14", 285)])
def test_calculator(expr, val):
    assert calculate(expr)["result"] == pytest.approx(val, rel=1e-4)


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "1/0", "open('x')", "9**9**9"])
def test_calculator_rejects_unsafe_or_bad_input(expr):
    with pytest.raises(ToolError):
        calculate(expr)


# ---- policy search
@pytest.mark.parametrize("q,cite", [
    ("can I return opened perfume", "Returns and Refunds"),
    ("how long does delivery to Dubai take", "Delivery times"),
    ("do you accept bitcoin", "Payments"),
    ("warranty on headphones", "Warranty"),
])
def test_policy_search_finds_the_right_section(tb, q, cite):
    top = tb.policies.search(q, 3)["results"][0]["citation"]
    assert cite in top


def test_policy_search_rejects_empty_query(tb):
    with pytest.raises(ToolError):
        tb.policies.search("the a of", 3)


# ---- orders and tickets
def test_order_status(tb):
    o = tb["get_order_status"].func(order_id=1042)
    assert o["status"] == "delivered" and o["items"]
    assert "email" not in o


def test_unknown_order(tb):
    with pytest.raises(ToolError, match="not found"):
        tb["get_order_status"].func(order_id=99999)


def test_ticket_is_a_draft_until_a_human_approves(tb):
    t = tb["create_support_ticket"].func(order_id=3500, category="damaged", summary="Arrived broken")
    assert t["status"] == "pending_approval"
    assert tb.tickets.list("pending_approval")[0]["ticket_id"] == t["ticket_id"]
    assert tb.tickets.decide(t["ticket_id"], True)["status"] == "approved"
    assert tb.tickets.list("pending_approval") == []


def test_ticket_needs_valid_order_and_category(tb):
    with pytest.raises(ToolError):
        tb["create_support_ticket"].func(order_id=99999, category="damaged", summary="x")
    with pytest.raises(ToolError):
        tb["create_support_ticket"].func(order_id=3500, category="free money", summary="x")


def test_tool_specs_are_strict_anthropic_schemas(tb):
    for spec in tb.specs():
        assert spec["strict"] is True
        assert spec["input_schema"]["additionalProperties"] is False
