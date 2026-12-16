"""Tool registry: every tool has a name, a description, a JSON schema and a function.

The same definitions are used by the offline planner and sent to Claude as
tool definitions, so both models see exactly the same tools.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..config import Settings
from .calculator import calculate
from .orders import TICKET_CATEGORIES, TicketStore, get_order_status
from .policies import PolicyIndex
from .sql import SQLTool, describe_schema


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    func: Callable[..., Any]
    writes: bool = False  # True for tools that change state (need human approval downstream)

    def to_anthropic(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema, "strict": True}


def _schema(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required if required is not None else list(props),
            "additionalProperties": False}


@dataclass
class Toolbox:
    settings: Settings
    tools: dict[str, Tool] = field(default_factory=dict)

    def __post_init__(self):
        s = self.settings
        self.sql = SQLTool(s.db_path, max_rows=s.max_rows)
        self.policies = PolicyIndex(s.policies_dir)
        self.tickets = TicketStore(s.tickets_path)
        today = s.today.isoformat()
        for t in [
            Tool(
                "describe_schema",
                "Show the store database tables, columns and business rules (how revenue, units and rates are defined). "
                "Call this before writing SQL if you are not sure about a column.",
                _schema({}),
                lambda: describe_schema(today),
            ),
            Tool(
                "sql_query",
                "Run ONE read-only SQLite SELECT query on the store database (tables: products, customers, orders, "
                "order_items) and get rows back. Use it for sales, revenue, counts, rankings and trends. "
                "Max 50 rows; email values are masked.",
                _schema({"query": {"type": "string", "description": "A single SQLite SELECT statement."}}),
                lambda query: self.sql.run(query),
            ),
            Tool(
                "calculator",
                "Evaluate an arithmetic expression exactly, e.g. '(41423.3 - 27994.5) / 27994.5 * 100'. "
                "Use it for percentages, growth and any math on numbers from other tools.",
                _schema({"expression": {"type": "string"}}),
                lambda expression: calculate(expression),
            ),
            Tool(
                "search_policies",
                "Search the store's policy documents (returns, refunds, shipping, damaged items, warranty, payments). "
                "Returns the best matching sections with a citation.",
                _schema({"query": {"type": "string"}, "top_k": {"type": "integer", "description": "1-5, default 3"}},
                        required=["query", "top_k"]),
                lambda query, top_k=3: self.policies.search(query, top_k),
            ),
            Tool(
                "get_order_status",
                "Look up one order by its number: status, dates, items, total and days since delivery.",
                _schema({"order_id": {"type": "integer"}}),
                lambda order_id: get_order_status(self.sql, order_id, s.today),
            ),
            Tool(
                "create_support_ticket",
                "Create a DRAFT support ticket for an order (e.g. a return, a damaged item, a late delivery). "
                "The ticket waits for a human to approve it; tell the customer it is pending.",
                _schema({
                    "order_id": {"type": "integer"},
                    "category": {"type": "string", "enum": TICKET_CATEGORIES},
                    "summary": {"type": "string", "description": "One or two sentences for the support team."},
                }),
                lambda order_id, category, summary: self.tickets.create(self.sql, order_id, category, summary),
                writes=True,
            ),
        ]:
            self.tools[t.name] = t

    def __getitem__(self, name: str) -> Tool:
        return self.tools[name]

    def __contains__(self, name: str) -> bool:
        return name in self.tools

    def specs(self) -> list[dict]:
        return [t.to_anthropic() for t in self.tools.values()]
