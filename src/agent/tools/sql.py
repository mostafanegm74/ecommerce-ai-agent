"""Read-only SQL tool with guardrails.

Safety layers, from outside in:
1. The database is opened read-only (sqlite URI mode=ro), so writes fail at the engine.
2. Only one SELECT / WITH statement is accepted; PRAGMA, ATTACH, DDL and DML are refused.
3. A step budget stops runaway queries (e.g. accidental cross joins).
4. Results are capped at `max_rows`, and any `email` column is masked.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from ..errors import ToolError

SCHEMA_DOC = {
    "products": "product_id INTEGER PK, name TEXT, category TEXT (Electronics | Home & Kitchen | Fashion | Beauty | Sports), price REAL (list price, USD)",
    "customers": "customer_id INTEGER PK, name TEXT, email TEXT (masked in results), city TEXT, country TEXT, signup_date TEXT YYYY-MM-DD",
    "orders": "order_id INTEGER PK, customer_id INTEGER FK, order_date TEXT YYYY-MM-DD, status TEXT (processing | shipped | delivered | cancelled | returned), shipped_date TEXT, delivered_date TEXT, total REAL (USD)",
    "order_items": "order_id INTEGER FK, product_id INTEGER FK, quantity INTEGER, unit_price REAL (price paid per unit, USD)",
}

BUSINESS_RULES = [
    "Revenue = SUM(order_items.quantity * order_items.unit_price) over orders whose status is NOT 'cancelled' or 'returned'.",
    "Units sold use the same status rule as revenue.",
    "An order count includes every status unless the question names a status.",
    "Average order value = revenue / number of orders that count for revenue.",
    "Return rate = returned / (delivered + returned) orders. Cancellation rate = cancelled / all orders.",
    "Dates are ISO strings, so filter with order_date >= '2026-03-01' AND order_date < '2026-04-01'.",
    "Data covers 2026-01-01 to 2026-12-14. The store's 'today' is 2026-12-15.",
]

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|truncate|grant)\b",
    re.IGNORECASE,
)


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    return re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)


def validate_select(sql: str) -> str:
    """Return the cleaned statement or raise ToolError."""
    if not sql or not sql.strip():
        raise ToolError("Empty query.")
    clean = _strip_comments(sql).strip().rstrip(";").strip()
    if ";" in clean:
        raise ToolError("Only one statement is allowed.")
    if not re.match(r"^(select|with)\b", clean, re.IGNORECASE):
        raise ToolError("Only read-only SELECT queries are allowed.")
    # look for write keywords outside string literals
    no_strings = re.sub(r"'(?:[^']|'')*'", "''", clean)
    m = _FORBIDDEN.search(no_strings)
    if m:
        raise ToolError(f"Keyword '{m.group(1).upper()}' is not allowed: the database is read-only.")
    return clean


def _mask_email(value):
    if isinstance(value, str) and "@" in value:
        user, _, domain = value.partition("@")
        return f"{user[:1]}***@{domain}"
    return value


class SQLTool:
    def __init__(self, db_path: Path, max_rows: int = 50, max_steps: int = 5_000_000):
        self.db_path = Path(db_path)
        self.max_rows = max_rows
        self.max_steps = max_steps
        if not self.db_path.exists():
            raise FileNotFoundError(f"{self.db_path} not found. Run: python scripts/build_db.py")

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
        counter = {"n": 0}

        def guard():
            counter["n"] += 1
            return 1 if counter["n"] * 1000 > self.max_steps else 0

        con.set_progress_handler(guard, 1000)
        return con

    def run(self, query: str) -> dict:
        sql = validate_select(query)
        con = self._connect()
        try:
            cur = con.execute(sql)
            cols = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(self.max_rows + 1)
        except sqlite3.OperationalError as e:
            msg = str(e)
            if "interrupted" in msg:
                raise ToolError("Query took too long and was stopped. Add filters or a LIMIT.") from e
            raise ToolError(f"SQL error: {msg}") from e
        except sqlite3.DatabaseError as e:
            raise ToolError(f"SQL error: {e}") from e
        finally:
            con.close()
        truncated = len(rows) > self.max_rows
        rows = rows[: self.max_rows]
        email_idx = {i for i, c in enumerate(cols) if "email" in c.lower()}
        out_rows = [
            [_mask_email(v) if i in email_idx else (round(v, 2) if isinstance(v, float) else v) for i, v in enumerate(r)]
            for r in rows
        ]
        return {"columns": cols, "rows": out_rows, "row_count": len(out_rows), "truncated": truncated}

    def scalar(self, query: str):
        res = self.run(query)
        if not res["rows"]:
            return None
        return res["rows"][0][0]


def describe_schema(today: str) -> dict:
    return {"tables": SCHEMA_DOC, "rules": BUSINESS_RULES, "today": today}
