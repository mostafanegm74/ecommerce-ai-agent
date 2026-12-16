"""Order lookup and support tickets.

Tickets are the agent's only write action, so they are drafts: the agent can
create a ticket with status `pending_approval`, and only a human (API endpoint
or Streamlit button) can approve or reject it.
"""
from __future__ import annotations

import sqlite3
from datetime import date, datetime
from pathlib import Path

from ..errors import ToolError
from .sql import SQLTool

TICKET_CATEGORIES = ["return", "damaged", "late_delivery", "warranty", "cancellation", "other"]


def get_order_status(sql: SQLTool, order_id: int, today: date) -> dict:
    try:
        oid = int(order_id)
    except (TypeError, ValueError) as e:
        raise ToolError("order_id must be a number, e.g. 1042.") from e
    res = sql.run(
        "SELECT o.order_id, o.order_date, o.status, o.shipped_date, o.delivered_date, o.total, "
        f"c.name, c.city, c.country FROM orders o JOIN customers c USING(customer_id) WHERE o.order_id = {oid}"
    )
    if not res["rows"]:
        raise ToolError(f"Order {oid} was not found. Order numbers run from 1001 to 3563.")
    r = res["rows"][0]
    items = sql.run(
        "SELECT p.name, p.category, i.quantity, i.unit_price FROM order_items i "
        f"JOIN products p USING(product_id) WHERE i.order_id = {oid}"
    )["rows"]
    order = {
        "order_id": r[0],
        "order_date": r[1],
        "status": r[2],
        "shipped_date": r[3],
        "delivered_date": r[4],
        "total": r[5],
        "customer_first_name": r[6].split()[0],
        "ship_to": f"{r[7]}, {r[8]}",
        "items": [{"product": n, "category": c, "quantity": q, "unit_price": p} for n, c, q, p in items],
    }
    if r[4]:
        order["days_since_delivery"] = (today - date.fromisoformat(r[4])).days
    if r[3] and not r[4]:
        order["days_since_shipped"] = (today - date.fromisoformat(r[3])).days
    return order


class TicketStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._con() as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS tickets (ticket_id TEXT PRIMARY KEY, order_id INTEGER, category TEXT, "
                "summary TEXT, status TEXT, created_at TEXT, decided_at TEXT)"
            )

    def _con(self):
        return sqlite3.connect(self.path)

    def create(self, sql: SQLTool, order_id: int, category: str, summary: str) -> dict:
        if category not in TICKET_CATEGORIES:
            raise ToolError(f"category must be one of {TICKET_CATEGORIES}")
        summary = (summary or "").strip()
        if not 5 <= len(summary) <= 500:
            raise ToolError("summary must be 5-500 characters.")
        try:
            oid = int(order_id)
        except (TypeError, ValueError) as e:
            raise ToolError("order_id must be a number.") from e
        if sql.scalar(f"SELECT COUNT(*) FROM orders WHERE order_id = {oid}") == 0:
            raise ToolError(f"Order {oid} was not found, so no ticket was created.")
        with self._con() as con:
            open_same = con.execute(
                "SELECT ticket_id FROM tickets WHERE order_id=? AND category=? AND status='pending_approval'",
                (oid, category),
            ).fetchone()
            if open_same:
                return {"ticket_id": open_same[0], "status": "pending_approval", "note": "A pending ticket already exists."}
            n = con.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] + 1
            tid = f"T-{n:04d}"
            con.execute(
                "INSERT INTO tickets VALUES (?,?,?,?,?,?,NULL)",
                (tid, oid, category, summary, "pending_approval", datetime.now().isoformat(timespec="seconds")),
            )
        return {"ticket_id": tid, "order_id": oid, "category": category, "status": "pending_approval",
                "note": "Draft only. A team member must approve it before it is sent."}

    def decide(self, ticket_id: str, approve: bool) -> dict:
        with self._con() as con:
            row = con.execute("SELECT status FROM tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
            if not row:
                raise KeyError(ticket_id)
            if row[0] != "pending_approval":
                return self.get(ticket_id)
            con.execute(
                "UPDATE tickets SET status=?, decided_at=? WHERE ticket_id=?",
                ("approved" if approve else "rejected", datetime.now().isoformat(timespec="seconds"), ticket_id),
            )
        return self.get(ticket_id)

    def get(self, ticket_id: str) -> dict:
        with self._con() as con:
            con.row_factory = sqlite3.Row
            row = con.execute("SELECT * FROM tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
        if not row:
            raise KeyError(ticket_id)
        return dict(row)

    def list(self, status: str | None = None) -> list[dict]:
        with self._con() as con:
            con.row_factory = sqlite3.Row
            if status:
                rows = con.execute("SELECT * FROM tickets WHERE status=? ORDER BY ticket_id", (status,)).fetchall()
            else:
                rows = con.execute("SELECT * FROM tickets ORDER BY ticket_id").fetchall()
        return [dict(r) for r in rows]
