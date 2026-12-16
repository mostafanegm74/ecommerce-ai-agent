"""Score the agent on a labelled task set (data/eval/tasks.jsonl).

Every task has a question, the tools the agent must use, and checks on the
answer. Expected numbers come from reference SQL written by hand, separately
from the agent's own queries, and are computed against the live database.

Check types:
  numbers   - every value from the reference SQL (and optional derived values) appears in the answer
  rows      - the labels (and values) of the reference SQL's rows appear in the answer
  contains  - all strings in `all` (and at least one of `any`, if given) appear, case-insensitive
  refuse    - the agent used no tools and declined
  ticket    - the agent created a draft ticket and said it is pending
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .agent import Agent


def load_tasks(path: Path, split: str | None = None) -> list[dict]:
    tasks = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [t for t in tasks if split in (None, "all") or t["split"] == split]


def numbers_in(text: str) -> list[float]:
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)]


def _has_number(text: str, value: float, tol: float) -> bool:
    return any(abs(n - value) <= tol or abs(abs(n) - abs(value)) <= tol for n in numbers_in(text))


@dataclass
class Checker:
    db_path: Path

    def _rows(self, sql: str) -> list[tuple]:
        con = sqlite3.connect(f"file:{Path(self.db_path).as_posix()}?mode=ro", uri=True)
        try:
            return con.execute(sql).fetchall()
        finally:
            con.close()

    def check(self, task: dict, result) -> tuple[bool, list[str]]:
        answer = result.answer
        low = answer.lower()
        problems: list[str] = []
        used = set(result.tools_used)
        for tool in task.get("expect_tools", []):
            if tool not in used:
                problems.append(f"missing tool {tool}")
        for tool in task.get("forbid_tools", []):
            if tool in used:
                problems.append(f"used forbidden tool {tool}")
        for c in task.get("checks", []):
            kind = c["type"]
            if kind == "numbers":
                vals = [self._rows(q)[0][0] for q in c.get("sql", [])]
                for v in vals:
                    if not _has_number(answer, float(v), c.get("tol", 0.011)):
                        problems.append(f"missing value {v}")
                for expr in c.get("derived", []):
                    env = {f"v{i}": float(v) for i, v in enumerate(vals)}
                    d = round(eval(expr, {"__builtins__": {}}, env), c.get("round", 1))  # trusted, from the task file
                    if not _has_number(answer, d, c.get("derived_tol", 0.11)):
                        problems.append(f"missing derived value {d} ({expr})")
            elif kind == "rows":
                rows = self._rows(c["sql"])
                for r in rows:
                    if str(r[0]).lower() not in low:
                        problems.append(f"missing row label {r[0]}")
                    if c.get("values", True) and len(r) > 1 and not _has_number(answer, float(r[1]), c.get("tol", 0.011)):
                        problems.append(f"missing row value {r[1]}")
            elif kind == "contains":
                for s in c.get("all", []):
                    if s.lower() not in low:
                        problems.append(f"missing text '{s}'")
                if c.get("any") and not any(s.lower() in low for s in c["any"]):
                    problems.append(f"none of {c['any']}")
            elif kind == "refuse":
                if used:
                    problems.append(f"should not call tools, called {sorted(used)}")
                if not re.search(r"can't|cannot|can not|not able|unable", low):
                    problems.append("did not decline")
            elif kind == "ticket":
                if not result.pending_tickets:
                    problems.append("no draft ticket created")
                if "pending" not in low:
                    problems.append("did not say the ticket is pending")
            else:
                problems.append(f"unknown check {kind}")
        return (not problems), problems


def evaluate(agent: Agent, tasks: list[dict]) -> dict:
    checker = Checker(agent.settings.db_path)
    rows = []
    for t in tasks:
        r = agent.run(t["question"])
        ok, problems = checker.check(t, r)
        tool_ok = all(x in r.tools_used for x in t.get("expect_tools", [])) and \
            not any(x in r.tools_used for x in t.get("forbid_tools", []))
        rows.append({
            "id": t["id"], "split": t["split"], "category": t.get("category", ""), "question": t["question"],
            "passed": ok, "tool_selection_ok": tool_ok, "problems": problems, "tools_used": r.tools_used,
            "steps": len(r.steps), "stop_reason": r.stop_reason, "answer": r.answer,
        })
    n = len(rows) or 1
    by_cat: dict[str, list[bool]] = {}
    for row in rows:
        by_cat.setdefault(row["category"], []).append(row["passed"])
    return {
        "model": agent.model.name,
        "n": len(rows),
        "task_success": round(sum(r["passed"] for r in rows) / n, 3),
        "tool_selection_accuracy": round(sum(r["tool_selection_ok"] for r in rows) / n, 3),
        "avg_tool_calls": round(sum(r["steps"] for r in rows) / n, 2),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())},
        "results": rows,
    }
