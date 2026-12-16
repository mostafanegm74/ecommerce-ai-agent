"""Run the agent on the labelled task set and save the scores.

    python scripts/evaluate.py              # dev + test, offline planner
    python scripts/evaluate.py --split test
    AGENT_MODEL=claude python scripts/evaluate.py --split test --out results/eval_claude_test.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import Agent, Settings  # noqa: E402
from agent.evaluation import evaluate, load_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])
    ap.add_argument("--tasks", default=str(ROOT / "data/eval/tasks.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    # draft tickets made during the eval go to a throwaway database
    os.environ["TICKETS_DB"] = str(Path(tempfile.mkdtemp()) / "eval_tickets.db")
    agent = Agent(Settings())
    report = evaluate(agent, load_tasks(Path(a.tasks), a.split))
    report["split"] = a.split

    out = Path(a.out or ROOT / f"results/eval_{a.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{report['model']} | {a.split}: {report['n']} tasks")
    print(f"  task success           {report['task_success']:.1%}")
    print(f"  tool selection         {report['tool_selection_accuracy']:.1%}")
    print(f"  avg tool calls / task  {report['avg_tool_calls']}")
    for cat, score in report["by_category"].items():
        print(f"    {cat:<14} {score}")
    for r in report["results"]:
        if not r["passed"] or a.verbose:
            print(f"  {'PASS' if r['passed'] else 'FAIL'} {r['id']} {r['question']!r}: {'; '.join(r['problems'])}")
            if a.verbose or not r["passed"]:
                print("      ", r["answer"][:300].replace("\n", " | "))
    print(f"saved {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    main()
