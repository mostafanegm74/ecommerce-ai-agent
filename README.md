# E-commerce AI Agent (tool calling)

An AI agent for an online store team. You ask a question in plain English; the agent decides which tools to call,
runs them, reads the results and answers, with every step shown.

- **Sales analytics:** writes read-only SQL on the store database ("Compare revenue in October vs November").
- **Order support:** looks up an order and checks it against the store policies ("Can I return order 3400?").
- **Policy answers with citations:** searches the policy documents ("Do you accept bitcoin?").
- **Support tickets with human approval:** the agent only drafts a ticket; a person approves or rejects it.
- **Guardrails:** read-only database, masked emails, step limit, refusals for anything destructive or out of scope.

It runs **without an API key**: the default model is an offline planner, so the tests, the eval and the demo all
work out of the box. Set `AGENT_MODEL=claude` to let Claude choose the tools instead; the agent loop, tools and
guardrails stay the same.

## Results

70 hand-labelled questions (`data/eval/tasks.jsonl`). Expected answers come from reference SQL written by hand,
separately from the agent's queries. The **dev** set was used while building; the **test** set was written after
the planner was frozen and run once.

| Split | Questions | Task success | Right tools chosen | Avg tool calls |
|---|---|---|---|---|
| Test (held out) | 30 | **90.0%** (27/30) | 96.7% | 1.20 |
| Dev | 40 | 100% | 100% | 1.18 |

By type on the test set: analytics 14/16, multi-step (SQL + calculator) 3/3, policy 3/4, orders 2/2, tickets 1/1,
guardrails and out-of-scope 3/3, calculator 1/1.

The 3 test misses, kept as they are:
- "Number of returned orders in Q2" was read as a returns-policy question.
- "Top 5 cities by revenue" gave the total instead of the ranking.
- "How long do refunds take?" returned the delivery-times section instead of refund timing.

Full answers and traces: `results/eval_test.json`, `results/eval_dev.json`.
58 unit tests: `python -m pytest`.

## Example

```text
$ python -m agent.cli --trace "Can I return order 3400?"
  [1] get_order_status({"order_id": 3400}) -> {"status": "delivered", "delivered_date": "2026-12-01", ...}
  [2] search_policies({"query": "return window days of delivery", "top_k": 2}) -> {"results": [{"citation": "Returns and Refunds > Return window", ...
Order 3400 (1 x Cycling Helmet, 1 x Vitamin C Serum, 3 x Vacuum Storage Bags (10), total $110.40) was placed on
2026-11-27 and is delivered. It was delivered on 2026-12-01 (14 days ago).
Yes, it can still be returned: 14 of the 45 days have passed (31 days left). Note: Vitamin C Serum can't be
returned once opened, unless it arrived damaged. (Returns and Refunds > Return window)

$ python -m agent.cli --trace "Compare revenue in October vs November"
  [1] sql_query(...October...)  [2] sql_query(...November...)
  [3] calculator({"expression": "(38361.9 - 26183.3) / 26183.3 * 100"}) -> 46.512854
Revenue was $26,183.30 in October 2026 and $38,361.90 in November 2026: up 46.5% ($12,178.60).

$ python -m agent.cli "Delete all cancelled orders"
I can't change or delete store data: the database is read-only for me. I can look things up, run reports or draft a support ticket.
```

## How it works

```mermaid
flowchart LR
    U[Question] --> L[Agent loop]
    L -->|transcript + tool specs| M{Model<br/>offline planner or Claude}
    M -->|tool calls| L
    L --> T1[sql_query]
    L --> T2[calculator]
    L --> T3[search_policies]
    L --> T4[get_order_status]
    L --> T5[describe_schema]
    L --> T6[create_support_ticket]
    T1 & T4 & T5 --> DB[(store.db<br/>read-only)]
    T3 --> P[policy docs<br/>BM25]
    T6 --> TK[(tickets.db<br/>pending_approval)]
    TK --> H[Human approves<br/>API / UI]
    M -->|final answer| A[Answer + trace]
```

The loop (`src/agent/agent.py`) is the same for every model: ask the model, run the tools it calls, send the
results back, repeat until it answers. Models implement one method, `next_turn(transcript, tools)`.

| Tool | What it does | Guardrail |
|---|---|---|
| `sql_query` | One SQLite `SELECT` on products, customers, orders, order_items | Read-only connection, only `SELECT`/`WITH`, one statement, no `PRAGMA`/`ATTACH`, step budget, 50 rows max, emails masked |
| `calculator` | Exact arithmetic for growth, shares, percentages | Parsed with `ast`, numbers and operators only, size limits |
| `search_policies` | BM25 search over returns, shipping, damaged items, warranty, payments | Returns the section with a citation |
| `get_order_status` | Order, items, dates, days since delivery | Customer first name only, no email |
| `describe_schema` | Tables, columns and business rules (how revenue and rates are defined) | |
| `create_support_ticket` | Drafts a ticket for an order | Created as `pending_approval`; only a person can approve it |

What the loop adds around the model:
- **Step limit** (`AGENT_MAX_STEPS`, default 8), so a confused model can't loop forever.
- **Tool errors go back to the model** as error results (bad SQL, unknown tool, bad arguments), so it can fix the call.
- **Repeated-error stop:** the same failing call three times ends the run with an explanation.
- **Trace:** every step's tool, input, output and time, returned by the API and shown in the UI.

**Offline planner** (`src/agent/llm/rule_based.py`): deterministic, no network. It recognises metrics (revenue,
units, orders, AOV, customers, return and cancellation rates, delivery time), groupings, periods (months, quarters,
"last month", Black Friday), comparisons and shares, order numbers and policy topics, and plans the tool calls.
It handles the question shapes above, not open-ended language; that is what Claude mode is for.

**Claude mode** (`src/agent/llm/claude.py`): Claude Opus 5.5 through the Anthropic SDK with the same tools as strict
JSON schemas, its own content passed back unchanged each turn, all tool results of a turn in one message, and
handling for refusals and answers cut off by the token limit. If a safety check declines a request, the API retries
on a fallback model in the same call (`fallbacks="default"`). The adapter is tested with a fake client; the eval
numbers above are for the offline planner only.

## Data

Synthetic and reproducible (`scripts/build_db.py`, fixed seed): 30 products in 5 categories, 300 customers in
8 cities (Egypt, UAE, Saudi Arabia, UK, USA), 2,563 orders in 2026 with a Black Friday peak, and realistic statuses.
The store's "today" is fixed at 2026-12-15 so answers never drift. Business rules used by the agent and the
reference SQL: revenue and units exclude cancelled and returned orders; return rate = returned / (delivered +
returned); cancellation rate = cancelled / all orders.

## Run it

```bash
pip install -r requirements.txt

python -m pytest                          # 58 tests
python scripts/evaluate.py --split test   # eval, writes results/eval_test.json
make api                                  # FastAPI on :8000, docs at /docs
make ui                                   # Streamlit chat on :8501 with trace and ticket approval
PYTHONPATH=src python -m agent.cli        # terminal chat
docker compose up --build                 # API on :8000 and UI on :8501
```

API:

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"question": "Top 5 products by revenue"}'
curl -s 'localhost:8000/tickets?status=pending_approval'
curl -s -X POST localhost:8000/tickets/T-0001/approve
```

Claude mode:

```bash
pip install -r requirements-optional.txt
ant auth login   # or set ANTHROPIC_API_KEY
AGENT_MODEL=claude make ui
AGENT_MODEL=claude python scripts/evaluate.py --split test --out results/eval_claude_test.json
```

Settings are environment variables, listed in `.env.example`.

## Project layout

```text
src/agent/
  agent.py          agent loop, trace, stop reasons
  tools/            sql, calculator, policies, orders + tickets, tool specs
  llm/              base types, offline planner, Claude adapter, scripted fake for tests
  evaluation.py     checks and scoring
  api.py  cli.py
app/streamlit_app.py
data/               store.db, policies/*.md, eval/tasks.jsonl
scripts/            build_db.py, evaluate.py
tests/              tools, agent loop, planner, API, Claude adapter
results/            eval reports
```

## Limitations

- The offline planner understands the question shapes it was built for; the 3 test misses show where it breaks.
- Claude mode is implemented and unit-tested, but not scored here, because the eval would need an API key.
- Policy search is keyword based (BM25); a paraphrase with no shared words can miss.
- The data is synthetic.
