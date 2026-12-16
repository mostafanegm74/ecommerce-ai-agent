"""Streamlit demo: chat with the agent, see every tool call, approve tickets.

    streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent import Agent  # noqa: E402

st.set_page_config(page_title="E-commerce AI Agent", page_icon="🛒", layout="wide")


@st.cache_resource
def get_agent() -> Agent:
    return Agent()


agent = get_agent()
EXAMPLES = [
    "Compare revenue in October vs November",
    "Top 5 products by revenue",
    "What percentage of revenue came from Electronics?",
    "Can I return order 3400?",
    "Order 3500 arrived broken, please open a ticket",
    "Delete all cancelled orders",
]

with st.sidebar:
    st.header("E-commerce AI Agent")
    st.caption(f"Model: `{agent.model.name}` · {len(agent.toolbox.tools)} tools")
    st.markdown("**Try:**")
    for ex in EXAMPLES:
        if st.button(ex, width="stretch"):
            st.session_state.pending = ex
    st.divider()
    st.subheader("Tickets waiting for approval")
    pending = agent.toolbox.tickets.list("pending_approval")
    if not pending:
        st.caption("None. The agent only drafts tickets; a human approves them here.")
    for t in pending:
        with st.container(border=True):
            st.markdown(f"**{t['ticket_id']}** · order {t['order_id']} · {t['category']}")
            st.caption(t["summary"])
            c1, c2 = st.columns(2)
            if c1.button("Approve", key=f"a{t['ticket_id']}"):
                agent.toolbox.tickets.decide(t["ticket_id"], True)
                st.rerun()
            if c2.button("Reject", key=f"r{t['ticket_id']}"):
                agent.toolbox.tickets.decide(t["ticket_id"], False)
                st.rerun()

st.title("Ask the store agent")
st.caption("Sales analytics from SQL, order lookups, policy answers with citations, and support tickets "
           "that wait for human approval.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_trace(steps: list[dict]) -> None:
    if not steps:
        return
    with st.expander(f"Tool calls ({len(steps)})"):
        for i, s in enumerate(steps, 1):
            st.markdown(f"**{i}. `{s['tool']}`** · {s['ms']} ms" + (" · error" if s["is_error"] else ""))
            st.code(json.dumps(s["arguments"], indent=2), language="json")
            out = s["output"]
            if isinstance(out, dict) and "rows" in out:
                st.dataframe(pd.DataFrame(out["rows"], columns=out["columns"]), width="stretch")
            else:
                st.code(out if isinstance(out, str) else json.dumps(out, indent=2, default=str)[:3000])


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        render_trace(m.get("steps", []))

question = st.chat_input("e.g. How many air fryers did we sell in November?") or st.session_state.pop("pending", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    past = st.session_state.messages[:-1]  # complete user/assistant pairs
    history = [(past[i]["content"], past[i + 1]["content"]) for i in range(0, len(past) - 1, 2)][-5:]
    with st.chat_message("assistant"), st.spinner("Thinking..."):
        r = agent.run(question, history=history).to_dict()
        st.markdown(r["answer"])
        render_trace(r["steps"])
    st.session_state.messages.append({"role": "assistant", "content": r["answer"], "steps": r["steps"]})
    if r["pending_tickets"]:
        st.rerun()
