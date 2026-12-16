import pytest
from fastapi.testclient import TestClient

from agent import Agent
from agent.api import app, get_agent


@pytest.fixture
def client(settings):
    a = Agent(settings)
    app.dependency_overrides[get_agent] = lambda: a
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_and_tools(client):
    assert client.get("/health").json()["status"] == "ok"
    names = {t["name"] for t in client.get("/tools").json()}
    assert {"sql_query", "calculator", "search_policies", "create_support_ticket"} <= names


def test_chat_returns_answer_and_trace(client):
    r = client.post("/chat", json={"question": "Top 5 products by revenue"}).json()
    assert r["answer"] and r["tools_used"] == ["sql_query"]
    assert r["steps"][0]["arguments"]["query"].upper().startswith(("SELECT", "WITH"))


def test_chat_validates_input(client):
    assert client.post("/chat", json={"question": ""}).status_code == 422


def test_ticket_approval_flow(client):
    r = client.post("/chat", json={"question": "Order 3500 arrived broken, please open a ticket"}).json()
    tid = r["pending_tickets"][0]
    assert [t["ticket_id"] for t in client.get("/tickets", params={"status": "pending_approval"}).json()] == [tid]
    assert client.post(f"/tickets/{tid}/approve").json()["status"] == "approved"
    assert client.get("/tickets", params={"status": "pending_approval"}).json() == []
    assert client.post("/tickets/T-9999/reject").status_code == 404
