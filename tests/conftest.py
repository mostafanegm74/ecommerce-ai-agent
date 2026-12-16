import pytest

from agent import Agent, Settings


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("TICKETS_DB", str(tmp_path / "tickets.db"))
    monkeypatch.setenv("AGENT_MODEL", "offline")
    for var in ("AGENT_CLAUDE_MODEL", "AGENT_CLAUDE_EFFORT", "AGENT_MAX_STEPS", "SQL_MAX_ROWS", "STORE_DB", "POLICIES_DIR"):
        monkeypatch.delenv(var, raising=False)
    return Settings()


@pytest.fixture
def agent(settings):
    return Agent(settings)
