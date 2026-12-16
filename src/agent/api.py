"""HTTP API for the agent.

    uvicorn agent.api:app --app-dir src --reload

POST /chat                      ask a question, get the answer + the tool trace
GET  /tools                     the tools the agent can call
GET  /tickets?status=...        support tickets (drafts wait for approval)
POST /tickets/{id}/approve      a human approves a draft ticket
POST /tickets/{id}/reject       a human rejects it
GET  /health
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .agent import Agent
from .config import Settings
from .errors import ToolError


class Turn(BaseModel):
    user: str
    assistant: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=20)


@lru_cache
def get_agent() -> Agent:
    return Agent(Settings())


app = FastAPI(title="E-commerce AI Agent", version=__version__)


@app.get("/health")
def health(agent: Agent = Depends(get_agent)) -> dict:
    return {"status": "ok", "model": agent.model.name, "tools": len(agent.toolbox.tools)}


@app.get("/tools")
def tools(agent: Agent = Depends(get_agent)) -> list[dict]:
    return [{"name": t.name, "description": t.description, "writes": t.writes} for t in agent.toolbox.tools.values()]


@app.post("/chat")
def chat(req: ChatRequest, agent: Agent = Depends(get_agent)) -> dict:
    result = agent.run(req.question, history=[(t.user, t.assistant) for t in req.history])
    return result.to_dict()


@app.get("/tickets")
def tickets(status: Literal["pending_approval", "approved", "rejected"] | None = None,
            agent: Agent = Depends(get_agent)) -> list[dict]:
    return agent.toolbox.tickets.list(status)


def _decide(ticket_id: str, approve: bool, agent: Agent) -> dict:
    try:
        return agent.toolbox.tickets.decide(ticket_id, approve)
    except KeyError:
        raise HTTPException(404, f"No ticket {ticket_id}")
    except ToolError as e:
        raise HTTPException(409, str(e))


@app.post("/tickets/{ticket_id}/approve")
def approve(ticket_id: str, agent: Agent = Depends(get_agent)) -> dict:
    return _decide(ticket_id, True, agent)


@app.post("/tickets/{ticket_id}/reject")
def reject(ticket_id: str, agent: Agent = Depends(get_agent)) -> dict:
    return _decide(ticket_id, False, agent)
