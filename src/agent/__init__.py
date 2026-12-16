"""E-commerce AI agent: a tool-calling agent for a small online store."""
from .agent import Agent, AgentResult
from .config import Settings

__all__ = ["Agent", "AgentResult", "Settings"]
__version__ = "1.0.0"
