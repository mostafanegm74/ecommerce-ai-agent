"""Settings, read from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The demo data is a snapshot, so the agent uses a fixed "today" for
# questions like "last month" or "days since delivery". Keep in sync with
# scripts/build_db.py.
STORE_TODAY = date(2026, 12, 15)


@dataclass
class Settings:
    db_path: Path = field(default_factory=lambda: Path(os.getenv("STORE_DB", ROOT / "data" / "store.db")))
    tickets_path: Path = field(default_factory=lambda: Path(os.getenv("TICKETS_DB", ROOT / "data" / "tickets.db")))
    policies_dir: Path = field(default_factory=lambda: Path(os.getenv("POLICIES_DIR", ROOT / "data" / "policies")))
    # "offline" (default, no API key) or "claude"
    model: str = field(default_factory=lambda: os.getenv("AGENT_MODEL", "offline"))
    claude_model: str = field(default_factory=lambda: os.getenv("AGENT_CLAUDE_MODEL", "claude-opus-5-5"))
    claude_effort: str = field(default_factory=lambda: os.getenv("AGENT_CLAUDE_EFFORT", "medium"))
    max_steps: int = field(default_factory=lambda: int(os.getenv("AGENT_MAX_STEPS", "8")))
    max_rows: int = field(default_factory=lambda: int(os.getenv("SQL_MAX_ROWS", "50")))
    today: date = STORE_TODAY
