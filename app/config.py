"""Settings, read once from the environment at startup.

They normally come from a `.env` file, which Docker Compose loads; `.env.example`
lists them all. A blank value means the default.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

# Discord's hard per-message limit — a protocol fact, not a preference.
MAX_DISCORD_LENGTH = 2000

REQUIRED = ("DISCORD_BOT_TOKEN", "LLM_BASE_URL", "DEFAULT_MODEL")

# Name -> default. The default's type is the setting's type.
DEFAULTS: dict[str, str | int | float] = {
    "DISCORD_BOT_TOKEN": "",
    # Model endpoint
    "LLM_BASE_URL": "",
    "LLM_API_KEY": "",
    "DEFAULT_MODEL": "",
    "DEFAULT_EFFORT": "",
    "SEND_RETRIES": 3,
    "SEND_RETRY_DELAY": 1.0,
    # Search and scraping
    "BRAVE_API_KEYS": "",
    "TAVILY_API_KEYS": "",
    "SEARCH_PROVIDER_ORDER": "brave,tavily",
    "SEARCH_CACHE_TTL": 900,
    "FIRECRAWL_API_URL": "",
    "FIRECRAWL_API_KEY": "",
    # Channel history
    "CONTEXT_MESSAGE_COUNT": 50,
    "CONTEXT_TIME_WINDOW_HOURS": 24,
    "CONTEXT_ACTIVITY_THRESHOLD": 30,
    "CONTEXT_MAX_MESSAGES": 150,
    "CONTEXT_MAX_CHARS": 16_000,
    # Agent limits
    "MAX_AGENT_ITERATIONS": 25,
    "SUBAGENT_MAX_ITERATIONS": 12,
    "MAX_OUTPUT_TOKENS": 32_000,
    "CONTEXT_CLEAR_TRIGGER": 400_000,
    "CONTEXT_KEEP_TOOL_RESULTS": 4,
    # Other
    "HARNESS_TZ": "America/Los_Angeles",
    # The bot's wiki. Relative paths start at the project folder.
    "WIKI_PUBLIC_DIR": "./wiki-public",
}


def _read(name: str, default: str | int | float) -> str | int | float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return type(default)(raw)
    except ValueError:
        sys.exit(f"{name} must be a number, got {raw!r}")


settings = SimpleNamespace(**{name: _read(name, default) for name, default in DEFAULTS.items()})

WIKI_DIR = (Path(__file__).resolve().parent.parent / settings.WIKI_PUBLIC_DIR).resolve()


def missing() -> list[str]:
    """Required settings that aren't set."""
    return [name for name in REQUIRED if not getattr(settings, name)]
