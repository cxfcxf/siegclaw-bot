"""Settings, stored in SQLite.

Every tunable is declared once in ``SPECS`` and resolves in two layers:

    stored (settings.db)  >  spec default

Edit them with ``python -m app.configure`` and restart the bot. On the first run
against an empty database, values are imported once from the process environment
(see ``_migrate_from_env``), so a new installation can be seeded that way; after
that the environment is ignored.

This module imports nothing from the rest of the app (``init`` is handed a DB
path by `config`), so it sits below everything else in the import graph.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("siegclaw.settings")


@dataclass(frozen=True)
class Spec:
    key: str                      # canonical name, matches the env var
    type: str                     # "str" | "int" | "float"
    default: Any
    help: str
    secret: bool = False          # never printed
    minimum: float | None = None
    maximum: float | None = None
    allow_blank: bool = True      # a blank string is a meaningful value


# Paths (DATA_DIR, WIKI_PUBLIC_DIR) are deliberately absent: the settings DB
# lives inside DATA_DIR, so a path cannot be resolved from the store that a path
# locates. Those stay environment-only.
SPECS: tuple[Spec, ...] = (
    # --- Discord -----------------------------------------------------------
    Spec("DISCORD_BOT_TOKEN", "str", "", "Discord bot token. Required.", secret=True),
    Spec("CONTEXT_MESSAGE_COUNT", "int", 50,
         "Recent channel messages given to the model.", minimum=1, maximum=500),
    Spec("CONTEXT_TIME_WINDOW_HOURS", "int", 24,
         "In a busy channel, reach back this many hours instead.", minimum=1, maximum=720),
    Spec("CONTEXT_ACTIVITY_THRESHOLD", "int", 30,
         "Messages inside that window that make a channel busy.", minimum=1, maximum=500),
    Spec("CONTEXT_MAX_MESSAGES", "int", 150,
         "Hard cap on messages, busy or not.", minimum=1, maximum=1000),
    Spec("CONTEXT_MAX_CHARS", "int", 16000,
         "Hard cap on the transcript's characters.", minimum=500, maximum=500_000),

    # --- Model endpoint (any OpenAI-compatible API) --------------------------
    Spec("LLM_BASE_URL", "str", "https://openrouter.ai/api/v1",
         "Any OpenAI-compatible API: OpenRouter, OpenAI, or a local server such as"
         " llama.cpp (http://host:port/v1)."),
    Spec("LLM_API_KEY", "str", "",
         "Key for that endpoint. Blank for a local server that takes none.", secret=True),
    Spec("OPENROUTER_PROVIDERS", "str", "",
         "OpenRouter only: comma-separated upstream hosts to force, in order"
         " (e.g. google-vertex/global). Blank lets OpenRouter route."),
    Spec("DEFAULT_MODEL", "str", "anthropic/claude-haiku-5.5",
         "The model every reply runs on. Blank takes the endpoint's first."),
    Spec("DEFAULT_EFFORT", "str", "high",
         "Reasoning effort. One the model lacks is sent as the nearest it has;"
         " blank lets the model decide."),
    Spec("SEND_RETRIES", "int", 3,
         "Retries after a network error, timeout, rate limit or server error.",
         minimum=0, maximum=20),
    Spec("SEND_RETRY_DELAY", "float", 1.0,
         "Seconds before the first retry; each later one waits that much longer.",
         minimum=0, maximum=30),
    Spec("PROVIDER_MODELS_CACHE_TTL", "float", 86400.0,
         "Seconds the endpoint's /models list is reused.", minimum=0),

    # --- Agent limits ------------------------------------------------------
    Spec("MAX_AGENT_ITERATIONS", "int", 25,
         "Tool-call rounds allowed per reply.", minimum=1, maximum=200),
    Spec("SUBAGENT_MAX_ITERATIONS", "int", 12,
         "Tool-call rounds one `delegate` task may use.", minimum=1, maximum=100),
    Spec("MAX_OUTPUT_TOKENS", "int", 32_000,
         "Tokens one model call may generate, reasoning included. A reply that"
         " hits it is dropped and asked for once more with reasoning off. 0 = no cap.",
         minimum=0, maximum=1_000_000),
    Spec("CONTEXT_CLEAR_TRIGGER", "int", 400_000,
         "Clear older tool results once those in context exceed this many"
         " characters (sooner on a model with a small context). 0 never clears.",
         minimum=0),
    Spec("CONTEXT_KEEP_TOOL_RESULTS", "int", 4,
         "The newest tool results that always stay when clearing.", minimum=0, maximum=100),
    Spec("HARNESS_TZ", "str", "America/Los_Angeles",
         "IANA timezone for dates in prompts and transcripts.", allow_blank=False),

    # --- Web tools -----------------------------------------------------------
    Spec("BRAVE_API_KEYS", "str", "", "Brave Search keys, comma-separated.", secret=True),
    Spec("TAVILY_API_KEYS", "str", "", "Tavily keys, comma-separated.", secret=True),
    Spec("SEARCH_PROVIDER_ORDER", "str", "brave,tavily",
         "Which provider's keys are tried first; the rest are the fallback."),
    Spec("SEARCH_CACHE_TTL", "int", 900,
         "Seconds an identical search is answered from memory. Time-sensitive"
         " queries always go live. 0 disables the cache.", minimum=0),
    Spec("FIRECRAWL_API_URL", "str", "",
         "Scrape, map and crawl backend: https://api.firecrawl.dev or a self-hosted instance."),
    Spec("FIRECRAWL_API_KEY", "str", "",
         "Firecrawl keys, comma-separated, each used until its credits run out."
         " Blank for a self-hosted instance.", secret=True),
)

BY_KEY: dict[str, Spec] = {s.key: s for s in SPECS}


class SettingsError(ValueError):
    """A rejected write — the message is safe to show a user."""


# --- Coercion --------------------------------------------------------------
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off", "")


def coerce(spec: Spec, raw: Any) -> Any:
    """Turn a stored/env/submitted value into the spec's type, or raise."""
    if spec.type == "bool":
        if isinstance(raw, bool):
            return raw
        text = str(raw).strip().lower()
        if text in _TRUE:
            return True
        if text in _FALSE:
            return False
        raise SettingsError(f"{spec.key}: expected a true/false value, got {raw!r}")

    if spec.type in ("int", "float"):
        try:
            value = int(raw) if spec.type == "int" else float(raw)
        except (TypeError, ValueError):
            raise SettingsError(f"{spec.key}: expected a number, got {raw!r}") from None
        if spec.minimum is not None and value < spec.minimum:
            raise SettingsError(f"{spec.key}: must be at least {spec.minimum}")
        if spec.maximum is not None and value > spec.maximum:
            raise SettingsError(f"{spec.key}: must be at most {spec.maximum}")
        return value

    text = "" if raw is None else str(raw).strip()
    if not text and not spec.allow_blank:
        raise SettingsError(f"{spec.key}: cannot be blank")
    return text


# --- Store -----------------------------------------------------------------
_db_path: str | None = None
_values: dict[str, Any] = {}


# Marker row recording that the one-time environment import has run. It lives in
# the settings table itself so the check is a single query, and is not a Spec,
# so `_stored` skips it as an unknown key.
_MIGRATED_KEY = "__env_imported__"


def init(db_path) -> None:
    """Point the store at its SQLite file, import the environment once, and load
    the values. Called by `config` as soon as the data directory is known."""
    global _db_path
    _db_path = str(db_path)
    with _conn() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS settings ("
            " key TEXT PRIMARY KEY,"
            " value TEXT NOT NULL,"   # JSON-encoded
            " updated_at REAL)"
        )
        _migrate_from_env(conn)
    _reload()


def _migrate_from_env(conn: sqlite3.Connection) -> None:
    """Import configuration from the process environment, exactly once per
    database. This is the upgrade path off the old `.env` file: on the first
    start after that file goes away, whatever it had already exported into the
    environment is captured into the store and never read again.

    A value that no longer validates (a setting whose bounds tightened, a
    provider that was removed) is skipped with a warning rather than aborting
    the import — losing one stale entry beats failing to start.

    The "already migrated" marker is only written when something was actually
    imported. An import that found nothing must not consume the one shot: any
    process that touches the database (a script, a test, a shell one-liner)
    runs this, and one that happens to have no environment would otherwise
    silently spend the migration and leave the real start with nothing.
    """
    if conn.execute("SELECT 1 FROM settings WHERE key = ?", (_MIGRATED_KEY,)).fetchone():
        return
    imported = []
    for spec in SPECS:
        raw = os.getenv(spec.key)
        if raw is None or not raw.strip():
            continue  # an unset or empty env var is not a value
        try:
            value = coerce(spec, raw)
        except SettingsError as exc:
            log.warning("settings: skipping %s during import (%s)", spec.key, exc)
            continue
        if value == spec.default:
            continue  # storing a value identical to the default only adds noise
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value, updated_at)"
            " VALUES (?, ?, strftime('%s','now'))",
            (spec.key, json.dumps(value)),
        )
        imported.append(spec.key)
    if not imported:
        return
    conn.execute(
        "INSERT OR REPLACE INTO settings (key, value, updated_at)"
        " VALUES (?, ?, strftime('%s','now'))",
        (_MIGRATED_KEY, json.dumps(True)),
    )
    # Names only — several of these are secrets.
    log.info("settings: imported %d setting(s) from the environment: %s",
             len(imported), ", ".join(sorted(imported)))


def _conn() -> sqlite3.Connection:
    if _db_path is None:
        raise RuntimeError("settings.init() has not been called")
    return sqlite3.connect(_db_path)


def _stored() -> dict[str, Any]:
    try:
        with _conn() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
    except sqlite3.Error:
        log.exception("settings: read failed; falling back to defaults")
        return {}
    out: dict[str, Any] = {}
    for key, value in rows:
        if key not in BY_KEY:
            continue  # a setting retired in a later version; ignore, don't crash
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            log.warning("settings: %s holds invalid JSON; ignoring", key)
    return out


def _resolve(spec: Spec, stored: dict[str, Any]) -> Any:
    """stored > default, with a bad stored value never fatal — it is logged and
    the default is used, rather than taking the whole app down on a read."""
    raw = stored.get(spec.key)
    if raw is not None:
        try:
            return coerce(spec, raw)
        except SettingsError as exc:
            log.warning("settings: ignoring stored value (%s)", exc)
    return spec.default


def _reload() -> None:
    global _values
    stored = _stored()
    _values = {spec.key: _resolve(spec, stored) for spec in SPECS}


def _spec(key: str) -> Spec:
    try:
        return BY_KEY[key]
    except KeyError:
        raise SettingsError(f"unknown setting {key!r}") from None


def set_value(key: str, raw: str) -> None:
    """Validate and store one setting."""
    value = coerce(_spec(key), raw)
    with _conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value, updated_at)"
            " VALUES (?, ?, strftime('%s','now'))",
            (key, json.dumps(value)),
        )
    _reload()


def reset(key: str) -> None:
    """Drop a stored value so the default shows through again."""
    _spec(key)
    with _conn() as conn:
        conn.execute("DELETE FROM settings WHERE key = ?", (key,))
    _reload()


def is_stored(key: str) -> bool:
    return key in _stored()


class _Settings:
    """Attribute access to the values: ``settings.HARNESS_TZ``."""

    def __getattr__(self, name: str) -> Any:
        try:
            return _values[name]
        except KeyError:
            raise AttributeError(name) from None

    def __dir__(self):
        return sorted(BY_KEY)


settings = _Settings()
