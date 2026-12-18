"""Live, DB-backed settings.

Every tunable is declared once in ``SPECS`` — name, type, default, category and
whether it holds a secret — and a value resolves in two layers:

    stored (SQLite)  >  spec default

The database is the only source of configuration: there is no `.env` file and
no dotenv loader. Settings are edited in the web UI and apply from the next
read. Clearing a stored value re-exposes the built-in default underneath it,
which is the escape hatch when a value set through the UI turns out to be
wrong.

On first run against a database that has never been migrated, values are
imported once from the process environment (see ``_migrate_from_env``), so an
installation upgrading from the old `.env` keeps its keys and tuning without
anyone retyping them. After that the environment is ignored entirely — the
paths in `config` are the sole exception, since the database that would hold
them lives inside one of those paths.

Reads are served from an in-memory cache refreshed on write, so a per-turn
lookup costs a dict access rather than a query. Writes go through ``set_many``,
which coerces and validates against the spec before touching the DB — an
invalid value is rejected rather than stored and read back as a crash later.

This module imports nothing from the rest of the app (``init`` is handed a DB
path by `config`), so it sits below everything else in the import graph.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("siegclaw.settings")

# Value written into a secret field to mean "leave the stored secret alone".
# The API never sends a secret back to the browser, so an unchanged form field
# round-trips this sentinel instead of the real key.
SECRET_UNCHANGED = "__unchanged__"


@dataclass(frozen=True)
class Spec:
    key: str                      # canonical name, matches the env var
    type: str                     # "str" | "int" | "float" | "bool"
    default: Any
    category: str                 # groups the settings UI
    label: str
    help: str = ""
    secret: bool = False          # write-only: never returned to a client
    restart: bool = False         # stored live, but only picked up on restart
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    allow_blank: bool = True      # a blank string is a meaningful value


def _s(key, default, category, label, help="", **kw) -> Spec:
    return Spec(key, "str", default, category, label, help, **kw)


def _i(key, default, category, label, help="", **kw) -> Spec:
    return Spec(key, "int", default, category, label, help, **kw)


def _f(key, default, category, label, help="", **kw) -> Spec:
    return Spec(key, "float", default, category, label, help, **kw)


def _b(key, default, category, label, help="", **kw) -> Spec:
    return Spec(key, "bool", default, category, label, help, **kw)


# --- The registry ----------------------------------------------------------
# Paths (DATA_DIR, WIKI_DIR, …) are deliberately absent: the settings DB lives
# inside DATA_DIR, so a path cannot be resolved from the store that a path
# locates. Those stay environment-only. DISCORD_BOT_TOKEN is likewise env-only —
# the client is constructed once at startup from it.
SPECS: tuple[Spec, ...] = (
    # --- Endpoint (any OpenAI-compatible API) -----------------------------
    _s("LLM_API_KEY", "", "providers", "API key",
       "Key for the endpoint below. Leave blank for a local server that takes"
       " none.", secret=True),
    _s("LLM_BASE_URL", "https://openrouter.ai/api/v1", "providers", "Base URL",
       "Any OpenAI-compatible API: OpenRouter, OpenAI, or a local server such as"
       " llama.cpp (http://host:port/v1)."),
    _s("OPENROUTER_PROVIDERS", "", "providers", "OpenRouter hosts",
       "Only used when the base URL is OpenRouter. Comma-separated upstream"
       " hosts to force, in order (e.g. google-vertex/global); requests never"
       " leave this list. Blank lets OpenRouter route."),

    # --- Default model -----------------------------------------------------
    _s("DEFAULT_MODEL", "anthropic/claude-haiku-5.5", "models", "Default model",
       "Every new conversation — web, DM, channel — starts here. Blank selects"
       " whatever the endpoint lists first."),
    _s("DEFAULT_EFFORT", "high", "models", "Default reasoning effort",
       "The levels come from the endpoint when it lists them for the model. One"
       " the model doesn't have is sent as the nearest it does. Blank lets the"
       " model decide."),
    _s("MODEL_FILTER", "", "models", "Model filter",
       "Comma-separated text to match model ids against (e.g. anthropic/,"
       " openai/gpt-6, deepseek/); only matching models are listed in the"
       " pickers. Blank lists everything the endpoint offers."),
    _i("SEND_RETRIES", 3, "models", "Retries on a failed call",
       "Network errors, timeouts, rate limits and server errors are retried on"
       " the same model this many times before the error is shown. Errors like"
       " a bad key or unknown model are shown at once.", minimum=0, maximum=20),
    _f("SEND_RETRY_DELAY", 1.0, "models", "Retry delay (s)",
       "Wait before the first retry; each later retry waits that much longer.",
       minimum=0, maximum=30),
    _f("PROVIDER_MODELS_CACHE_TTL", 86400.0, "models", "Model catalog cache (s)",
       "How long a provider's /models list is reused before a background"
       " refresh. Saving provider settings clears the cache regardless.",
       minimum=0),

    # --- Agent limits ------------------------------------------------------
    _i("MAX_AGENT_ITERATIONS", 25, "agent", "Max agent iterations",
       "Tool-call rounds allowed in a single turn before it is cut off.",
       minimum=1, maximum=200),
    _i("MAX_OUTPUT_TOKENS", 32_000, "agent", "Max output tokens per reply",
       "Tokens one model call may generate, reasoning included. A reply that"
       " hits it is usually stuck repeating itself: it is dropped and the model"
       " is asked once more to answer directly, with reasoning off. 0 = no cap.",
       minimum=0, maximum=1_000_000),
    _i("CONTEXT_CLEAR_TRIGGER", 400_000, "agent", "Clear old tool results after (chars)",
       "Once the tool results still in a conversation exceed this many"
       " characters, older ones are replaced by a short stub before the next"
       " model call (the stored chat keeps them). A model with a small context"
       " clears sooner, at about a quarter of it. 0 never clears.",
       minimum=0),
    _i("CONTEXT_KEEP_TOOL_RESULTS", 4, "agent", "Tool results kept when clearing",
       "The newest results that always stay in full. Short results and those of"
       " the latest step stay too.", minimum=0, maximum=100),
    _i("SYSTEM_PROMPT_REFRESH_IDLE", 300, "agent", "Refresh system prompt after idle (s)",
       "A conversation keeps the system prompt (wiki home + index) it started"
       " with, so wiki edits made along the way don't invalidate the prompt"
       " cache. Once it has been idle this long the cache has expired anyway,"
       " and the next turn picks up the current wiki. 0 rebuilds every turn.",
       minimum=0),
    _i("SUBAGENT_MAX_ITERATIONS", 12, "agent", "Sub-agent iterations",
       "Tool-call rounds one `delegate` task may use. The helper runs on the"
       " default model and effort.", minimum=1, maximum=100),
    _i("BASH_TIMEOUT", 120, "agent", "Shell tool timeout (s)", minimum=1, maximum=3600),
    _i("CRON_KEEP_RUNS", 30, "agent", "Cron runs kept per job",
       "Older cron-run conversations are pruned so a frequent job cannot grow"
       " the database forever.", minimum=1, maximum=1000),

    # --- Locale ------------------------------------------------------------
    _s("HARNESS_TZ", "America/Los_Angeles", "locale", "Timezone",
       "IANA name, injected into the system prompt so the model knows 'now'.",
       allow_blank=False),

    # --- Research stack ----------------------------------------------------
    _s("FIRECRAWL_API_URL", "", "research", "Firecrawl URL",
       "Scrape, map and crawl backend: https://api.firecrawl.dev for"
       " Firecrawl's cloud, or a self-hosted instance."),
    _s("FIRECRAWL_API_KEY", "", "research", "Firecrawl API keys",
       "Needed for Firecrawl's cloud: one key, or several separated by commas."
       " Each key is used until its credits run out, then the next, and an"
       " empty key is picked up again once its month renews. Leave blank for a"
       " self-hosted instance.",
       secret=True),
    _s("BRAVE_API_KEYS", "", "research", "Brave Search API keys",
       "One key, or several separated by commas. web_search and image_search"
       " pool every Brave and Tavily key, moving to the next when one runs out.",
       secret=True),
    _s("TAVILY_API_KEYS", "", "research", "Tavily API keys",
       "One key, or several separated by commas.", secret=True),
    _s("SEARCH_PROVIDER_ORDER", "brave,tavily", "research", "Search provider order",
       "Which provider's keys are tried first; the rest are the fallback."),
    _i("BRAVE_MONTHLY_LIMIT", 0, "research", "Brave monthly allowance",
       "Brave has no usage API, so the status page compares the bot's own call"
       " count against this. 0 shows the count alone.", minimum=0),
    _i("SEARCH_CACHE_TTL", 900, "research", "Search cache (s)",
       "A repeated identical query within this window is answered from memory."
       " Time-sensitive queries (today, latest, price, the current year, …)"
       " always go live. 0 disables the cache.", minimum=0),

    # --- Discord -----------------------------------------------------------
    _s("DISCORD_BOT_TOKEN", "", "discord", "Bot token",
       "Blank runs the web UI only. The Discord client is built once at"
       " startup, so a change here needs a restart.", secret=True, restart=True),
    _b("DISCORD_ENABLE_SHELL", False, "discord", "Enable shell tools in Discord",
       "Discord is multi-user and the builtin shell/file tools run in this"
       " container, so they are withheld unless this is on."),
    _s("DISCORD_OWNER_ID", "", "discord", "Owner user id",
       "Blank resolves the application owner from Discord at runtime."),
    _b("DISCORD_STREAM_DMS", False, "discord", "Stream DM replies",
       "Edits the message in place about once a second instead of sending one"
       " complete reply at the end of the turn."),

    # --- Discord context window -------------------------------------------
    _i("CONTEXT_MESSAGE_COUNT", 50, "discord", "Channel history messages",
       minimum=1, maximum=500),
    _i("CONTEXT_TIME_WINDOW_HOURS", 24, "discord", "Channel history window (h)",
       minimum=1, maximum=720),
    _i("CONTEXT_ACTIVITY_THRESHOLD", 30, "discord", "Busy-channel threshold",
       minimum=1, maximum=500),
    _i("CONTEXT_MAX_MESSAGES", 150, "discord", "Channel history hard cap",
       minimum=1, maximum=1000),
    _i("CONTEXT_MAX_CHARS", 16000, "discord", "Channel history char cap",
       minimum=500, maximum=500_000),

    # --- Voice, documents, research ---------------------------------------
    _s("STT_MODEL", "base", "media", "Speech-to-text model",
       "faster-whisper size for the mic button and Discord voice messages.",
       choices=("tiny", "base", "small", "medium")),
    _s("TTS_VOICE", "en-US-AvaMultilingualNeural", "media", "Read-aloud voice"),
    _s("TTS_VOICE_ZH", "zh-CN-XiaoxiaoNeural", "media", "Read-aloud voice (Chinese)",
       "Picked automatically by the reply's language."),
    _i("TTS_MAX_CHARS", 4000, "media", "Read-aloud length cap",
       "Nobody listens to a 20-minute reply, and long inputs make edge-tts slow.",
       minimum=100, maximum=100_000),
    _i("DOC_MAX_CHARS", 400_000, "media", "Document text cap",
       "Per-document cap on extracted text injected into the prompt. ~400K"
       " chars is roughly 100-150K tokens.", minimum=1000, maximum=5_000_000),
    _i("RESEARCH_MAX_ITERATIONS", 60, "media", "Deep-research iterations",
       "Tool-loop budget for one research run — roomier than a chat turn by"
       " design.", minimum=1, maximum=500),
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
    if spec.choices and text and text not in spec.choices:
        raise SettingsError(f"{spec.key}: must be one of {', '.join(spec.choices)}")
    return text


# --- Store -----------------------------------------------------------------
_db_path: str | None = None
_cache: dict[str, Any] | None = None
_lock = threading.RLock()
_listeners: list[Callable[[set[str]], None]] = []


# Marker row recording that the one-time environment import has run. It lives in
# the settings table itself so the check is a single query, and is not a Spec,
# so `_stored` skips it as an unknown key.
_MIGRATED_KEY = "__env_imported__"


def init(db_path) -> None:
    """Point the store at its SQLite file, import any legacy environment
    configuration once, and warm the cache. Called by `config` as soon as the
    data directory is known."""
    global _db_path
    with _lock:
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
        log.exception("settings: read failed; falling back to environment")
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
    global _cache
    stored = _stored()
    _cache = {spec.key: _resolve(spec, stored) for spec in SPECS}


def _values() -> dict[str, Any]:
    with _lock:
        if _cache is None:
            _reload()
        return _cache  # type: ignore[return-value]


def get(key: str) -> Any:
    """The live value of one setting."""
    if key not in BY_KEY:
        raise KeyError(key)
    return _values()[key]


def _write(mutate: Callable[[sqlite3.Connection], None]) -> set[str]:
    """Run a DB mutation, refresh the cache and announce what actually changed.
    Holding the lock across the write and the reload keeps a concurrent reader
    from seeing the old cache after the row is gone."""
    with _lock:
        before = dict(_values())
        with _conn() as conn:
            mutate(conn)
        _reload()
        changed = {k for k, v in _values().items() if before.get(k) != v}
    if changed:
        _notify(changed)
    return changed


def set_many(updates: dict[str, Any]) -> set[str]:
    """Validate and persist several settings at once, returning the keys that
    actually changed. Nothing is written unless every value validates, so a
    rejected field cannot leave the rest half-applied.

    A secret whose value is SECRET_UNCHANGED is skipped, which is how the UI
    submits a form it never received the real key for. Writing a blank string to
    a secret deletes the override and re-exposes whatever `.env` holds.
    """
    cleaned: dict[str, Any] = {}
    deletes: list[str] = []
    for key, raw in updates.items():
        spec = BY_KEY.get(key)
        if spec is None:
            raise SettingsError(f"unknown setting {key!r}")
        if spec.secret:
            if raw == SECRET_UNCHANGED:
                continue
            if not str(raw or "").strip():
                deletes.append(key)
                continue
        cleaned[key] = coerce(spec, raw)

    def mutate(conn: sqlite3.Connection) -> None:
        for key, value in cleaned.items():
            conn.execute(
                "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, strftime('%s','now'))"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (key, json.dumps(value)),
            )
        conn.executemany("DELETE FROM settings WHERE key = ?", [(k,) for k in deletes])

    return _write(mutate)


def reset(keys: list[str] | None = None) -> set[str]:
    """Drop stored overrides so the environment/default shows through again."""
    def mutate(conn: sqlite3.Connection) -> None:
        if keys is None:
            conn.execute("DELETE FROM settings")
        else:
            conn.executemany("DELETE FROM settings WHERE key = ?", [(k,) for k in keys])

    return _write(mutate)


# --- Change notification ---------------------------------------------------
def on_change(fn: Callable[[set[str]], None]) -> None:
    """Register a callback run after settings change (e.g. to bust a cache)."""
    _listeners.append(fn)


def _notify(changed: set[str]) -> None:
    for fn in list(_listeners):
        try:
            fn(changed)
        except Exception:  # a bad listener must not fail the write
            log.exception("settings: change listener failed")


# --- Introspection for the API ---------------------------------------------
def describe() -> list[dict[str, Any]]:
    """The settings as the UI needs them: spec metadata plus the current value,
    with secrets reduced to a set/unset flag. Never returns a secret's value —
    that is the whole reason this is a separate shape from `_values()`."""
    values = _values()
    stored = _stored()
    out: list[dict[str, Any]] = []
    for spec in SPECS:
        row: dict[str, Any] = {
            "key": spec.key,
            "type": spec.type,
            "category": spec.category,
            "label": spec.label,
            "help": spec.help,
            "secret": spec.secret,
            "restart": spec.restart,
            "overridden": spec.key in stored,
            "choices": list(spec.choices),
            "minimum": spec.minimum,
            "maximum": spec.maximum,
        }
        if spec.secret:
            row["is_set"] = bool(values[spec.key])
            row["value"] = None
        else:
            row["value"] = values[spec.key]
            row["default"] = spec.default
        out.append(row)
    return out


class _Live:
    """Attribute access to live values: ``settings.HARNESS_TZ``.

    Deliberately an object rather than module constants — ``from config import
    HARNESS_TZ`` would bind a value once at import and never see a change.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return get(name)
        except KeyError:
            raise AttributeError(name) from None

    def __dir__(self):
        return sorted(BY_KEY)


settings = _Live()
