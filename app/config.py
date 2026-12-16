"""Configuration and provider auto-detection.

Paths come from the process environment because the settings store lives inside
one of them — a path cannot be read from the database that a path locates. They
are the only configuration that does; everything else is a live setting,
declared in `app.settings`, stored in SQLite and edited from the web UI. Read
those through the re-exported ``settings`` object (``settings.HARNESS_TZ``) —
never copy one into a module constant, or it will stop tracking changes.

There is no .env file and no dotenv loader: on first run the store imports
whatever the environment holds, and after that the database is the only source.

Models come from a single OpenAI-compatible endpoint (LLM_BASE_URL, with an
optional LLM_API_KEY): OpenRouter by default, but any server speaking the same
API works — a local llama.cpp included. It is offered in the web UI whenever a
base URL is set.
"""
from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx

from . import settings as settings_store
from .settings import settings

# --- Paths -----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent


def _path(env: str, default: str) -> Path:
    """Paths are read from the real environment (e.g. compose's `environment:`),
    not from the settings store — the store's database lives inside DATA_DIR."""
    return (BASE_DIR / os.getenv(env, default)).resolve()


WORKSPACE_DIR = _path("WORKSPACE_DIR", "./workspace")
DATA_DIR = _path("DATA_DIR", "./data")
WIKI_DIR = _path("WIKI_DIR", "./wiki")
# The Discord-channel wiki: a SEPARATE corpus with its own home page, index and
# pages. Channel users can reach only this one; the owner's private wiki above
# is never read, searched or indexed on a channel turn. See app/wiki.py.
WIKI_PUBLIC_DIR = _path("WIKI_PUBLIC_DIR", "./wiki-public")
MCP_CONFIG_PATH = _path("MCP_CONFIG_PATH", "./mcp.json")

UPLOADS_DIR = DATA_DIR / "uploads"

WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
WIKI_DIR.mkdir(parents=True, exist_ok=True)
WIKI_PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# Settings live beside the conversation database, in the data directory above.
settings_store.init(DATA_DIR / "settings.db")

# Discord's hard per-message limit — a protocol fact, not a preference.
MAX_DISCORD_LENGTH = 2000


def _blank_to_none(value: str | None) -> str | None:
    """A blank effort means "let the model decide", which the API expresses as
    an absent field rather than an empty string."""
    return value or None


@dataclass
class ProviderSpec:
    id: str

    def base_url(self) -> str:
        return settings.LLM_BASE_URL.strip().rstrip("/")

    def api_key(self) -> str | None:
        return settings.LLM_API_KEY or None

    def name(self) -> str:
        """Display name: "OpenRouter" for OpenRouter, else the endpoint's host
        (e.g. "localhost:8080" for a local llama.cpp)."""
        if is_openrouter(self.base_url()):
            return "OpenRouter"
        return urlparse(self.base_url()).netloc or self.base_url()


# The one endpoint. Its id is what conversations store as their provider.
PROVIDER_ID = "llm"
PROVIDER = ProviderSpec(PROVIDER_ID)


def get_provider(provider_id: str) -> ProviderSpec | None:
    return PROVIDER if provider_id == PROVIDER_ID else None


def is_openrouter(base_url: str) -> bool:
    """Whether the endpoint is OpenRouter, whose request extensions (unified
    reasoning, cache_control, sticky sessions, host routing) apply only there."""
    host = urlparse(base_url).hostname or ""
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def probe_models(base_url: str, api_key: str | None, timeout: float = 4.0) -> list[dict] | None:
    """Return [{id, context, efforts, default_effort, loaded}] if the
    OpenAI-compatible /models endpoint responds, else None. `context` is the
    model's max context window when reported; for the rest see `_efforts_of`
    and `_loaded`.

    Uncached, so the settings UI can use it to validate a base URL + key before
    they are saved."""
    if not base_url:
        return None
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        resp = httpx.get(f"{base_url}/models", headers=headers, timeout=timeout)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        models = [
            {"id": m["id"], "context": _context_of(m), **_efforts_of(m), "loaded": _loaded(m)}
            for m in data
            if "id" in m
        ]
        # Entries that already state the window being served need no /props call.
        unserved = {m["id"] for m in data if "id" in m and not _states_served_context(m)}
    except Exception:
        return None
    if not is_openrouter(base_url):
        _fill_served_context(base_url, headers, models, unserved, timeout)
    return models


def _props_ctx(props: dict) -> int | None:
    """The context a llama.cpp server is actually running with, from /props
    (top-level `n_ctx` on newer builds, else default_generation_settings)."""
    for v in (props.get("n_ctx"), (props.get("default_generation_settings") or {}).get("n_ctx")):
        if isinstance(v, int) and v > 0:
            return v
    return None


def _fill_served_context(
    base_url: str, headers: dict, models: list[dict], unserved: set[str], timeout: float,
) -> None:
    """llama.cpp-style servers list only the model's *training* context on
    /models (meta.n_ctx_train), or nothing at all; the window actually usable is
    the server's configured n_ctx, reported by /props at the server root (per
    model with ?model= in router mode). Prefer that when it answers."""
    root = base_url[:-3] if base_url.endswith("/v1") else base_url
    # A local server lists a handful; never fan out widely.
    for m in [m for m in models if m["id"] in unserved][:8]:
        params = {"model": m["id"]} if len(models) > 1 else None
        try:
            resp = httpx.get(f"{root}/props", headers=headers, params=params, timeout=timeout)
            resp.raise_for_status()
            ctx = _props_ctx(resp.json())
        except Exception:
            return  # no /props: not a llama.cpp server, keep what /models said
        if ctx:
            m["context"] = ctx


@dataclass
class AvailableProvider:
    id: str
    name: str
    base_url: str
    models: list[str] = field(default_factory=list)
    model_context: dict[str, int] = field(default_factory=dict)
    effort_levels: list[str] = field(default_factory=list)  # when a model doesn't say
    # {model: {"levels": [...], "default": level | None}} for models that do say.
    model_efforts: dict[str, dict] = field(default_factory=dict)
    loaded: list[str] = field(default_factory=list)  # models a local server has in memory


# Reasoning-effort levels offered when thinking is on, for a model whose /models
# entry doesn't list its own. OpenRouter normalizes effort across models; other
# servers get OpenAI's standard low/medium/high.
OPENROUTER_EFFORT_LEVELS = ["low", "medium", "high", "xhigh", "max"]
STANDARD_EFFORT_LEVELS = ["low", "medium", "high"]

# Weakest first. "none" is thinking switched off.
EFFORT_ORDER = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]


def _efforts_of(m: dict) -> dict:
    """The effort levels a /models entry says it takes, weakest first. OpenRouter
    and Basalt both use `reasoning: {supported_efforts, default_effort}`.
    `efforts` is None when the entry doesn't say, [] for a model that can't reason."""
    if "reasoning" not in m:
        return {"efforts": None, "default_effort": None}
    r = m["reasoning"]
    if not isinstance(r, dict):
        return {"efforts": [], "default_effort": None}
    levels = r.get("supported_efforts")
    return {
        "efforts": [e for e in EFFORT_ORDER if e in levels] if isinstance(levels, list) else None,
        "default_effort": r.get("default_effort"),
    }


def _loaded(m: dict) -> bool:
    """Whether a local server reports the model as loaded (status.value, as
    llama.cpp's router and Basalt do). False when it doesn't say."""
    status = m.get("status")
    return isinstance(status, dict) and status.get("value") == "loaded"


def _states_served_context(m: dict) -> bool:
    return isinstance(m.get("context_length"), int) or isinstance((m.get("meta") or {}).get("n_ctx"), int)


def _context_of(m: dict) -> int | None:
    """Pull a max-context-window value out of a /models entry across providers.

    Field name/shape varies: providers may report context_length, and gateways
    may use context_window or nested metadata.
    """
    for key in ("context_length", "context_window", "max_context_length"):
        v = m.get(key)
        if isinstance(v, int):
            return v
    meta = m.get("meta") or {}
    # llama.cpp reports the model's training context as meta.n_ctx_train.
    for key in ("n_ctx", "context_length", "context_window", "n_ctx_train"):
        v = meta.get(key)
        if isinstance(v, int):
            return v
    return None


# Cloud model catalogs are cached (PROVIDER_MODELS_CACHE_TTL) and refreshed in
# the background.
_models_cache: dict[str, tuple[float, list[dict]]] = {}

# Stale-while-revalidate: once a cache entry exists, an expired one is served
# immediately while a daemon thread refreshes it in the background, so a slow or
# down upstream never blocks /api/providers after the first warm load. Refreshes
# are deduped by key so overlapping requests don't spawn duplicate probes.
_refresh_inflight: set[str] = set()
_refresh_lock = threading.Lock()


def _refresh_async(key: str, work: Callable[[], object]) -> None:
    with _refresh_lock:
        if key in _refresh_inflight:
            return
        _refresh_inflight.add(key)

    def run() -> None:
        try:
            work()
        finally:
            with _refresh_lock:
                _refresh_inflight.discard(key)

    threading.Thread(target=run, daemon=True).start()


def _on_settings_changed(changed: set[str]) -> None:
    """Drop cached model catalogs when the credentials or base URL behind them
    change — otherwise a newly entered key would keep serving the catalog the
    old one fetched (or no catalog at all), for up to a day."""
    if any(k.endswith(("_API_KEY", "_BASE_URL")) for k in changed):
        _models_cache.clear()


settings_store.on_change(_on_settings_changed)


def provider_serving(provider_id: str) -> bool:
    """Whether the endpoint is configured; completion failures trigger fallback.
    The key is optional — a local server usually takes none."""
    spec = get_provider(provider_id)
    return spec is not None and bool(spec.base_url())


def _do_fetch_models(provider_id: str, base_url: str, api_key: str | None) -> list[dict] | None:
    """Fetch the provider's model list and cache it on success (failures are not
    cached, so a transient outage is retried rather than locked in)."""
    fetched = probe_models(base_url, api_key)
    if fetched is not None:
        _models_cache[provider_id] = (time.monotonic(), fetched)
    return fetched


# A local server's models come and go (and load and unload), and asking is cheap.
LOCAL_MODELS_TTL = 60.0


def _cached_models(provider_id: str, base_url: str, api_key: str | None) -> list[dict]:
    """The provider's model list, fetched at most once per
    PROVIDER_MODELS_CACHE_TTL (a day by default; at most LOCAL_MODELS_TTL for
    anything but OpenRouter). A cold cache fetches
    synchronously so the first load has a list; an expired entry is served stale
    and refreshed in the background, so the day-boundary expiry never blocks a
    request on a slow cloud /models call."""
    now = time.monotonic()
    cached = _models_cache.get(provider_id)
    if cached is not None:
        ttl = settings.PROVIDER_MODELS_CACHE_TTL
        if not is_openrouter(base_url):
            ttl = min(ttl, LOCAL_MODELS_TTL)
        if (now - cached[0]) >= ttl:
            _refresh_async(f"models:{provider_id}", lambda: _do_fetch_models(provider_id, base_url, api_key))
        return cached[1]
    fetched = _do_fetch_models(provider_id, base_url, api_key)
    return fetched if fetched is not None else []


def model_matches_filter(model_id: str) -> bool:
    """MODEL_FILTER is comma-separated, case-insensitive substrings; a model is
    listed when any one matches. Blank lists every model."""
    terms = [t.strip().lower() for t in settings.MODEL_FILTER.split(",") if t.strip()]
    return not terms or any(t in model_id.lower() for t in terms)


def detect_providers(refresh: bool = False) -> list[AvailableProvider]:
    """The configured endpoint and its cached model catalog, narrowed by
    MODEL_FILTER — a one-element list, or empty when no base URL is set.
    `refresh` asks the endpoint again first (the old list stays if it's down)."""
    base_url = PROVIDER.base_url()
    if not base_url:
        return []
    if refresh:
        _do_fetch_models(PROVIDER_ID, base_url, PROVIDER.api_key())
    effort = OPENROUTER_EFFORT_LEVELS if is_openrouter(base_url) else STANDARD_EFFORT_LEVELS
    models = [
        m for m in _cached_models(PROVIDER_ID, base_url, PROVIDER.api_key())
        if model_matches_filter(m["id"])
    ]
    ids = [m["id"] for m in models]
    ctx = {m["id"]: m["context"] for m in models if m["context"]}
    efforts = {
        # "none" is the thinking toggle, not a level to pick.
        m["id"]: {"levels": [e for e in m["efforts"] if e != "none"], "default": m["default_effort"]}
        for m in models if m["efforts"] is not None
    }
    loaded = [m["id"] for m in models if m["loaded"]]
    return [AvailableProvider(
        PROVIDER_ID, PROVIDER.name(), base_url, ids, ctx, effort, efforts, loaded,
    )]


def supported_efforts(model: str) -> list[str] | None:
    """The levels `model` takes ("none" included), or None when unknown. Reads
    the cached catalog only, so it never waits on the endpoint."""
    cached = _models_cache.get(PROVIDER_ID)
    return next((m["efforts"] for m in (cached[1] if cached else []) if m["id"] == model), None)


def fit_effort(model: str, effort: str | None) -> str | None:
    """`effort` as a level `model` takes: the nearest one, the weaker on a tie.
    Unchanged when the endpoint doesn't list the model's levels."""
    levels = supported_efforts(model)
    if not effort or levels is None or effort in levels:
        return effort
    usable = [e for e in levels if e != "none"]
    if not usable or effort not in EFFORT_ORDER:
        return None
    want = EFFORT_ORDER.index(effort)
    return min(usable, key=lambda e: (abs(EFFORT_ORDER.index(e) - want), EFFORT_ORDER.index(e)))


def context_window(provider_id: str, model: str) -> int | None:
    """The max context of `model` from the endpoint's full (unfiltered) catalog,
    so a default model that MODEL_FILTER hides from the picker still resolves.

    A miss (the catalog fetch failed or timed out — e.g. the server was busy or
    still loading — or the cached entry predates the model) re-probes once, so
    a transient failure isn't reported as "context window unknown"."""
    base_url, key = PROVIDER.base_url(), PROVIDER.api_key()
    if provider_id != PROVIDER_ID or not base_url:
        return None

    def lookup(models: list[dict] | None) -> int | None:
        return next((m["context"] for m in models or [] if m["id"] == model), None)

    return lookup(_cached_models(PROVIDER_ID, base_url, key)) or lookup(
        _do_fetch_models(PROVIDER_ID, base_url, key)
    )


def resolve_default_model(
    providers: dict[str, AvailableProvider] | None = None,
) -> tuple[str, str, str | None] | None:
    """The model a NEW conversation starts on, for every surface: DEFAULT_MODEL
    at DEFAULT_EFFORT, where a blank model means "whatever the endpoint lists
    first". Returns (provider_id, model, effort), or None when the endpoint is
    unconfigured or nothing usable is listed.

    Pass an already-detected provider map to avoid a second detection pass (the
    /api/providers endpoint detects once and shares it).
    """
    if providers is None:
        providers = {p.id: p for p in detect_providers()}
    p = providers.get(PROVIDER_ID)
    if p is None:
        return None
    model = settings.DEFAULT_MODEL or (p.models[0] if p.models else None)
    if not model:
        return None
    return PROVIDER_ID, model, fit_effort(model, _blank_to_none(settings.DEFAULT_EFFORT))



def effort_for(provider: str, model: str) -> str | None:
    """The reasoning effort to use for an already-chosen (provider, model):
    DEFAULT_EFFORT for the default model, otherwise None (let the model decide)."""
    if provider != PROVIDER_ID:
        return None
    if not settings.DEFAULT_MODEL or model == settings.DEFAULT_MODEL:
        return fit_effort(model, _blank_to_none(settings.DEFAULT_EFFORT))
    return None
