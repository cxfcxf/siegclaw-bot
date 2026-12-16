"""FastAPI application: web UI, provider listing, SSE chat, conversation CRUD."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# Make our own loggers (siegclaw.*) visible on stdout alongside uvicorn's, and
# surface discord.py warnings/errors. Configured here so it survives uvicorn's
# own logging setup (uvicorn only owns the "uvicorn.*" loggers).
_sc = logging.getLogger("siegclaw")
if not _sc.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
    _sc.addHandler(_h)
    _sc.setLevel(logging.INFO)
    _sc.propagate = False
logging.getLogger("discord").setLevel(logging.WARNING)

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import docs, firecrawl, research, search as search_keys, settings as settings_store, storage, stt, tts, turns, wiki
from .agent import build_registry, resolve_for_turn, run_turn
from .config import (
    DATA_DIR,
    UPLOADS_DIR,
    detect_providers,
    get_provider,
    probe_models,
    provider_serving,
    resolve_default_model,
    settings,
)
from .cronutil import describe as cron_describe, is_valid as cron_is_valid, next_run_after
from .mcp_client import MCPManager
from .scheduler import Scheduler

ALLOWED_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

mcp_manager = MCPManager()


# Holds the live Discord client (or None) so the scheduler and /api/discord/*
# endpoints can reach it. Set in lifespan.
_runtime: dict = {"discord_client": None, "scheduler": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage.init_db()
    wiki.ensure_wiki(wiki.PRIVATE)
    wiki.ensure_wiki(wiki.PUBLIC)
    # Deep research delivers finished reports to the owner's Discord DM.
    research.configure(lambda: _runtime["discord_client"])
    status = await mcp_manager.start()
    if status:
        print("[mcp] " + " | ".join(status))

    # If a Discord token is configured, run the bot in this same process/loop
    # alongside the web UI. The web UI works fine without one.
    discord_client = None
    discord_task = None
    token = settings.DISCORD_BOT_TOKEN
    if token:
        from .discord_bot import create_client

        discord_client = create_client(mcp_manager)
        discord_task = asyncio.create_task(discord_client.start(token))
        _runtime["discord_client"] = discord_client
        print("[discord] starting bot")

    # Scheduler runs regardless of Discord (jobs can be managed in the web UI),
    # but delivery requires a connected bot.
    scheduler = Scheduler(lambda: _runtime["discord_client"], mcp_manager)
    scheduler.start()
    _runtime["scheduler"] = scheduler
    print("[scheduler] started")

    yield

    await turns.shutdown()
    await scheduler.stop()
    if discord_client is not None:
        await discord_client.close()
    if discord_task is not None:
        discord_task.cancel()
    await mcp_manager.stop()


app = FastAPI(title="SiegClaw", lifespan=lifespan)


@app.middleware("http")
async def bust_asset_cache(request, call_next):
    """Local frontend assets are under active development — never let the browser
    serve a stale copy. HTML, CSS, and JS all bypass cache."""
    response = await call_next(request)
    if request.url.path.endswith((".html", ".css", ".js")) or request.url.path == "/":
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


# --- Models ----------------------------------------------------------------
class ChatRequest(BaseModel):
    conversation_id: str | None = None
    provider: str
    model: str
    message: str
    images: list[str] | None = None  # '/uploads/<file>' refs from /api/upload
    docs: list[dict] | None = None   # [{"url", "name"}] document attachments
    think: bool = True               # toggle model reasoning per request
    effort: str | None = None        # reasoning effort for providers that support it
    research: bool = False           # composer research toggle: clarify then deep_research


class NewConversation(BaseModel):
    provider: str
    model: str
    title: str | None = None


class ConversationUpdate(BaseModel):
    title: str | None = None   # None = unchanged
    group: str | None = None   # None = unchanged; "" = remove from its group


class WikiPageUpdate(BaseModel):
    summary: str = ""
    content: str


# --- Providers -------------------------------------------------------------
@app.get("/api/providers")
def api_providers(refresh: bool = False):
    providers = detect_providers(refresh)
    default = resolve_default_model({p.id: p for p in providers})
    return {
        "providers": [
            {
                "id": p.id,
                "name": p.name,
                "base_url": p.base_url,
                "models": p.models,
                "model_context": p.model_context,
                "effort_levels": p.effort_levels,
                "model_efforts": p.model_efforts,
                "loaded": p.loaded,
            }
            for p in providers
        ],
        # The model a new conversation starts on, shared with Discord.
        "default": (
            {"provider": default[0], "model": default[1], "effort": default[2]}
            if default else None
        ),
    }


# --- Settings --------------------------------------------------------------
class SettingsUpdate(BaseModel):
    values: dict[str, Any]


class SettingsReset(BaseModel):
    keys: list[str] = []


@app.get("/api/settings")
def api_settings():
    """Spec metadata plus current values, in category order for the UI. Secrets
    come back as a set/unset flag and never as a value — see settings.describe."""
    return {"settings": settings_store.describe()}


@app.put("/api/settings")
def api_settings_update(body: SettingsUpdate):
    """Apply a batch of settings. All-or-nothing: one invalid value rejects the
    whole submission, so a half-applied form can't leave the app in a state the
    user didn't ask for. A secret field submitted as SECRET_UNCHANGED keeps the
    stored secret, since the UI was never given the real value to send back."""
    try:
        changed = settings_store.set_many(body.values)
    except settings_store.SettingsError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "changed": sorted(changed), "settings": settings_store.describe()}


@app.post("/api/settings/reset")
def api_settings_reset(body: SettingsReset | None = None):
    """Drop stored overrides (all, or the named keys) so the values in .env —
    or the built-in defaults — show through again."""
    changed = settings_store.reset(body.keys if body and body.keys else None)
    return {"ok": True, "changed": sorted(changed), "settings": settings_store.describe()}


class ProviderTest(BaseModel):
    base_url: str
    api_key: str | None = None
    provider: str | None = None


@app.post("/api/settings/test-provider")
def api_settings_test_provider(body: ProviderTest):
    """Probe a provider's /models before the key is saved, so a typo surfaces
    here instead of as a failed turn later. A blank key with a provider id
    reuses the stored one, letting the UI re-test without handling the secret."""
    key = body.api_key
    if key == settings_store.SECRET_UNCHANGED or (not key and body.provider):
        spec = get_provider(body.provider or "")
        key = spec.api_key() if spec else None
    models = probe_models(body.base_url.strip(), key)
    if models is None:
        return {"ok": False, "error": "no response from /models — check the URL and key"}
    return {"ok": True, "count": len(models), "models": [m["id"] for m in models][:50]}


# --- Conversations ---------------------------------------------------------
@app.get("/api/conversations")
def api_list_conversations():
    # groups ride along so the sidebar renders empty groups too (first-class:
    # a group can exist with no conversations in it).
    # live: conversations with a reply running right now.
    return {
        "conversations": storage.list_conversations(), "groups": storage.list_groups(),
        "live": turns.live_ids(),
    }


class GroupCreate(BaseModel):
    name: str


@app.post("/api/groups")
def api_create_group(body: GroupCreate):
    name = body.name.strip()[:50]
    if not name:
        raise HTTPException(400, "group name cannot be empty")
    storage.create_group(name)
    return {"ok": True, "name": name}


@app.patch("/api/groups/{name}")
def api_rename_group(name: str, body: GroupCreate):
    """Rename a group (renaming onto an existing name merges the two).
    System groups (Research, Cron: *) refuse — features locate their
    conversations by group name."""
    new = body.name.strip()[:50]
    if not new:
        raise HTTPException(400, "group name cannot be empty")
    if not storage.rename_group(name, new):
        raise HTTPException(400, f"'{name}' is a system group and can't be renamed")
    return {"ok": True, "name": new}


@app.delete("/api/groups/{name}")
def api_delete_group(name: str):
    """Deletes the group only — its conversations are ungrouped, not deleted.
    System groups refuse (deleting 'Cron: X' would silently break pruning)."""
    moved = storage.delete_group(name)
    if moved is None:
        raise HTTPException(400, f"'{name}' is a system group and can't be deleted")
    return {"ok": True, "conversations_ungrouped": moved}


@app.post("/api/conversations")
def api_create_conversation(body: NewConversation):
    cid = storage.create_conversation(body.provider, body.model, body.title or "New chat")
    return {"id": cid}


@app.get("/api/conversations/{cid}")
def api_get_conversation(cid: str):
    convo = storage.get_conversation(cid)
    if not convo:
        raise HTTPException(404, "conversation not found")
    # live: a reply is running. Its events replay from the user message named
    # here, so a client drops the stored messages after it and watches instead.
    turn = turns.get(cid)
    return {
        "conversation": convo, "messages": storage.get_messages(cid),
        "live": {"user_message_id": turn.user_message_id} if turn else None,
    }


@app.patch("/api/conversations/{cid}")
def api_update_conversation(cid: str, body: ConversationUpdate):
    if not storage.get_conversation(cid):
        raise HTTPException(404, "conversation not found")
    if body.title is not None:
        title = body.title.strip()
        if not title:
            raise HTTPException(400, "title cannot be empty")
        storage.rename_conversation(cid, title[:100])
    if body.group is not None:
        storage.set_conversation_group(cid, body.group.strip()[:50] or None)
    return {"ok": True}


@app.delete("/api/conversations/{cid}")
async def api_delete_conversation(cid: str):
    await turns.stop(cid)
    await asyncio.to_thread(storage.delete_conversation, cid)
    return {"ok": True}


@app.get("/api/search")
def api_search(q: str = ""):
    """Full-text search over message bodies (FTS5): per-conversation best
    matches, with \\x01…\\x02-delimited highlights in each snippet."""
    q = q.strip()
    return {"results": storage.search_messages(q) if q else []}


@app.delete("/api/conversations/{cid}/rewind/{message_id}")
async def api_rewind(cid: str, message_id: str):
    """Delete the given message and everything after it. Used by retry."""
    await turns.stop(cid)
    await asyncio.to_thread(storage.rewind_from, cid, message_id)
    return {"ok": True}


# --- LLM-Wiki ----------------------------------------------------------------
# `space` selects the corpus: 'private' (the owner's memory, default) or
# 'public' (the Discord-channel wiki). The web UI is the owner's console, so it
# is the one place that can edit BOTH — the agent surfaces each see only one.
def _wiki_space(space: str) -> str:
    if space not in wiki.SPACES:
        raise HTTPException(400, f"unknown wiki space '{space}'")
    return space


@app.get("/api/wiki")
def api_wiki_list(space: str = wiki.PRIVATE):
    return {"space": _wiki_space(space), "pages": wiki.list_pages(space)}


@app.get("/api/wiki/{name}")
def api_wiki_get(name: str, space: str = wiki.PRIVATE):
    page = wiki.read_page(name, _wiki_space(space))
    if page is None:
        raise HTTPException(404, "no such wiki page")
    summary, body = page
    return {"name": name, "space": space, "summary": summary, "content": body}


@app.put("/api/wiki/{name}")
def api_wiki_put(name: str, body: WikiPageUpdate, space: str = wiki.PRIVATE):
    try:
        slug = wiki.write_page(name, body.summary, body.content, space=_wiki_space(space))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "name": slug, "space": space}


@app.delete("/api/wiki/{name}")
def api_wiki_delete(name: str, space: str = wiki.PRIVATE):
    if name == wiki.HOME:
        raise HTTPException(400, "the home page cannot be deleted")
    return {"ok": wiki.delete_page(name, _wiki_space(space))}


# --- Scheduled jobs --------------------------------------------------------
class JobCreate(BaseModel):
    name: str
    prompt: str
    cron: str
    target_type: str            # 'channel' | 'dm'
    target_id: str
    enabled: bool = True


class JobUpdate(BaseModel):
    name: str | None = None
    prompt: str | None = None
    cron: str | None = None
    target_type: str | None = None
    target_id: str | None = None
    enabled: bool | None = None


def _job_view(job: dict) -> dict:
    """Augment a stored job with a human cron hint for the UI. One-shot jobs
    (created by the schedule_job agent tool with `at`) have no cron."""
    return {**job, "cron_desc": cron_describe(job["cron"]) if job.get("cron") else "once"}


def _validate_job(cron: str | None, target_type: str, target_id: str) -> None:
    """cron=None means "not being changed" (updates to one-shot jobs pass None
    so toggling enabled doesn't trip cron validation)."""
    if cron is not None and not cron_is_valid(cron):
        raise HTTPException(400, f"Invalid cron expression: {cron!r}")
    if target_type not in ("channel", "dm"):
        raise HTTPException(400, "target_type must be 'channel' or 'dm'")
    if target_type == "channel" and not target_id:
        raise HTTPException(400, "a channel target requires a channel id")


def _normalize_target_id(target_type: str, target_id: str) -> str:
    """A DM target defaults to the bot owner ('owner' sentinel) — no id needed."""
    tid = (target_id or "").strip()
    if target_type == "dm" and not tid:
        return "owner"
    return tid


@app.get("/api/jobs")
def api_list_jobs():
    return {"jobs": [_job_view(j) for j in storage.list_jobs()]}


@app.post("/api/jobs")
def api_create_job(body: JobCreate):
    target_id = _normalize_target_id(body.target_type, body.target_id)
    _validate_job(body.cron, body.target_type, target_id)
    jid = storage.create_job(
        body.name.strip() or "Job", body.prompt, body.cron,
        body.target_type, target_id,
        next_run=next_run_after(body.cron), enabled=body.enabled,
    )
    return {"job": _job_view(storage.get_job(jid))}


@app.put("/api/jobs/{jid}")
def api_update_job(jid: str, body: JobUpdate):
    job = storage.get_job(jid)
    if job is None:
        raise HTTPException(404, "No such job")
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    target_type = fields.get("target_type", job["target_type"])
    if "target_type" in fields or "target_id" in fields:
        fields["target_id"] = _normalize_target_id(
            target_type, fields.get("target_id", job["target_id"])
        )
    _validate_job(fields.get("cron"), target_type, fields.get("target_id", job["target_id"]))
    # Re-arm the schedule when the cron changes.
    if "cron" in fields:
        fields["next_run"] = next_run_after(fields["cron"])
    storage.update_job(jid, **fields)
    return {"job": _job_view(storage.get_job(jid))}


@app.delete("/api/jobs/{jid}")
def api_delete_job(jid: str):
    storage.delete_job(jid)
    return {"ok": True}


@app.post("/api/jobs/{jid}/run")
async def api_run_job(jid: str):
    scheduler = _runtime.get("scheduler")
    if scheduler is None:
        raise HTTPException(503, "Scheduler not running")
    job = await scheduler.run_now(jid)
    if job is None:
        raise HTTPException(404, "No such job")
    return {"job": _job_view(job)}


@app.get("/api/discord/channels")
async def api_discord_channels():
    """Channels the bot can post to + the bot owner (for the job target picker).
    Empty/None when the bot isn't connected."""
    client = _runtime.get("discord_client")
    if client is None or not client.is_ready():
        return {"connected": False, "channels": [], "owner": None}
    chans = []
    for guild in client.guilds:
        me = guild.me
        for ch in guild.text_channels:
            if me and ch.permissions_for(me).send_messages:
                chans.append({
                    "id": str(ch.id),
                    "label": f"{guild.name} / #{ch.name}",
                })
    owner = None
    try:
        info = await client.application_info()
        if info.owner is not None:
            owner = {"id": str(info.owner.id), "name": str(info.owner)}
    except Exception:
        pass
    return {"connected": True, "channels": chans, "owner": owner}


# --- Status page -------------------------------------------------------------
def _dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


class SearchCounter(BaseModel):
    count: int
    provider: str | None = None
    slot: str | None = None


@app.post("/api/search/counter")
def api_search_counter(body: SearchCounter):
    """Seed a search key's monthly call count with the provider dashboard's
    real number — Brave has no usage API, so the bot only knows the calls it
    made itself. `slot` picks one key when a provider has several."""
    try:
        return search_keys.set_count(body.count, provider=body.provider, slot=body.slot)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/status")
async def api_status():
    """Everything the status page shows, in one round trip: provider health,
    search-API quota, model usage stats, storage footprint, Discord and
    scheduler state."""
    search = None
    if search_keys.configured():
        try:
            # Off the event loop: Tavily's quota is a live HTTP call per key.
            search = await asyncio.to_thread(search_keys.usage)
        except Exception as e:
            search = {"error": f"{type(e).__name__}: {e}"}

    scrape = None
    if settings.FIRECRAWL_API_URL and firecrawl.keys():
        try:
            scrape = await asyncio.to_thread(firecrawl.usage)
        except Exception as e:
            scrape = {"error": f"{type(e).__name__}: {e}"}

    def providers_snapshot():
        return [
            {
                "id": p.id, "name": p.name, "models": len(p.models),
                "serving": provider_serving(p.id),
            }
            for p in detect_providers()
        ]

    providers, stats, db_size, uploads_size = await asyncio.gather(
        asyncio.to_thread(providers_snapshot),
        asyncio.to_thread(storage.usage_stats),
        asyncio.to_thread(lambda: (DATA_DIR / "conversations.db").stat().st_size),
        asyncio.to_thread(_dir_size, UPLOADS_DIR),
    )

    client = _runtime.get("discord_client")
    return {
        "providers": providers,
        "search": search,
        "firecrawl": scrape,
        "stats": stats,
        "storage": {"db_bytes": db_size, "uploads_bytes": uploads_size},
        "discord": {
            "connected": bool(client is not None and client.is_ready()),
            "user": str(client.user) if client is not None and client.user else None,
        },
        "jobs": [_job_view(j) for j in storage.list_jobs()],
        # Short commit sha the image was built from ("dev" for a local build).
        "version": os.getenv("GIT_SHA", "dev")[:7],
    }


# --- Attachment upload (images + documents) ---------------------------------
@app.post("/api/upload")
async def api_upload(file: UploadFile):
    """Save a composer attachment flat in UPLOADS_DIR (run_turn adopts it into
    the conversation's directory at send time). Images pass through untouched;
    documents (PDF/text) are text-extracted eagerly here — a file we can't read
    is rejected now, not discovered broken mid-turn — and the extraction is
    cached in a sidecar for every later turn."""
    original = file.filename or ""
    ext = Path(original).suffix.lower()
    if ext in ALLOWED_IMAGE_EXT:
        kind = "image"
    elif ext in docs.DOC_EXT:
        kind = "doc"
    else:
        raise HTTPException(400, f"Unsupported file type '{ext}'.")
    name = f"{uuid.uuid4().hex}{ext}"
    dest = UPLOADS_DIR / name
    dest.write_bytes(await file.read())
    if kind == "doc":
        try:
            text = await asyncio.to_thread(docs.text_for, dest)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(400, f"Could not read '{original}': {type(exc).__name__}: {exc}")
        if not text.strip():
            dest.unlink(missing_ok=True)
            dest.with_name(dest.name + ".txt").unlink(missing_ok=True)
            raise HTTPException(400, f"'{original}' contains no extractable text (scanned PDF?).")
        return {"url": f"/uploads/{name}", "kind": "doc", "name": original, "chars": len(text)}
    return {"url": f"/uploads/{name}", "kind": "image"}


# --- Speech-to-text (composer mic button) -----------------------------------
@app.post("/api/transcribe")
async def api_transcribe(file: UploadFile):
    suffix = Path(file.filename or "voice.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    try:
        text = await asyncio.to_thread(stt.transcribe, path)
    except Exception as exc:
        raise HTTPException(500, f"transcription failed: {type(exc).__name__}: {exc}")
    finally:
        os.unlink(path)
    return {"text": text}


# --- Text-to-speech (read-aloud button on assistant replies) -----------------
@app.post("/api/tts/{message_id}")
async def api_tts(message_id: str):
    """Synthesize (once) and return the TTS reading of a stored assistant
    message. The clip is persisted on the row, so replaying the conversation
    reuses it instead of re-synthesizing."""
    msg = storage.get_message(message_id)
    if not msg or msg.get("role") != "assistant" or not msg.get("content"):
        raise HTTPException(404, "message not found")
    if msg.get("audio"):
        return {"url": msg["audio"]}
    url = await tts.synthesize(msg["content"], msg["conversation_id"])
    if not url:
        raise HTTPException(502, "TTS synthesis failed")
    storage.set_message_audio(message_id, url)
    return {"url": url}


# --- Chat (SSE) ------------------------------------------------------------
@app.post("/api/chat")
async def api_chat(body: ChatRequest):
    """Start a turn and stream it. The turn runs on its own (see turns.py):
    this response is only a view of it, and closing it stops nothing."""
    cid = body.conversation_id
    if cid and turns.get(cid):
        raise HTTPException(409, "This chat is still answering. Wait for it or stop it first.")
    if not cid or not storage.get_conversation(cid):
        title = (
            body.message[:60]
            or (f"📄 {body.docs[0].get('name', 'Document')}"[:60] if body.docs else "")
            or ("📷 Image" if body.images else "New chat")
        )
        cid = storage.create_conversation(body.provider, body.model, title)

    registry = build_registry(mcp_manager.tools)

    async def turn_events():
        # First event carries the (possibly new) conversation id.
        yield {"type": "conversation", "id": cid}
        # A conversation on a retired provider moves to the default model
        # (persisted); tell the client when that happened.
        provider, model, effort = await resolve_for_turn(cid, body.provider, body.model, body.effort)
        if provider != body.provider or model != body.model:
            yield {"type": "model", "provider": provider, "model": model, "effort": effort}
        async for event in run_turn(
            cid, provider, model, body.message, registry,
            images=body.images, think=body.think, effort=effort,
            docs=body.docs,
            research_mode=body.research,
        ):
            yield event

    return _stream_turn(turns.start(cid, turn_events()))


@app.get("/api/chat/{cid}/stream")
async def api_chat_stream(cid: str):
    """Watch a running turn from its start: a reopened page or a client whose
    connection dropped. 404 once it's over; the stored messages have it then."""
    turn = turns.get(cid)
    if turn is None:
        raise HTTPException(404, "no reply is running in this conversation")
    return _stream_turn(turn)


@app.post("/api/chat/{cid}/stop")
async def api_chat_stop(cid: str):
    return {"stopped": await turns.stop(cid)}


def _stream_turn(turn: turns.Turn) -> StreamingResponse:
    async def frames():
        async for event in turn.watch():
            yield ": ping\n\n" if event is None else _sse(event)

    return StreamingResponse(
        frames(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


# --- Static mounts (after routes so /api/* wins; /uploads before catch-all) -
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
