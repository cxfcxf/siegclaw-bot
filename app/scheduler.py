"""Scheduled jobs: run a prompt on a cron schedule and post the result to Discord.

The scheduler runs as an asyncio task in the same loop as the web UI and the
Discord bot (started from main.lifespan). Each tick it picks up due jobs, runs
each as a headless agent turn (default model + full research tools, no shell),
and delivers the answer to the job's Discord target (a channel or a DM).
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

import discord

from . import storage, turns, wiki
from .agent import run_turn
from .config import resolve_default_model, settings
from .cronutil import next_run_after
from .discord_bot import build_discord_registry, owner_or_user, send_chunked

log = logging.getLogger("siegclaw.scheduler")

CRON_PREAMBLE = (
    "You are running as a scheduled (cron) job — there is no human in the loop to "
    "answer follow-up questions during the run, but the transcript is saved as a "
    "conversation the owner may resume later to ask follow-ups. Carry out the task "
    "fully using your tools, then produce a single, self-contained result suitable "
    "for posting to Discord: lead with the answer, keep it concise, and use "
    "Markdown. Do not ask questions."
)


class Scheduler:
    def __init__(
        self,
        client_provider: Callable[[], discord.Client | None],
        mcp_manager,
        tick_seconds: float = 30.0,
    ):
        self._client_provider = client_provider
        self._mcp = mcp_manager
        self._tick = tick_seconds
        self._task: asyncio.Task | None = None
        self._running: set[str] = set()  # job ids currently executing (no overlap)

    # --- lifecycle ---------------------------------------------------------- #
    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                now = time.time()
                for job in storage.due_jobs(now):
                    if job["id"] in self._running:
                        continue
                    # Advance the schedule up front so a long run can't be picked
                    # up again on the next tick.
                    if job["cron"]:
                        try:
                            storage.update_job(job["id"], next_run=next_run_after(job["cron"], time.time()))
                        except Exception as e:
                            log.warning("job %s: bad cron %r: %s", job["id"], job["cron"], e)
                            storage.update_job(job["id"], next_run=None)
                            continue
                    else:
                        # One-shot (created via the schedule_job tool's `at`):
                        # disarm; the row stays so its last_result is inspectable.
                        storage.update_job(job["id"], next_run=None, enabled=False)
                    asyncio.create_task(self._run_and_record(job))
            except Exception as e:
                log.warning("scheduler tick error: %s", e)
            await asyncio.sleep(self._tick)

    # --- execution ---------------------------------------------------------- #
    async def run_now(self, job_id: str) -> dict[str, Any] | None:
        """Run a job immediately (ignores the schedule). Returns the updated job."""
        job = storage.get_job(job_id)
        if job is None:
            return None
        await self._run_and_record(job)
        return storage.get_job(job_id)

    async def _run_and_record(self, job: dict[str, Any]) -> None:
        jid = job["id"]
        if jid in self._running:
            return
        self._running.add(jid)
        try:
            status, text = await self._execute(job)
        finally:
            self._running.discard(jid)
        storage.update_job(jid, last_run=time.time(), last_status=status, last_result=text[:2000])

    async def _execute(self, job: dict[str, Any]) -> tuple[str, str]:
        """Run the prompt, deliver to Discord. Returns (status, stored_text).

        Each run is persisted as a real conversation (titled "<date> — <job>",
        grouped under "Cron: <job>") so the owner can resume it — from the web
        sidebar or Discord /resume — and ask follow-up questions with the full
        tool trail as context."""
        pm = resolve_default_model()
        if pm is None:
            return "error", "No model available — check provider config."
        provider, model, effort = pm

        # Cron prompts are owner-authored, so a job runs against the owner's
        # PRIVATE wiki (read-only — an unattended run must not rewrite memory),
        # matching the private system prompt run_turn builds below.
        registry = build_discord_registry(
            None, None, self._mcp.tools, wiki_space=wiki.PRIVATE, wiki_writable=False
        )
        # The "Cron:" marker lives on the group; runs inside it carry the
        # date + time so every run is distinguishable regardless of cadence.
        grp = f"Cron: {job['name']}"
        now = datetime.now(ZoneInfo(settings.HARNESS_TZ))
        title = f"{now.strftime('%b %-d %H:%M')} — {job['name']}"
        cid = storage.create_conversation(provider, model, title=title)
        storage.set_conversation_group(cid, grp, system=True)
        # Cap retained runs so a minutely job can't grow the DB forever.
        storage.prune_group(grp, settings.CRON_KEEP_RUNS)

        result = ""
        turn_error: str | None = None
        try:
            async for ev in turns.follow(cid, run_turn(
                cid, provider, model, job["prompt"], registry,
                think=True, effort=effort, preamble=CRON_PREAMBLE,
            )):
                et = ev.get("type")
                if et == "token":
                    result += ev.get("text", "")
                elif et == "discard":
                    result = ""  # cut-off reply, dropped by the agent loop
                elif et == "tool_call":
                    # Text streamed before a tool call is working narration, not
                    # the answer — deliver only the final post-tools message
                    # (same semantics run_discord_turn had).
                    result = ""
                elif et == "error":
                    turn_error = ev.get("message")
                elif et == "stopped":
                    return "error", "Stopped before it finished; nothing was sent."
        except Exception as e:
            log.warning("job %s failed: %s", job["id"], e)
            return "error", f"Job failed: {type(e).__name__}: {e}"
        if turn_error:
            return "error", f"Job failed: {turn_error}"

        result = result.strip() or "(no output)"
        ok, err = await self._deliver(job, result, cid)
        if not ok:
            return "error", f"Ran, but delivery failed: {err}\n\n{result}"
        return "ok", result

    async def _deliver(self, job: dict[str, Any], text: str, cid: str) -> tuple[bool, str | None]:
        client = self._client_provider()
        if client is None or not client.is_ready():
            return False, "Discord client not connected"
        body = f"**⏰ {job['name']}**\n{text}"
        try:
            if job["target_type"] == "dm":
                user = await owner_or_user(client, job["target_id"])
                if user is None:
                    return False, "could not resolve DM recipient (bot owner)"
                dest: discord.abc.Messageable = user.dm_channel or await user.create_dm()
                await send_chunked(dest, body)
                # Make this run the recipient's active DM conversation, so just
                # typing a question in the DM continues the briefing (no /resume
                # ceremony). /resume switches back to anything else.
                storage.dm_set_active_cid(str(user.id), cid)
            else:
                tid = int(job["target_id"])
                dest = client.get_channel(tid) or await client.fetch_channel(tid)
                await send_chunked(dest, body)
            return True, None
        except Exception as e:
            log.warning("job %s delivery failed: %s", job["id"], e)
            return False, f"{type(e).__name__}: {e}"

