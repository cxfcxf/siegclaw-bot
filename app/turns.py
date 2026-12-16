"""Turns that run in the background and can be watched from the web UI: web
chats, cron jobs and deep research.

A turn runs in its own task and logs its events; a browser only watches that
log. So closing the tab, a sleeping laptop or a dropped connection doesn't cut
the reply short, and a returning client replays the turn from its start and
carries on live. Only `stop` (the stop button, deleting or rewinding the chat)
ends one early. A turn doesn't survive a restart of the app itself."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

log = logging.getLogger("siegclaw.turns")

# A quiet stream gets a ping this often, so each side notices a dead connection.
HEARTBEAT_SECONDS = 15.0


class Turn:
    def __init__(self, cid: str) -> None:
        self.cid = cid
        self.user_message_id: str | None = None
        self.task: asyncio.Task | None = None
        self._events: list[dict[str, Any]] = []
        self._finished = False
        self._wake = asyncio.Event()

    def _notify(self) -> None:
        self._wake.set()
        self._wake = asyncio.Event()

    def publish(self, event: dict[str, Any]) -> None:
        if event["type"] == "user_message":
            self.user_message_id = event["id"]
        self._events.append(event)
        self._notify()

    def finish(self) -> None:
        self._finished = True
        self._notify()

    async def watch(self) -> AsyncIterator[dict[str, Any] | None]:
        """Every event from the start of the turn, then live ones until it ends.
        None is a heartbeat."""
        seen = len(self._events)
        for event in _merge_text(self._events[:seen]):
            yield event
        while True:
            while seen < len(self._events):
                seen += 1
                yield self._events[seen - 1]
            if self._finished:
                return
            try:
                await asyncio.wait_for(self._wake.wait(), HEARTBEAT_SECONDS)
            except asyncio.TimeoutError:
                yield None


def _merge_text(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join runs of text deltas, so catching up on a long reply is a few events
    rather than thousands."""
    out: list[dict[str, Any]] = []
    for e in events:
        if out and e["type"] in ("token", "reasoning") and out[-1]["type"] == e["type"]:
            out[-1] = {**e, "text": out[-1]["text"] + e["text"]}
        else:
            out.append(e)
    return out


_live: dict[str, Turn] = {}


def get(cid: str) -> Turn | None:
    return _live.get(cid)


def live_ids() -> list[str]:
    return list(_live)


def start(cid: str, events: AsyncIterator[dict[str, Any]]) -> Turn:
    """Run `events` to the end in the background. One turn per conversation."""
    if cid in _live:
        raise RuntimeError("a reply is already running in this conversation")
    turn = _live[cid] = Turn(cid)
    turn.task = asyncio.create_task(_run(turn, events))
    return turn


async def _run(turn: Turn, events: AsyncIterator[dict[str, Any]]) -> None:
    try:
        async for event in events:
            turn.publish(event)
    except asyncio.CancelledError:
        turn.publish({"type": "stopped"})
        raise
    except Exception as exc:
        log.exception("Turn failed in conversation %s", turn.cid)
        turn.publish({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
    finally:
        _live.pop(turn.cid, None)
        turn.finish()


async def follow(
    cid: str, events: AsyncIterator[dict[str, Any]],
) -> AsyncIterator[dict[str, Any]]:
    """Start a turn and yield its events to the end, for a caller that needs the
    outcome (cron, deep research) while browsers may be watching the same turn.
    Ends with a "stopped" event if someone stops it."""
    async for event in start(cid, events).watch():
        if event is not None:
            yield event


async def stop(cid: str) -> bool:
    """End a running turn and wait until it has. False when none is running."""
    turn = _live.get(cid)
    if turn is None or turn.task is None:
        return False
    turn.task.cancel()
    await asyncio.wait([turn.task])
    # Cancelled before its first step, a task never reaches _run's cleanup.
    if _live.pop(cid, None) is not None:
        turn.publish({"type": "stopped"})
        turn.finish()
    return True


async def shutdown() -> None:
    for cid in live_ids():
        await stop(cid)
