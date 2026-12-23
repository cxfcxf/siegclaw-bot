"""Harness clock tool: exact current time on demand.

The system prompt only carries today's DATE, so the prompt cache stays valid
between mentions. When the model needs
the precise time of day — to the second — it calls `current_time`, which reads
the clock live. A tool call happens AFTER the cached prefix, so requesting the
time never invalidates the cache.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from ..config import settings
from .registry import Tool


def _now_stamp() -> str:
    try:
        dt = datetime.now(ZoneInfo(settings.HARNESS_TZ))
    except Exception:
        dt = datetime.now().astimezone()
    return dt.strftime("%A, %B %-d, %Y, %-I:%M:%S %p %Z")


def clock_tools() -> list[Tool]:
    def current_time() -> str:
        return f"The current date and time is {_now_stamp()} ({settings.HARNESS_TZ})."

    return [
        Tool(
            "current_time",
            "Get the exact current date and time, to the second, right now. The "
            "system prompt only carries the date, so call this whenever you need the "
            "precise time of day or to settle a time-sensitive question. Takes no "
            "arguments.",
            {"type": "object", "properties": {}},
            current_time,
        )
    ]
