"""Firecrawl requests over a pool of API keys.

FIRECRAWL_API_KEY holds one key or several, comma-separated. Every request uses
the first key that isn't sidelined, so one account's credits are spent down
completely before the next is touched:

- 402 (out of credits): the key is sidelined until its billing period ends,
  read from Firecrawl's /v2/team/credit-usage (free plans renew monthly), and
  the request is retried on the next key. When that date passes the key is
  first in line again.
- 429 (rate limit): sidelined for Retry-After (default 60 s), next key.
- 401 (bad key): sidelined for an hour, next key.

Sidelining is in memory, so a restart clears it; the next request then finds
the empty key with one wasted 402 (402s cost nothing) and moves on.

With no key configured, requests go out unauthenticated, which is what a
self-hosted instance expects.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from hashlib import sha1

import httpx

from .config import settings

log = logging.getLogger("siegclaw.firecrawl")

RATE_COOLDOWN = 60.0
BAD_KEY_COOLDOWN = 3600.0
NO_CREDIT_FALLBACK = 6 * 3600.0  # when the credit-usage lookup itself fails
USAGE_TTL = 60.0

_lock = threading.Lock()
_until: dict[str, float] = {}       # key -> unix ts it is skipped until
_why: dict[str, str] = {}           # key -> reason it is skipped
_usage_cache: dict[str, tuple[float, dict | None]] = {}


def keys() -> list[str]:
    return [k.strip() for k in (settings.FIRECRAWL_API_KEY or "").split(",") if k.strip()]


def slot_id(key: str) -> str:
    return f"firecrawl:{sha1(key.encode()).hexdigest()[:8]}"


def headers(key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"} if key else {}


def credit_usage(key: str, fresh: bool = False) -> dict | None:
    """{remainingCredits, planCredits, billingPeriodStart, billingPeriodEnd}, or
    None if Firecrawl wouldn't say. Costs no credits; cached for USAGE_TTL."""
    now = time.time()
    hit = _usage_cache.get(key)
    if hit and not fresh and now - hit[0] < USAGE_TTL:
        return hit[1]
    try:
        r = httpx.get(f"{settings.FIRECRAWL_API_URL}/v2/team/credit-usage",
                      headers=headers(key), timeout=10.0)
        data = r.json().get("data") if r.status_code == 200 else None
    except Exception as exc:
        log.warning("credit-usage lookup for %s failed: %s", slot_id(key), exc)
        data = None
    _usage_cache[key] = (now, data)
    return data


def _period_end(usage: dict | None) -> float | None:
    try:
        return datetime.fromisoformat(usage["billingPeriodEnd"].replace("Z", "+00:00")).timestamp()
    except (TypeError, KeyError, ValueError, AttributeError):
        return None


def _sideline(key: str, seconds: float, why: str) -> None:
    with _lock:
        _until[key] = time.time() + seconds
        _why[key] = why
    log.info("firecrawl key %s sidelined %.0fs: %s", slot_id(key), seconds, why)


def _available(key: str) -> bool:
    with _lock:
        return _until.get(key, 0) <= time.time()


def request(method: str, path: str, **kw) -> tuple[httpx.Response, str | None]:
    """Send `method` to FIRECRAWL_API_URL + `path`, failing over across keys.

    Returns the response and the key that produced it (a crawl's status must
    be polled with the key that started it). Raises RuntimeError when every
    key is sidelined."""
    url = f"{settings.FIRECRAWL_API_URL}{path}"
    pool = keys()
    if not pool:
        return httpx.request(method, url, **kw), None
    last: httpx.Response | None = None
    for key in pool:
        if not _available(key):
            continue
        resp = httpx.request(method, url, headers=headers(key), **kw)
        if resp.status_code == 402:
            end = _period_end(credit_usage(key, fresh=True))
            wait = end - time.time() if end and end > time.time() else NO_CREDIT_FALLBACK
            _sideline(key, wait, "out of credits")
        elif resp.status_code == 429:
            try:
                wait = float(resp.headers.get("Retry-After"))
            except (TypeError, ValueError):
                wait = RATE_COOLDOWN
            _sideline(key, wait, "rate limited")
        elif resp.status_code == 401:
            _sideline(key, BAD_KEY_COOLDOWN, "key rejected (401)")
        else:
            return resp, key
        last = resp
    if last is not None:
        return last, None
    raise RuntimeError("every Firecrawl key is out of credits or rate limited; "
                       + "; ".join(f"{slot_id(k)} until {time.strftime('%Y-%m-%d %H:%M', time.localtime(_until[k]))}"
                                   for k in pool if k in _until))


def usage() -> list[dict]:
    """Per-key credits for the status page, in the order keys are used."""
    out = []
    now = time.time()
    for key in keys():
        u = credit_usage(key)
        with _lock:
            until = _until.get(key, 0)
            why = _why.get(key)
        out.append({
            "slot": slot_id(key),
            "remaining": u.get("remainingCredits") if u else None,
            "plan": u.get("planCredits") if u else None,
            "resets": u.get("billingPeriodEnd") if u else None,
            "sidelined": why if until > now else None,
        })
    return out
