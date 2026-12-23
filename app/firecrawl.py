"""Firecrawl requests over a pool of API keys.

FIRECRAWL_API_KEY holds one key or several, comma-separated. Unspent credits are
lost when an account's billing period ends, so every request uses the key whose
period ends soonest (read from Firecrawl's /v2/team/credit-usage), skipping the
sidelined ones. Keys whose date is unknown come last, in the order listed.

- 402 (out of credits): the key is sidelined until its billing period ends, and
  the request is retried on the next key.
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
LOOKUP_RETRY = 3600.0  # ask again this long after a lookup gave no usable date

_lock = threading.Lock()
_until: dict[str, float] = {}       # key -> unix ts it is skipped until
_ends: dict[str, tuple[float, float | None]] = {}  # key -> (look up again at, period end)


def keys() -> list[str]:
    return [k.strip() for k in (settings.FIRECRAWL_API_KEY or "").split(",") if k.strip()]


def slot_id(key: str) -> str:
    return f"firecrawl:{sha1(key.encode()).hexdigest()[:8]}"


def headers(key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"} if key else {}


def _credit_usage(key: str) -> dict | None:
    """Firecrawl's record of the key's account (billingPeriodEnd among it), or
    None if it wouldn't say. Costs no credits."""
    try:
        r = httpx.get(f"{settings.FIRECRAWL_API_URL}/v2/team/credit-usage",
                      headers=headers(key), timeout=10.0)
        return r.json().get("data") if r.status_code == 200 else None
    except Exception as exc:
        log.warning("credit-usage lookup for %s failed: %s", slot_id(key), exc)
        return None


def _period_end(usage: dict | None) -> float | None:
    try:
        return datetime.fromisoformat(usage["billingPeriodEnd"].replace("Z", "+00:00")).timestamp()
    except (TypeError, KeyError, ValueError, AttributeError):
        return None


def _renewal(key: str) -> float | None:
    """When the key's billing period ends, looked up once per period."""
    now = time.time()
    with _lock:
        recheck, end = _ends.get(key, (0.0, None))
    if now < recheck:
        return end
    end = _period_end(_credit_usage(key))
    if end is not None and end <= now:
        end = None
    with _lock:
        _ends[key] = (end or now + LOOKUP_RETRY, end)
    return end


def _by_renewal(pool: list[str]) -> list[str]:
    """The pool in the order to spend it: soonest to renew first."""
    if len(pool) < 2:
        return pool
    return sorted(pool, key=lambda k: _renewal(k) or float("inf"))


def _sideline(key: str, seconds: float, why: str) -> None:
    with _lock:
        _until[key] = time.time() + seconds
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
    for key in _by_renewal([k for k in pool if _available(k)]):
        resp = httpx.request(method, url, headers=headers(key), **kw)
        if resp.status_code == 402:
            end = _renewal(key)
            _sideline(key, end - time.time() if end else NO_CREDIT_FALLBACK, "out of credits")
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
