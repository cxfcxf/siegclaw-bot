"""The agent loop: a streamed chat completion with tool-call orchestration.

`agent_loop` accumulates streamed tool calls, executes them, appends the results
and repeats until the model answers or the iteration cap is hit. It relies only
on the OpenAI-compatible chat-completions + function-calling contract. Channel
turns and the `delegate` helper both run on it; nothing is stored.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime
from collections.abc import Awaitable, Callable
from typing import Any, AsyncGenerator, TypeVar
from zoneinfo import ZoneInfo

import openai

from . import wiki
from .config import (
    context_window,
    fit_effort,
    get_provider,
    is_openrouter,
    settings,
    supported_efforts,
)
from .tools.registry import Registry


log = logging.getLogger("siegclaw.agent")

T = TypeVar("T")


def today_block() -> str:
    """Today's date for the system prompt. Day precision only, so the prefix
    stays identical between mentions and the provider can cache it; for the
    time of day the model calls `current_time`."""
    try:
        dt = datetime.now(ZoneInfo(settings.HARNESS_TZ))
    except Exception:
        dt = datetime.now().astimezone()
    return (
        f"Today is {dt.strftime('%A, %B %-d, %Y')} ({settings.HARNESS_TZ}). You already "
        "know the date, so do not search the web just to determine it. For the "
        "precise time of day, call the `current_time` tool."
    )


def system_prompt(preamble: str) -> str:
    """The wiki's home page + the surface preamble + today's date + the index of
    every other wiki page."""
    return "\n\n".join([wiki.home_text(), preamble, today_block(), wiki.wiki_index()])


def _retryable(exc: Exception) -> bool:
    """Worth another attempt: network trouble, timeouts, rate limits and server
    errors. A 4xx (bad key, unknown model, malformed request) fails the same way
    every time, so it surfaces at once."""
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return isinstance(exc, openai.APIError)


def describe_error(exc: Exception) -> str:
    """One line a person can act on, for showing a failed turn in the chat.

    An API error is reduced to the endpoint's own message plus the HTTP status
    ("Key limit exceeded (monthly limit). … (HTTP 403)") rather than the SDK's
    repr of the whole response body. Everyone in the channel reads it, so the
    message is cut before its first link: endpoints put account-specific URLs
    and figures after it."""
    if isinstance(exc, openai.APIStatusError):
        body = exc.body if isinstance(exc.body, dict) else {}
        body = body.get("error") if isinstance(body.get("error"), dict) else body
        text = str(body.get("message") or exc.message or "").strip()
        suffix = f" (HTTP {exc.status_code})"
    elif isinstance(exc, openai.APITimeoutError):
        text, suffix = "The model endpoint timed out.", ""
    elif isinstance(exc, openai.APIConnectionError):
        text, suffix = f"Couldn't reach the model endpoint: {exc}", ""
    elif isinstance(exc, openai.APIError):
        text, suffix = str(exc.message or exc), ""
    else:
        text, suffix = f"{type(exc).__name__}: {exc}", ""
    text = " ".join(text.split())
    if m := re.search(r"https?://", text):
        head = text[: m.start()]
        cut = max(head.rfind(". "), head.rfind("; "))
        text = head[: cut + 1] if cut > 0 else ""
    text = text[:400].rstrip() or type(exc).__name__
    return text + suffix


class TurnError(Exception):
    """A turn that ended in an `error` event; str() is the message to show."""


async def with_retries(call: Callable[[], Awaitable[T]]) -> T:
    """Run a completion call, retrying the same model up to SEND_RETRIES times
    (waiting SEND_RETRY_DELAY × attempt between tries) before the last error
    propagates. There is no fallback model: a call that keeps failing is the
    caller's error to show."""
    attempt = 0
    while True:
        try:
            return await call()
        except Exception as exc:
            if attempt >= settings.SEND_RETRIES or not _retryable(exc):
                raise
            attempt += 1
            log.warning(
                "Completion call failed (%s: %s); retry %d/%d",
                type(exc).__name__, exc, attempt, settings.SEND_RETRIES,
            )
            await asyncio.sleep(settings.SEND_RETRY_DELAY * attempt)


def reasoning_extra_body(
    provider: str,
    think: bool,
    effort: str | None = None,
    *,
    model: str = "",
) -> dict[str, Any]:
    """Per-request reasoning toggle + effort, plus caching hints. The mechanism
    depends on what the endpoint is:
    - OpenRouter: its unified {"reasoning": {...}} object. Claude only caches
      when asked, so Anthropic models also get a top-level `cache_control`,
      which OpenRouter advances to the end of the prompt on every call.
      OPENROUTER_PROVIDERS restricts every request to the listed hosts.
    - Anything else: OpenAI's standard `reasoning_effort`, sent when thinking is
      on with an effort chosen, or as "none" to turn it off on a model that
      lists that level; servers that lack it ignore it.
    An effort the model doesn't list becomes the nearest one it does."""
    spec = get_provider(provider)
    if spec is None:
        return {}
    effort = fit_effort(model, effort)
    if is_openrouter(spec.base_url()):
        reasoning: dict[str, Any] = {"enabled": think}
        if think and effort:
            reasoning["effort"] = effort
        body: dict[str, Any] = {"reasoning": reasoning}
        if model.lstrip("~").startswith("anthropic/"):
            body["cache_control"] = {"type": "ephemeral"}
        hosts = [h.strip() for h in settings.OPENROUTER_PROVIDERS.split(",") if h.strip()]
        if hosts:
            body["provider"] = {"order": hosts, "allow_fallbacks": False}
        return body
    if not think and "none" in (supported_efforts(model) or []):
        return {"reasoning_effort": "none"}
    return {"reasoning_effort": effort} if think and effort else {}


def no_think_extra_body(provider: str, model: str = "") -> dict[str, Any]:
    """Request body that turns reasoning off, used to force a direct answer
    after a reply hit the output cap. OpenRouter has its own switch; other
    servers (vLLM, SGLang, llama.cpp serving Qwen-style models) take the chat
    template's `enable_thinking` flag. A server that rejects the field gets the
    call again without it (see agent_loop)."""
    body = reasoning_extra_body(provider, False, model=model)
    spec = get_provider(provider)
    if spec is not None and not is_openrouter(spec.base_url()):
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def _merge_reasoning_details(acc: list[dict[str, Any]], pieces: list[Any]) -> None:
    """Fold streamed `reasoning_details` deltas into whole blocks. OpenRouter
    streams each block in fragments sharing an `index`; text-like fields
    concatenate and the rest (type, format, id) take the latest value. The
    merged blocks are replayed on tool-call turns — Claude rejects a tool
    result whose preceding thinking block (and its signature) went missing."""
    for piece in pieces:
        d = piece if isinstance(piece, dict) else piece.model_dump(exclude_none=True)
        idx = d.get("index", len(acc))
        while len(acc) <= idx:
            acc.append({})
        slot = acc[idx]
        for k, v in d.items():
            if k in ("text", "summary", "data", "signature") and isinstance(v, str):
                slot[k] = slot.get(k, "") + v
            elif v is not None:
                slot[k] = v


def _new_tool_call() -> dict[str, Any]:
    return {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}


# --------------------------------------------------------------------------- #
# The shared agent loop
# --------------------------------------------------------------------------- #

# Tools that only read. They are safe to run concurrently, and calling one again
# with identical arguments within a turn can only return what is already in the
# context, so a repeat is answered from the earlier result instead (unless that
# result failed or has been cleared from the context, or the tool is in
# REPEATABLE_TOOLS). Anything not listed (wiki writes) runs one call at a time,
# in the order the model asked.
READ_ONLY_TOOLS = frozenset({
    "web_search", "image_search", "web_scrape", "web_map", "web_crawl",
    "search_wiki", "read_wiki_page", "current_time", "delegate",
    "fetch_user_messages", "fetch_channel_history",
})

# Read-only tools whose answer changes between identical calls: never deduplicated.
REPEATABLE_TOOLS = frozenset({"current_time"})

_DUPLICATE_CALL = (
    "You already made this exact tool call — its result is above. Use that "
    "result, or change the arguments."
)


# Tool results up to this many characters are never cleared: dropping them frees
# next to nothing and costs a whole model call to get them back.
SMALL_RESULT_CHARS = 2500

# Limit used when the model's context size is unknown.
_UNKNOWN_CONTEXT_TRIGGER = 100_000


def clear_trigger(context: int | None) -> int:
    """CONTEXT_CLEAR_TRIGGER, lowered for a model whose context is too small for
    it: results may fill about a quarter of the window (at ~3 chars a token)."""
    trigger = settings.CONTEXT_CLEAR_TRIGGER
    return min(trigger, context * 3 // 4 if context else _UNKNOWN_CONTEXT_TRIGGER)


def clear_old_tool_results(
    messages: list[dict[str, Any]], context: int | None = None,
) -> list[dict[str, Any]]:
    """The messages as sent to the model, with stale tool results replaced by a
    stub so a long tool-heavy turn doesn't drag every page it ever read
    into every later call.

    Walking the results oldest-first, whenever the still-uncleared ones exceed
    `clear_trigger(context)` characters, all but the newest
    CONTEXT_KEEP_TOOL_RESULTS are cleared. Small results stay, and so does every
    result of the latest step, however many there are: the model hasn't seen
    those yet. The boundary depends only on the results seen so far, so
    appending messages never moves it backwards: it advances in occasional
    jumps, and the prompt cache survives everywhere except right after a jump."""
    trigger = clear_trigger(context)
    if trigger <= 0:
        return messages
    keep = settings.CONTEXT_KEEP_TOOL_RESULTS
    idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    sizes = [len(messages[i].get("content") or "") for i in idx]
    sizes = [0 if size <= SMALL_RESULT_CHARS else size for size in sizes]
    boundary = 0  # tool results before this position are cleared
    step = 0  # position of the first result of the step being walked
    live = 0
    for n, size in enumerate(sizes):
        if n and idx[n] != idx[n - 1] + 1:
            step = n
        live += size
        if live > trigger:
            new_boundary = max(boundary, min(n + 1 - keep, step))
            live -= sum(sizes[boundary:new_boundary])
            boundary = new_boundary
    stale = [i for i, size in zip(idx[:boundary], sizes) if size]
    if not stale:
        return messages
    out = list(messages)
    for i in stale:
        m = out[i]
        out[i] = {
            **m,
            "content": (
                f"[{m.get('name') or 'tool'} result cleared to save context "
                f"({len(m.get('content') or '')} chars). Call the tool again if "
                "you need it.]"
            ),
        }
    return out


async def _run_tool_calls(
    registry: Registry, calls: list[dict[str, Any]], seen: dict[tuple[str, str], str],
) -> AsyncGenerator[tuple[int, str], None]:
    """Yield (index into `calls`, result) as each call finishes. Consecutive
    read-only calls run concurrently, so their results arrive in completion
    order; any other call runs alone, after everything before it. `seen` maps
    each read-only call already answered this turn to the id of that answer."""
    async def one(i: int, tc: dict[str, Any]) -> tuple[int, str]:
        return i, await _run_one(tc)

    async def _run_one(tc: dict[str, Any]) -> str:
        name = tc["function"]["name"]
        raw_args = tc["function"]["arguments"] or "{}"
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            return f"Invalid tool arguments (not valid JSON): {exc}"
        if name not in READ_ONLY_TOOLS or name in REPEATABLE_TOOLS:
            return await registry.call(name, args)
        key = (name, json.dumps(args, sort_keys=True))
        if key in seen:
            log.info("Tool %s skipped (duplicate call)", name)
            return _DUPLICATE_CALL
        seen[key] = tc["id"]
        result = await registry.call(name, args)
        if result.startswith(f"Error running tool '{name}'"):
            seen.pop(key, None)  # nothing to reuse, so let the model retry
        return result

    batch: list[tuple[int, dict[str, Any]]] = []
    for i, tc in enumerate([*calls, None]):  # sentinel flushes the last batch
        if tc is not None and tc["function"]["name"] in READ_ONLY_TOOLS:
            batch.append((i, tc))
            continue
        if batch:
            for done in asyncio.as_completed([one(j, b) for j, b in batch]):
                yield await done
            batch = []
        if tc is not None:
            yield await one(i, tc)


async def agent_loop(
    client: Any,
    provider: str,
    model: str,
    messages: list[dict[str, Any]],
    registry: Registry,
    *,
    extra_body: dict[str, Any] | None = None,
    max_iterations: int | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """The model ⇄ tools loop: stream a completion, run the tool calls it asks
    for, append the results, repeat until it answers without tools or the
    iteration cap is hit.

    `messages` is extended in place. Yields a `tool_call` event ({name,
    arguments}) as each call starts, then finally `done` ({text}) or `error`
    ({message})."""
    tool_schemas = registry.schemas()
    final_answer = ""
    seen_calls: dict[tuple[str, str], str] = {}  # read-only call → id of its result

    iteration_cap = max_iterations or settings.MAX_AGENT_ITERATIONS
    context = await asyncio.to_thread(context_window, provider, model)  # may fetch
    # Set once a reply hits MAX_OUTPUT_TOKENS: the next call runs without tools
    # or reasoning so the model has to answer. A second cut-off ends the turn.
    forcing_answer = False
    # One spare iteration so a cut-off on the last step still gets its retry.
    for _i in range(iteration_cap + 1):
        if _i == iteration_cap and not forcing_answer:
            break
        # On the final allowed step, don't let the loop dead-end with no answer:
        # tell the model it's out of tool budget and strip the tools so it must
        # return its best prose answer from what it already gathered.
        final_pass = _i == iteration_cap - 1
        if final_pass:
            messages.append({
                "role": "user",
                "content": (
                    "(system) You've reached the tool-use limit for this turn. "
                    "Do not call any more tools — give your best final answer now "
                    "using what you already have."
                ),
            })
        sent = clear_old_tool_results(messages, context)
        # A cleared result is no longer "above": its stub invites the model to
        # call the tool again, so stop treating that call as a duplicate.
        cleared = {
            m.get("tool_call_id") for m, s in zip(messages, sent) if s is not m
        }
        if cleared:
            seen_calls = {k: i for k, i in seen_calls.items() if i not in cleared}
        call_body = no_think_extra_body(provider, model) if forcing_answer else extra_body
        cap_kwargs = (
            {"max_tokens": settings.MAX_OUTPUT_TOKENS} if settings.MAX_OUTPUT_TOKENS else {}
        )

        async def _create(body=call_body):
            return await client.chat.completions.create(
                model=model,
                messages=sent,
                tools=None if (final_pass or forcing_answer) else (tool_schemas or None),
                stream=True,
                stream_options={"include_usage": True},  # for the log line below
                extra_body=body,
                **cap_kwargs,
            )

        try:
            try:
                stream = await with_retries(_create)
            except openai.BadRequestError:
                if not forcing_answer or "chat_template_kwargs" not in call_body:
                    raise
                # The server doesn't take the thinking switch: ask without it.
                plain = {k: v for k, v in call_body.items() if k != "chat_template_kwargs"}
                stream = await with_retries(lambda: _create(plain))
        except Exception as exc:
            log.error("Completion call failed: %s: %s", type(exc).__name__, exc)
            yield {"type": "error", "message": describe_error(exc)}
            return

        content_buf = ""
        reasoning_buf = ""
        reasoning_details: list[dict[str, Any]] = []
        reasoning_content = ""  # thinking that came in the field of that name
        tool_calls: list[dict[str, Any]] = []
        finish_reason = None
        prompt_tokens = call_tokens = 0

        try:
            async for chunk in stream:
                # The usage chunk arrives last and carries no choices — read it first.
                u = getattr(chunk, "usage", None)
                if u:
                    call_tokens = getattr(u, "completion_tokens", None) or call_tokens
                    prompt_tokens = getattr(u, "prompt_tokens", None) or prompt_tokens
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if choice.finish_reason:
                    finish_reason = choice.finish_reason

                # Reasoning text. Field name differs by provider/engine:
                # - reasoning_content: DeepSeek-style servers.
                # - reasoning: flat string per chunk (some gateways).
                # - reasoning_details: structured array fallback.
                reasoning_piece = getattr(delta, "reasoning_content", None)
                reasoning_content += reasoning_piece or ""
                reasoning_piece = reasoning_piece or getattr(delta, "reasoning", None)
                details = getattr(delta, "reasoning_details", None) or []
                _merge_reasoning_details(reasoning_details, details)
                if not reasoning_piece:
                    for rd in details:
                        reasoning_piece = (reasoning_piece or "") + (
                            getattr(rd, "text", None) or getattr(rd, "summary", None) or ""
                        )
                if reasoning_piece:
                    reasoning_buf += reasoning_piece

                if getattr(delta, "content", None):
                    content_buf += delta.content

                for tc in getattr(delta, "tool_calls", None) or []:
                    while len(tool_calls) <= tc.index:
                        tool_calls.append(_new_tool_call())
                    slot = tool_calls[tc.index]
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function and tc.function.name:
                        slot["function"]["name"] = tc.function.name
                    if tc.function and tc.function.arguments:
                        slot["function"]["arguments"] += tc.function.arguments
        except openai.APIError as exc:
            # The endpoint failed mid-stream (it reports some errors, e.g. an
            # upstream outage, only after the response has started).
            log.error("Completion stream failed: %s: %s", type(exc).__name__, exc)
            yield {"type": "error", "message": describe_error(exc)}
            return

        log.info("%s: %d prompt + %d completion tokens", model, prompt_tokens, call_tokens)

        if finish_reason == "length":
            # The reply hit the output cap (or the context filled). Cut-off text
            # is almost always a repetition loop, so none of it is kept.
            log.warning(
                "Reply cut off at the output cap (%d tokens: %d reasoning chars,"
                " %d answer chars, %d tool calls)%s",
                call_tokens, len(reasoning_buf), len(content_buf), len(tool_calls),
                "; giving up" if forcing_answer else "; asking for a direct answer",
            )
            if forcing_answer:
                yield {
                    "type": "error",
                    "message": "The reply ran past the output limit twice and was cut off.",
                }
                return
            forcing_answer = True
            messages.append({
                "role": "user",
                "content": (
                    "(system) Your last reply ran past the output limit and was cut"
                    " off, most likely because it got stuck repeating itself. It"
                    " has been discarded. Do not reason any further and do not"
                    " call tools: answer now, directly and concisely, from what"
                    " you already have."
                ),
            })
            continue

        # The model's reasoning stays on the tool-call message, in the form the
        # server sent it, so the next iteration replays it. Without it the model
        # starts every step over, forgetting what it had worked out.
        if tool_calls:
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": content_buf or None,
                "tool_calls": tool_calls,
            }
            if reasoning_details:
                assistant_msg["reasoning_details"] = reasoning_details
            elif reasoning_content:
                assistant_msg["reasoning_content"] = reasoning_content
            messages.append(assistant_msg)
        if content_buf:
            final_answer = content_buf

        if finish_reason == "tool_calls" or tool_calls:
            for tc in tool_calls:
                yield {
                    "type": "tool_call", "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"] or "{}",
                }
            # Results arrive in completion order; the conversation records them
            # in the order the model asked.
            results = {
                i: result
                async for i, result in _run_tool_calls(registry, tool_calls, seen_calls)
            }
            for i, tc in enumerate(tool_calls):
                messages.append({
                    "role": "tool", "tool_call_id": tc["id"],
                    "name": tc["function"]["name"], "content": results[i],
                })
            continue  # loop back for the model's next step

        yield {"type": "done", "text": final_answer}
        return

    yield {"type": "error", "message": f"Stopped after {iteration_cap} tool iterations."}
