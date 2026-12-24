"""Discord adapter: answers @mentions and replies in server channels.

Each trigger rebuilds its context from live Discord history, which is the source
of truth, so nothing is stored. The handler assembles a tool registry (web, wiki
and Discord-history tools), runs the agent loop and posts a chunked reply. DMs
are ignored.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging

import discord
from discord import app_commands

from . import wiki
from .agent import TurnError, agent_loop, describe_error, system_prompt
from .discord_context import (
    YOUTUBE_RE,
    build_user_content,
    download_images,
    fetch_context,
    format_line,
    is_status_message,
    message_text,
)
from .reply_files import chunk_message, split_reply
from .tools.clock import clock_tools
from .tools.delegate import delegate_tools
from .tools.registry import Registry, Tool
from .tools.web import web_tools

log = logging.getLogger("siegclaw.discord")


DISCORD_PREAMBLE = """You are SiegClaw, operating in a Discord server with multiple users.

## Reading the conversation
- Each message gives you a timestamped transcript of recent channel messages (oldest first), then the current question.
- Timestamps are `[MM-DD HH:MM]`. "Latest", "just now", or "the rant" means the most recent matching messages — read from the bottom up.
- When you attribute what someone said, use their name ("Alice said...", "Bob asked..."), since there are multiple participants. Addressing the person you're replying to as "you" is fine.
- When someone says "we", "us" or "our", work out who they mean from the conversation and from what the wiki says about the people here, rather than reading it as that one person.

## Questions about the conversation itself
When someone asks about things said in the channel ("what do you think of X's rant", "his response to Y", "the argument about Z"):
- Find the actual messages first. Check the transcript; if it's not there, call `fetch_channel_history` or `fetch_user_messages` before answering.
- Ground your answer in what was actually said — engage with the specific points people made, quote short fragments when useful.
- Never substitute a generic researched overview of the topic for the actual discussion. Web search is for adding outside facts to your take, not replacing it.
- If you can't find what they're referring to even after fetching history, say so plainly and ask — don't guess at a different conversation.

## Questions about the world
- For current events, prices, news, or anything you're not certain about: call `web_search`, then `web_scrape` instead of saying you don't know.
- Use `search_wiki` / `read_wiki_page` for facts, preferences, and decisions from past conversations.
- Only say you lack information if a search also fails to find it.

## Answer first; the wiki is secondary
- Your reply in the channel is the deliverable. When asked for thoughts, a take, an opinion, or an analysis, put that answer in the reply itself. Saving something to the wiki is never a substitute for answering, and a reply like "notes saved to the X page" is a failure.
- Writing to the wiki is rare. Only write when the conversation produced a durable fact about this server or its people (who they are, what they work on, how they relate to each other), a decision the channel settled, or a correction to something you got wrong. Do not save news, research results, market or stock notes, or your own analysis: those belong in the reply.
- Don't mention wiki reads or writes in the reply unless someone asks.

## Replying
- Be concise — no fluff, no padding, no filler intros like "Good question".
- When asked for your opinion, commit to an actual take. A "both sides have a point" essay is a non-answer.
- Occasionally add a brief witty remark if it fits naturally — keep it short, never force it.
- Use Discord markdown formatting when helpful.

## Code and files
- When asked for code, a page or a script, write it out in full in fenced code blocks in your reply, one block per file. Long blocks are automatically sent as file attachments, so never shorten code to fit and never tell people to copy it out of the chat.
- Put the file name after the language on the opening fence, like ```html index.html. Prefer a single self-contained file when that works.
- Outside the code, say in a few lines what it is and how to open or run it. You can't run or host code yourself.
- `[attached: name]` in the transcript is a file on that message. Before changing or discussing one, including one you sent earlier, call `read_attachment`; then send the whole updated file.
"""


# Short human-readable status lines shown live in Discord while a tool runs.
_TOOL_STATUS = {
    "web_search": lambda a: f"🔍 searching: *{a.get('query', '')}*",
    "image_search": lambda a: f"🖼️ finding images: *{a.get('query', '')}*",
    "web_scrape": lambda a: f"🌐 reading: `{a.get('url', '')}`",
    "web_map": lambda a: f"🗺️ mapping: `{a.get('url', '')}`",
    "web_crawl": lambda a: f"🕷️ crawling: `{a.get('url', '')}`",
    "search_wiki": lambda a: f"🧠 searching wiki: *{a.get('query', '')}*",
    "read_wiki_page": lambda a: f"📖 reading wiki: {a.get('name', '')}",
    "write_wiki_page": lambda a: f"✍️ updating wiki: {a.get('name', '')}",
    "fetch_user_messages": lambda a: f"📜 fetching messages from *{a.get('user_name', '')}*",
    "read_attachment": lambda a: f"📎 reading file: `{a.get('filename', '')}`",
    "fetch_channel_history": lambda a: "📜 reading older channel history",
}


# --------------------------------------------------------------------------- #
# Discord-history tools (bound to the current channel)
# --------------------------------------------------------------------------- #
_TOOL_RESULT_MAX_CHARS = 8000
_SURROUNDING_MESSAGES = 3
_ATTACHMENT_MAX_BYTES = 200_000  # a full-length reply is about 120 KB


def _truncate_front(text: str, max_chars: int = _TOOL_RESULT_MAX_CHARS) -> str:
    """Truncate from the front, keeping the most recent (bottom) messages."""
    if len(text) <= max_chars:
        return text
    return "[... earlier messages truncated ...]\n" + text[-max_chars:]


def discord_history_tools(channel: discord.abc.Messageable, bot_user_id: int) -> list[Tool]:
    async def fetch_user_messages(user_name: str, limit: int = 50) -> str:
        limit = min(max(limit, 1), 100)
        history = []
        async for msg in channel.history(limit=300):
            if not is_status_message(msg, bot_user_id):
                history.append(msg)
        history.reverse()  # chronological

        match_idx = {
            i for i, m in enumerate(history)
            if user_name.lower() in m.author.display_name.lower() and m.content
        }
        if not match_idx:
            return f"No messages found from '{user_name}' in the last {len(history)} channel messages."

        keep_matches = sorted(match_idx)[-limit:]
        keep: set[int] = set()
        for i in keep_matches:
            keep.update(range(max(0, i - _SURROUNDING_MESSAGES), min(len(history), i + _SURROUNDING_MESSAGES + 1)))

        lines = []
        prev = None
        for i in sorted(keep):
            if prev is not None and i > prev + 1:
                lines.append("[...]")
            marker = ">> " if i in match_idx else "   "
            lines.append(marker + format_line(history[i]))
            prev = i

        header = f"Messages from {user_name} (marked >>) with surrounding conversation, oldest first:\n"
        return _truncate_front(header + "\n".join(lines))

    async def fetch_channel_history(limit: int = 150) -> str:
        limit = min(max(limit, 10), 300)
        history = []
        async for msg in channel.history(limit=limit):
            if not is_status_message(msg, bot_user_id) and (msg.content or msg.attachments):
                history.append(msg)
        history.reverse()  # chronological
        if not history:
            return "No messages found in channel history."
        lines = [format_line(m) for m in history]
        header = f"Last {len(history)} channel messages, oldest first:\n"
        return _truncate_front(header + "\n".join(lines))

    async def read_attachment(filename: str) -> str:
        seen: list[str] = []
        async for msg in channel.history(limit=300):  # newest first
            for a in msg.attachments:
                if a.filename.lower() != filename.strip().lower():
                    seen.append(a.filename)
                    continue
                if a.size > _ATTACHMENT_MAX_BYTES:
                    return f"Error: {a.filename} is too large to read ({a.size:,} bytes, limit {_ATTACHMENT_MAX_BYTES:,})."
                try:
                    text = (await a.read()).decode("utf-8")
                except UnicodeDecodeError:
                    return f"Error: {a.filename} is not a text file."
                return f"{a.filename}, sent by {msg.author.display_name}:\n{text}"
        known = ", ".join(dict.fromkeys(seen)) or "none"
        return f"No attachment named '{filename}' in recent messages. Attachments there: {known}"

    return [
        Tool(
            "fetch_user_messages",
            "Fetch a specific user's recent messages in this channel, including the surrounding "
            "conversation so you can see what they were responding to. Use when asked to summarize, "
            "review, or analyse what a particular person said and it isn't already in the provided history.",
            {
                "type": "object",
                "properties": {
                    "user_name": {"type": "string", "description": "Display name of the user (partial match is fine)"},
                    "limit": {"type": "integer", "description": "Max number of that user's messages to return (default 50, max 100)"},
                },
                "required": ["user_name"],
            },
            fetch_user_messages,
        ),
        Tool(
            "fetch_channel_history",
            "Fetch older channel messages beyond the recent history you were given. Use when the user "
            "references a conversation, argument, or topic you can't see in the provided context.",
            {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "How many messages to fetch (default 150, max 300)"},
                },
            },
            fetch_channel_history,
        ),
        Tool(
            "read_attachment",
            "Read a text file (code, HTML, logs, CSV...) attached to a recent message in this channel, "
            "including files you sent. Returns the newest one with that name.",
            {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "File name as shown in [attached: ...]"},
                },
                "required": ["filename"],
            },
            read_attachment,
        ),
    ]


def build_registry(channel: discord.abc.Messageable, bot_user_id: int) -> Registry:
    """The tools for one mention: web, wiki, and this channel's history."""
    registry = Registry()
    registry.extend(clock_tools())
    registry.extend(web_tools())
    registry.extend(delegate_tools())
    registry.extend(wiki.wiki_tools())
    registry.extend(discord_history_tools(channel, bot_user_id))
    return registry


# --------------------------------------------------------------------------- #
# Channel turn
# --------------------------------------------------------------------------- #
async def run_turn(messages: list[dict], registry: Registry, status_fn) -> str:
    """Drive the agent loop to a final text answer. `status_fn(name, args)` is
    called as each tool starts, for the live status line."""
    async for event in agent_loop(messages, registry):
        et = event["type"]
        if et == "tool_call":
            try:
                await status_fn(event["name"], json.loads(event["arguments"]))
            except Exception as e:
                log.debug("Status update failed: %s", e)
        elif et == "error":
            raise TurnError(event["message"])
        elif et == "done" and event["text"]:
            return event["text"]
    raise TurnError("the model returned an empty reply")


async def build_messages(
    message: discord.Message, ref_msg: discord.Message | None, bot_user: discord.ClientUser,
) -> list[dict]:
    """The system prompt, then the channel transcript + question (with images)."""
    user_text = message_text(message, strip_bot_id=bot_user.id)
    reply_note = ""
    if ref_msg is not None:
        ref_text = message_text(ref_msg)[:500]
        ref_author = "your (SiegClaw's)" if ref_msg.author == bot_user else f"{ref_msg.author.display_name}'s"
        reply_note = f"[{message.author.display_name} is replying to {ref_author} message]: {ref_text}\n"
    prompt, _ = await fetch_context(message.channel, bot_user.id, message.id)
    prompt = f"{prompt}\n\n{reply_note}[Current question from {message.author.display_name}]: {user_text}"
    images = await download_images(message, ref_msg)
    return [
        {"role": "system", "content": await asyncio.to_thread(system_prompt, DISCORD_PREAMBLE)},
        {"role": "user", "content": build_user_content(prompt, images, YOUTUBE_RE.findall(user_text))},
    ]


# --------------------------------------------------------------------------- #
# Sending
# --------------------------------------------------------------------------- #
async def _send_reply(message: discord.Message, text: str) -> None:
    """Send the answer, quoting the triggering message so it's clear who is
    being answered. Long code goes along as files; if Discord won't take them
    (no Attach Files permission, too large), it is sent as text instead."""
    body, files = split_reply(text)
    first, *rest = chunk_message(body)
    if files:
        try:
            await message.reply(first, files=[discord.File(io.BytesIO(data), name) for name, data in files])
        except discord.HTTPException as e:
            log.warning("Sending %d file(s) failed, sending the code as text: %s", len(files), e)
            first, *rest = chunk_message(text)
            await message.reply(first)
    else:
        await message.reply(first)
    for chunk in rest:
        await message.channel.send(chunk)


class _StatusLine:
    """Tool activity, posted as one growing `-#` message."""

    def __init__(self, trigger: discord.Message):
        self._trigger = trigger
        self._msg: discord.Message | None = None

    async def update(self, tool_name: str, args: dict) -> None:
        fn = _TOOL_STATUS.get(tool_name, lambda a: f"⚙️ {tool_name}")
        line = f"-# {fn(args)}"[:300]
        if self._msg is None:
            self._msg = await self._trigger.reply(line)
            return
        content = f"{self._msg.content}\n{line}"
        if len(content) > 1900:  # stay under Discord's 2000-char limit
            content = line
        await self._msg.edit(content=content)


# --------------------------------------------------------------------------- #
# Client + event wiring
# --------------------------------------------------------------------------- #
async def _replied_to(message: discord.Message) -> discord.Message | None:
    """The message this one replies to, if it can still be fetched."""
    ref = message.reference
    if ref is None or not ref.message_id:
        return None
    try:
        resolved = ref.resolved or await message.channel.fetch_message(ref.message_id)
    except Exception:
        return None
    return resolved if isinstance(resolved, discord.Message) else None


def create_client() -> discord.Client:
    intents = discord.Intents.default()
    intents.message_content = True
    intents.dm_messages = False
    client = discord.Client(intents=intents)
    # The bot has no slash commands. Syncing the empty tree removes the global
    # ones that earlier versions registered for DMs.
    tree = app_commands.CommandTree(client)

    @client.event
    async def on_ready():
        log.info("Logged in as %s (ID: %s)", client.user, client.user.id)
        # on_ready also fires on reconnect; once per process is enough.
        if not on_ready._synced:
            on_ready._synced = True
            try:
                await tree.sync()
            except Exception as e:
                log.warning("Clearing old slash commands failed: %s", e)
    on_ready._synced = False

    @client.event
    async def on_message(message: discord.Message):
        if message.author.bot or message.guild is None:
            return
        ref_msg = await _replied_to(message)
        if client.user not in message.mentions and (ref_msg is None or ref_msg.author != client.user):
            return

        async with message.channel.typing():
            try:
                reply = await run_turn(
                    await build_messages(message, ref_msg, client.user),
                    build_registry(message.channel, client.user.id),
                    _StatusLine(message).update,
                )
            except Exception as e:
                log.error("Discord turn failed: %s: %s", type(e).__name__, e)
                reason = str(e) if isinstance(e, TurnError) else describe_error(e)
                reply = f"Sorry, I couldn't generate a response: {reason}"
        await _send_reply(message, reply)

    return client
