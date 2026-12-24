"""Turns a model reply into what Discord gets: message texts and file attachments.

A reply that fits in one message is sent as is. In a longer one, every code
block over INLINE_CODE_MAX characters becomes an attachment, since a program cut
into 2000-character messages can't be copied or run. Files are built in memory.
"""
from __future__ import annotations

import re

from .config import MAX_DISCORD_LENGTH

INLINE_CODE_MAX = 1000
MAX_FILES = 10  # Discord's limit per message

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*([^`]*)$")
_NAME = r"[\w-][\w.-]*\.[A-Za-z][A-Za-z0-9]{0,9}"
_NAME_RE = re.compile(rf"(?:^|[\s/=\"'(]){_NAME}(?=$|[\s\"'),])")
_QUOTED_NAME_RE = re.compile(rf"`(?:[^`\s]*/)?({_NAME})`")

# Language tag -> file extension, where they differ.
_EXTENSIONS = {
    "python": "py", "py3": "py", "javascript": "js", "node": "js", "typescript": "ts",
    "bash": "sh", "shell": "sh", "zsh": "sh", "powershell": "ps1", "markdown": "md",
    "yml": "yaml", "rust": "rs", "ruby": "rb", "kotlin": "kt", "golang": "go",
    "csharp": "cs", "c#": "cs", "c++": "cpp", "text": "txt", "plaintext": "txt",
}


def _info_name(info: str) -> str | None:
    """The file name in a fence's info string (```html index.html), if any."""
    m = _NAME_RE.search(info)
    return m.group(0).strip(" \t/=\"'(") if m else None


def _extension(info: str) -> str:
    lang = info.split()[0].lower() if info.split() else ""
    lang = _EXTENSIONS.get(lang, lang)
    return lang if re.fullmatch(r"[a-z0-9]{1,10}", lang) else "txt"


def _file_name(info: str, before: str, taken: set[str]) -> str:
    """Name from the fence, else one the text just before it gives in backticks
    with the right extension, else a generic one. Never repeats within a reply."""
    ext = _extension(info)
    name = _info_name(info)
    if name is None:
        same = {ext, "htm" if ext == "html" else ext, "yml" if ext == "yaml" else ext}
        named = [n for n in _QUOTED_NAME_RE.findall(before)
                 if n.rsplit(".", 1)[1].lower() in same and n.lower() not in taken]
        name = named[-1] if named else ("index.html" if ext == "html" else f"code.{ext}")
    stem, _, suffix = name[-80:].lstrip(".-").rpartition(".")
    name, n = f"{stem}.{suffix}", 2
    while name.lower() in taken:
        name, n = f"{stem}-{n}.{suffix}", n + 1
    taken.add(name.lower())
    return name


def _segments(text: str) -> list[tuple[str | None, str, str]]:
    """Split into (info, body, raw): info is None for prose, else the fence's info
    string. A fence with a language inside a block opens a nested one, so a
    README holding its own code blocks stays whole."""
    out: list[tuple[str | None, str, str]] = []
    prose: list[str] = []
    block: list[str] = []
    marker, info, depth = "", "", 0
    for line in text.splitlines(keepends=True):
        m = _FENCE_RE.match(line.rstrip("\r\n"))
        if depth == 0:
            if m:
                if prose:
                    out.append((None, "", "".join(prose)))
                    prose = []
                marker, info, depth, block = m.group(1), m.group(2).strip(), 1, [line]
            else:
                prose.append(line)
            continue
        block.append(line)
        if m and m.group(1)[0] == marker[0]:
            if m.group(2).strip():
                depth += 1
            elif depth > 1 or len(m.group(1)) >= len(marker):
                depth -= 1
                if depth == 0:
                    out.append((info, "".join(block[1:-1]), "".join(block)))
    if depth:  # never closed: everything after the fence is the block
        out.append((info, "".join(block[1:]), "".join(block)))
    if prose:
        out.append((None, "", "".join(prose)))
    return out


def split_reply(text: str) -> tuple[str, list[tuple[str, bytes]]]:
    """The reply with its long code blocks taken out, and those as (name, data)."""
    if len(text) <= MAX_DISCORD_LENGTH:
        return text, []
    parts: list[str] = []
    files: list[tuple[str, bytes]] = []
    taken: set[str] = set()
    before = ""
    for info, body, raw in _segments(text):
        if info is None:
            before = raw
        elif len(body) > INLINE_CODE_MAX and len(files) < MAX_FILES:
            name = _file_name(info, before, taken)
            files.append((name, body.encode()))
            raw = f"📎 `{name}`\n"
            before = ""
        parts.append(raw)
    return "".join(parts).strip(), files


def chunk_message(text: str) -> list[str]:
    """Split text to Discord's length limit at line ends, moving a code block
    that would be cut to the next message, or closing and reopening it."""
    chunks = []
    while len(text) > MAX_DISCORD_LENGTH:
        room = MAX_DISCORD_LENGTH - 4  # for a closing fence
        cut = text.rfind("\n", 1, room)
        if cut < 200:  # one very long line: cut inside it
            cut = room
        opened = None
        pos = 0
        for line in text[:cut].splitlines(keepends=True):
            m = _FENCE_RE.match(line.rstrip("\r\n"))
            if m:
                opened = None if opened else (pos, line.strip())
            pos += len(line)
        head, tail = text[:cut], text[cut:].lstrip("\n")
        if opened and text[:opened[0]].strip():
            head, tail = text[:opened[0]].rstrip("\n"), text[opened[0]:]
        elif opened and len(opened[1]) < 100 and cut > len(opened[1]) + 1:
            head, tail = f"{head}\n```", f"{opened[1]}\n{text[cut:].removeprefix(chr(10))}"
        chunks.append(head)
        text = tail
    if text.strip() or not chunks:
        chunks.append(text)
    return chunks
