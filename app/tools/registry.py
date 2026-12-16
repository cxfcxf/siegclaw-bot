"""Uniform tool abstraction shared by builtin, web, wiki, and MCP tools."""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from typing import Any, Callable


class ToolArgumentError(Exception):
    """The model's arguments can't be used; the message tells it what to fix."""


def _coerce(value: Any, kind: str | None) -> Any:
    """`value` as the schema type `kind`, accepting the near misses models make
    ("10" for 10, "true" for true). Raises ValueError when it can't be."""
    if kind == "integer":
        if isinstance(value, bool):
            raise ValueError
        if isinstance(value, str):
            value = float(value)
        if isinstance(value, float):
            if not value.is_integer():
                raise ValueError
            return int(value)
        if not isinstance(value, int):
            raise ValueError
    elif kind == "boolean" and not isinstance(value, bool):
        word = str(value).strip().lower()
        if word not in ("true", "false", "1", "0"):
            raise ValueError
        return word in ("true", "1")
    elif kind == "string" and not isinstance(value, str):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError
        return str(value)
    return value


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema for the arguments object
    handler: Callable[..., Any]  # sync or async; receives **kwargs
    # For tools that change something: refuse a call with arguments we don't
    # understand instead of running it without them (a dropped `cwd` or
    # `append` would make it do something else).
    strict: bool = False

    def schema(self) -> dict[str, Any]:
        """OpenAI `tools` array entry."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    async def run(self, args: dict[str, Any]) -> str:
        args, notes = self.clean_args(args)
        if inspect.iscoroutinefunction(self.handler):
            result = await self.handler(**args)
        else:
            # Offload blocking handlers (bash, file IO, httpx) off the event loop.
            result = await asyncio.to_thread(self.handler, **args)
        result = result if isinstance(result, str) else str(result)
        return f"{result}\n\n[{' '.join(notes)}]" if notes else result

    def clean_args(self, args: Any) -> tuple[dict[str, Any], list[str]]:
        """Repair the argument mistakes models make, so one doesn't cost a tool
        round. Returns the arguments to call with and notes for the model about
        anything ignored; raises ToolArgumentError when the call can't be saved."""
        params = inspect.signature(self.handler).parameters.values()
        if any(p.kind is p.VAR_KEYWORD for p in params):
            return args, []  # MCP: the server validates its own arguments
        # Some models can't emit an empty arguments object and invent one
        # ({"time": ""}). A tool that takes nothing has nothing to get wrong.
        if not params:
            return {}, []
        props = self.parameters.get("properties") or {}
        required = self.parameters.get("required") or []
        accepts = f"{self.name} accepts: {', '.join(props)}."
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ToolArgumentError(f"arguments must be a JSON object. {accepts}")

        unknown = [k for k in args if k not in props]
        if unknown and self.strict:
            raise ToolArgumentError(
                f"unknown argument(s) {', '.join(unknown)}; nothing was done. {accepts}"
            )
        notes = [f"Ignored unknown argument(s) {', '.join(unknown)}. {accepts}"] if unknown else []

        clean: dict[str, Any] = {}
        for key, value in args.items():
            if key not in props:
                continue
            # An empty optional argument means "not given": use the default.
            if key not in required and (value is None or value == ""):
                continue
            kind = props[key].get("type")
            try:
                clean[key] = _coerce(value, kind)
            except (ValueError, OverflowError):
                problem = f"{key} must be of type {kind}, got {value!r}"
                if key in required or self.strict:
                    raise ToolArgumentError(f"{problem}. {accepts}") from None
                notes.append(f"Used the default for {key}: {problem}.")
        # Strict tools may take an empty string (edit_file deleting text).
        missing = [
            k for k in required
            if k not in clean or (not self.strict and clean[k] == "")
        ]
        if missing:
            raise ToolArgumentError(f"missing required argument(s) {', '.join(missing)}. {accepts}")
        return clean, notes


class Registry:
    """Collects tools and dispatches calls by name."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def add(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def extend(self, tools: list[Tool]) -> None:
        for t in tools:
            self.add(t)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    async def call(self, name: str, args: dict[str, Any]) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'."
        try:
            return await tool.run(args)
        except ToolArgumentError as exc:
            return f"Error running tool '{name}': {exc}"
        except Exception as exc:  # surface to the model, don't crash the loop
            return f"Error running tool '{name}': {type(exc).__name__}: {exc}"
