"""Entry point: `python -m app.main` runs the Discord bot until it is stopped."""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys

from . import wiki
from .config import settings
from .discord_bot import create_client

log = logging.getLogger("siegclaw")


async def run(token: str) -> None:
    async with create_client() as client:
        # `docker stop` sends SIGTERM, which Python as PID 1 would otherwise ignore.
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, lambda: loop.create_task(client.close()))
        await client.start(token)


def main() -> None:
    logging.basicConfig(
        stream=sys.stdout, level=logging.WARNING,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S",
    )
    log.setLevel(logging.INFO)
    if not settings.DISCORD_BOT_TOKEN:
        sys.exit("No Discord token. Set one with: python -m app.configure set DISCORD_BOT_TOKEN")
    wiki.ensure_wiki()
    # Short commit sha the image was built from ("dev" for a local build).
    log.info("Starting version %s", os.getenv("GIT_SHA", "dev")[:7])
    asyncio.run(run(settings.DISCORD_BOT_TOKEN))


if __name__ == "__main__":
    main()
