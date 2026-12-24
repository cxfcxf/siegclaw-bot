# SiegClaw bot

A self-hosted Discord bot for server channels. Mention it or reply to it and it
answers, using any OpenAI-compatible model, web search and scraping, the
channel's own history, and a shared wiki it keeps about the server.

It is one Python process with no web server and no open ports. It ignores DMs
and stores no conversations.

## Quick start

```bash
cp .env.example .env      # then fill it in
docker compose up --build -d
```

The bot needs the **Message Content** intent enabled in the Discord developer
portal.

*OrbStack note: if a build fails on DNS, add `--build-arg HTTP_PROXY=""`.*

Without Docker:

```bash
pip install -e .
set -a; . ./.env; set +a
python -m app.main
```

## Settings

Everything is in `.env`, read once at startup.
[`.env.example`](.env.example) lists every setting with its default. Three are
required: `DISCORD_BOT_TOKEN`, `LLM_BASE_URL` and `DEFAULT_MODEL`.

`BRAVE_API_KEYS`, `TAVILY_API_KEYS` and `FIRECRAWL_API_KEY` each take several
keys separated by commas, pooling several accounts into one allowance. Firecrawl
spends the account that renews soonest first.

`.env` holds the only copy of the bot token and API keys. It is gitignored; back
it up.

## Deploying

The live bot runs on a home NAS (UGREEN DXP2800, x86_64, Debian-based UGOS)
as one container. The development checkout is a separate machine and does not
run the live bot. This section is the whole procedure; follow it rather than
improvising a different one.

### How the pieces fit

| Piece | Where | Role |
|---|---|---|
| Source | this repo, branch `main` | The only place code changes are made |
| Image build | `.github/workflows/publish-image.yml` | On every push to `main`, builds for `linux/amd64` and publishes `ghcr.io/cxfcxf/siegclaw-bot:latest` plus a tag per full commit sha. The package is public, so pulling needs no login |
| Server definition | [`deploy/compose.yaml`](deploy/compose.yaml) | The compose file the server runs |
| Server folder | `/volume1/docker/siegclaw-bot` (the NAS's SSD) | Holds a copy of that `compose.yaml` and the state below. No source code, no git |
| State | `.env` and `wiki/` in the server folder | Settings with every key, and the bot's wiki. The image holds only code, so replacing it never touches state |

The root `docker-compose.yml` is for development only: it builds from the
checkout. The server never uses it.

### Shipping a code change

1. Commit and push to `main`.
2. Wait for the **Publish image** workflow to succeed: `gh run watch`, or the
   repo's Actions tab. Pushes that only touch markdown or `deploy/` are skipped
   on purpose — there is nothing new to deploy.
3. Update the container on the server. Either press update on the
   `siegclaw-bot` container in the UGOS Docker app, or in a shell there:

   ```bash
   cd /volume1/docker/siegclaw-bot
   docker compose pull && docker compose up -d
   ```

4. Confirm with `docker compose logs --tail 20`: `Starting version` shows the
   short sha that is running, which should equal `git rev-parse --short=7 HEAD`,
   followed by `Logged in as …`.

Nothing on the server updates by itself, and that is deliberate: do not add
an auto-updater (Watchtower or similar). An update restarts the bot, which
drops it from Discord for a few seconds and cuts off a reply in progress, so
it happens when someone chooses.

### Changing the server's compose file

Edit `deploy/compose.yaml` here, push, then copy it over
`/volume1/docker/siegclaw-bot/compose.yaml` on the server and run
`docker compose up -d` there. The repo's copy is the source of truth; keep the
two identical.

### Rolling back

In the server's `compose.yaml`, replace `latest` with the full sha of an
earlier commit (every push has its own tag), then `docker compose up -d`.
Put `latest` back once `main` is fixed.

### Working on the server

- Access is SSH with a password, which the owner types. An agent must not
  enter that password or the `sudo` password; ask the owner to open a shared
  connection (`ssh -M -S ~/.ssh/nas.sock -o ControlPersist=8h -fN <user>@<nas>`)
  and run commands over it with `ssh -S ~/.ssh/nas.sock <user>@<nas> '…'`.
  Anything needing `sudo` is the owner's to run.
- The login user is in the `docker` group, so Docker needs no `sudo`.
- That user has no home directory and one cannot be created. Docker's CLI
  wants one, so start every session with
  `export DOCKER_CONFIG=/tmp/docker-cli HOME=/tmp/docker-cli`.
  The "Could not chdir to home directory" line printed at login is harmless.
- `rsync` over SSH is restricted on UGOS. Copy files with a tar stream:
  `tar -cf - <files> | ssh … 'tar -xf - -C <dir>'`.
- The NAS runs other compose projects from sibling folders under
  `/volume1/docker` (media server, VPN). They are not part of this project:
  never stop, restart, update or prune them, and never run host-wide cleanup
  such as `docker system prune`.

### Things that must stay true

- **One live bot.** Two instances with the same Discord token both answer
  every message. Before starting the bot anywhere else with the live `.env`,
  stop the one on the server.
- **Moving to a new server:** stop the old bot first, copy `.env` and
  `wiki/`, drop in `deploy/compose.yaml`, `docker compose up -d`.

## Code map

```
app/
  main.py            entry point: logging, startup checks, clean shutdown
  discord_bot.py     Discord client, mention handling, status line, replies
  reply_files.py     long code blocks to attachments, message splitting
  discord_context.py channel-history window + image/YouTube helpers
  agent.py           the model client, agent loop, retries, system prompt
  config.py          the settings, read from the environment
  wiki.py            the wiki: pages, prompt index, read/search/write tools
  search.py          web/image search over pooled Brave + Tavily keys
  firecrawl.py       Firecrawl requests over pooled keys
  tools/             registry, web (search, scrape, map, crawl), clock, delegate
wiki/                the bot's wiki. Only home.md (the stock system prompt) is
                     committed; the bot writes the other pages at runtime
.env.example         every setting, with its default
```

## How it works

- **Trigger**: an @mention, or a reply to one of the bot's messages. Each one is
  a fresh turn: context comes from live channel history, up to
  `CONTEXT_MESSAGE_COUNT` messages, or the whole time window in a busy channel.
  Images on the message or the one it replies to are sent to the model.
- **Agent loop** (`agent.py`): streams a completion, runs the tool calls it asks
  for, appends the results, repeats until the model answers. On the last allowed
  round the tools are removed so it must. Read-only tools asked for together run
  in parallel; wiki writes run alone, in order. A `-#` status line in Discord
  shows what it is doing.
- **Repair**: sloppy tool arguments are converted or ignored with a note rather
  than failing; repeated identical reads are answered from the earlier result;
  old tool results are cleared once they fill too much context; a reply that hits
  the output cap is dropped and asked for once more with reasoning off.
- **Errors**: network errors, timeouts, rate limits and 5xx are retried on the
  same model; anything else is reported in the channel, cut before any link so
  account details don't leak. There is no fallback model.
- **Tools**: `web_search`, `image_search`, `web_scrape`, `web_map`, `web_crawl`,
  `delegate` (a helper that reads pages in its own context and returns a short
  answer), `fetch_user_messages`, `fetch_channel_history`, `read_attachment`,
  `current_time` and the wiki tools. Search pools Brave and Tavily keys, moving to the next when one
  runs out; without any, `web_search` uses Firecrawl. The bot has no shell or
  file access.
- **Files**: in a reply too long for one message, code blocks over 1,000
  characters are sent as attachments, built in memory and never saved on the
  server. This needs the Attach Files permission; without it the code is sent as
  text. `read_attachment` reads text files up to 200 KB back from the channel.
- **Wiki** (`wiki/`): markdown pages with a one-line summary.
  `home.md` is the system prompt; the other pages appear in it as an index, and
  the model reads, searches and rewrites them itself. It cannot write `home`,
  since anyone in a channel could ask it to. Edit any page with a text editor;
  changes apply to the next message.
