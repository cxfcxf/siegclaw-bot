# SiegClaw

Self-hosted agentic assistant. **One Python process, two surfaces**: a
single-user **web UI** (vanilla HTML/CSS/JS over FastAPI + SSE) and a
multi-user **Discord bot** (DMs, @mentions, replies) — the Discord client
connects on startup iff `DISCORD_BOT_TOKEN` is set. Both surfaces share the
same agent core: a streaming tool-call loop against any OpenAI-compatible
endpoint, with web/file tools, MCP servers, and an
**LLM-Wiki** — the model's entire durable knowledge (system prompt, memory,
lessons) as markdown pages it reads and rewrites itself.

## Quick start

Docker — single container, web UI on <http://localhost:8800>:

```bash
docker compose up --build -d
```

Then open the web UI, go to **Settings → Providers**, paste an OpenRouter API key
(or point the base URL at another endpoint) and save — there is no config file to edit. Add the Discord bot token under
**Settings → Discord** and restart if you want the bot.

*OrbStack note: if a build fails on DNS, add `--build-arg HTTP_PROXY=""`.*

Local — web UI only (plus the bot if the token is set), on <http://localhost:8080>:

```bash
pip install -e .
python -m uvicorn app.main:app --port 8080
```

Configuration is entered in the UI and stored in `data/settings.db`; see
*Settings*.

Models come from one OpenAI-compatible endpoint: `LLM_BASE_URL` plus an
optional `LLM_API_KEY`. The default is OpenRouter (`https://openrouter.ai/api/v1`),
which reaches every model with one key, but OpenAI or a local server such as
llama.cpp (`http://host:port/v1`, no key) works the same way. The default model
is `anthropic/claude-haiku-5.5` at `high` effort; change it under
**Settings → Models**, where the field suggests the endpoint's models as you
type. `MODEL_FILTER` (e.g. `anthropic/, openai/gpt-6`) narrows every picker to
matching ids — OpenRouter lists hundreds. If the endpoint doesn't list models,
type a model id — the model fields are free-text comboboxes.

The OpenRouter-specific request fields below are sent only when the base URL is
OpenRouter; any other endpoint gets OpenAI's standard `reasoning_effort`.
OpenRouter requests carry the conversation id as `session_id`, so each
conversation sticks to one upstream host and keeps its prompt cache warm.
Claude models only cache on request, so `anthropic/*` models also get a
top-level `cache_control`; other models cache automatically. To force particular hosts
(say, Google Vertex for Claude), list them in `OPENROUTER_PROVIDERS`, e.g.
`google-vertex/global`; requests then never route elsewhere.

Images (web attachments and Discord) are sent as base64 `image_url` blocks in
user messages, so any vision-capable model reads them.

The per-vendor DeepSeek, OpenAI, llama.cpp and Xiaomi MiMo settings have been
replaced by the single endpoint; any `DEEPSEEK_*`, `OPENAI_*`,
`OPENROUTER_API_KEY`/`OPENROUTER_BASE_URL`, `LLAMACPP_BASE_URL`, `THINK_KWARG`,
`PROVIDER_LIVENESS_*`, `XIAOMI_API_KEY`, `DEFAULT_PROVIDER` or
`FALLBACK_*` or `SEND_FALLBACK_*` left in an old `.env` or database is simply ignored — no
setting matches them. Conversations stored under an old provider resolve to the
default model on their next turn.

If you are coming from a `.env`-based install, see *Settings* for the one-time
import that carries your keys and tuning across.

## Deploying

The live bot runs on a home NAS (UGREEN DXP2800, x86_64, Debian-based UGOS)
as one container. The development checkout — where code is edited and pushed
from — is a separate machine and does not run the live bot. This section is
the whole procedure; follow it rather than improvising a different one.

### How the pieces fit

| Piece | Where | Role |
|---|---|---|
| Source | this repo, branch `main` | The only place code changes are made |
| Image build | `.github/workflows/publish-image.yml` | On every push to `main`, builds for `linux/amd64` and publishes `ghcr.io/cxfcxf/siegclaw-bot:latest` plus a tag per full commit sha. The package is public, so pulling needs no login |
| Server definition | [`deploy/compose.yaml`](deploy/compose.yaml) | The compose file the server runs: the bot from the published image, nothing else |
| Server folder | `/volume1/docker/siegclaw-bot` (the NAS's SSD) | Holds a copy of that `compose.yaml` and the four state folders. No source code, no git |
| State | `data/`, `wiki/`, `wiki-public/`, `workspace/` in the server folder | SQLite databases (chats, settings and API keys), search call counts, uploads, the wikis. The image holds only code, so replacing it never touches state |

The root `docker-compose.yml` is for development only: it builds from the
checkout (`docker compose up --build -d`). The server never uses it.

### Shipping a code change

1. Commit and push to `main`.
2. Wait for the **Publish image** workflow to succeed (about a minute):
   `gh run watch`, or the repo's Actions tab. Pushes that only touch markdown
   or `deploy/` are skipped on purpose — there is nothing new to deploy.
3. Update the container on the server. Either press update on the
   `siegclaw-bot` container in the UGOS Docker app, or in a shell there:

   ```bash
   cd /volume1/docker/siegclaw-bot
   docker compose pull && docker compose up -d
   ```

4. Confirm: the web UI's status page has a **Version** row (also `version` in
   `GET /api/status`) showing the short sha of the commit that is running. It
   should equal `git rev-parse --short HEAD`. Check on the same page that
   Discord shows connected and the provider is serving.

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
- Keep `data/` on the local SSD volume. SQLite's locking is unreliable on
  network shares.

### Things that must stay true

- **One live bot.** Two instances with the same Discord token both answer
  every message. Before starting the bot anywhere else with the live
  `data/`, stop the one on the server.
- **Configuration is in `data/settings.db`,** edited in the web UI. There is
  no `.env` on the server and none should be added.
- **Moving to a new server:** stop the old bot first, copy the four state
  folders, drop in `deploy/compose.yaml`, `docker compose up -d`. SQLite files
  must be copied while the bot is stopped.

## Code map

```
app/
  main.py            FastAPI: /api/* + SSE chat + static UI; starts the Discord bot
  agent.py           the shared agent loop (every surface) + run_turn's storage wrapper; wiki-based system prompt
  config.py          paths, the endpoint, model catalog + default resolution
  settings.py        the settings registry + live store (stored > env > default)
  providers.py       OpenAI-compatible (async) client factory
  discord_bot.py     Discord client + on_message; DM slash commands; channel turns wrap the shared loop
  discord_context.py Discord history window + image/YouTube helpers
  scheduler.py       cron job runner (headless agent turn → Discord delivery)
  cronutil.py        cron-expression parsing / next-run (in HARNESS_TZ)
  wiki.py            the LLM-Wiki: two spaces (private + Discord-channel public),
                     page storage, prompt index, read/search/write tools
  research.py        deep_research tool: background cited-report runs
  search.py          web/image search over pooled Brave + Tavily keys (failover, cache, quota counts)
  docs.py            document attachments: PDF/text extraction for chat uploads
  storage.py         SQLite conversations (web UI + Discord DMs share one pool)
  mcp_client.py      connects mcp.json servers (stdio or HTTP)
  tools/             registry, builtin (fs/bash), web (search + Firecrawl scrape/map/crawl), clock, delegate (sub-agent)
web/                 vanilla HTML/CSS/JS frontend
wiki/                the LLM-Wiki (private space). Only home.md (the stock system prompt)
                     is committed; every other page is personal runtime data the model
                     writes for its owner (gitignored)
wiki-public/         the Discord-channel wiki (public space) — a separate corpus channel
                     mentions read and write. Same committed/gitignored split
mcp.json             MCP server definitions
data/                SQLite DBs + uploads (runtime, gitignored; media lives in
                     uploads/<conversation-id>/ — see Voice & audio).
                     settings.db holds the configuration, including every API
                     key and the Discord token — back it up
```

## How it works

### Agent core

- **One loop for every surface**: `agent.py:agent_loop` streams a completion,
  runs the tool calls it asks for, appends the results and repeats until the
  model answers without tools (on the last allowed step the tools are removed so
  it must answer). `run_turn` wraps it with storage for the web UI, Discord DMs,
  cron jobs and deep research; `discord_bot.py:run_discord_turn` wraps it for
  channel mentions, which store nothing.
- **Parallel tool calls**: read-only tools (`agent.READ_ONLY_TOOLS` — search,
  scrape, map, crawl, wiki reads, `delegate`, …) asked for in the same step run
  concurrently; anything that changes state (shell, wiki writes, jobs,
  MCP) runs alone, in order. Each result reaches the UI the moment its tool
  finishes, while the conversation records them in the order the model asked. A
  read-only call repeated with identical arguments in one turn is answered with
  a pointer to the earlier result instead of running again, unless that result
  failed or has since been cleared from context. `current_time` always runs.
- **Sloppy tool arguments are repaired** (`app/tools/registry.py`): numbers and
  booleans sent as strings are converted, empty optional arguments fall back to
  their defaults, and arguments a tool doesn't have are ignored with a note to
  the model. Tools that change something (`strict=True`: shell, file and wiki
  writes, jobs) refuse unknown arguments instead. MCP arguments pass untouched.
- **Thinking is kept within a turn**: the model gets its own reasoning back
  between tool calls, in the form the server sent it (`reasoning_content`, or
  OpenRouter's `reasoning_details`), and not once the turn is over.
- **Old tool results are cleared**: before each model call, once the tool
  results still in context pass `CONTEXT_CLEAR_TRIGGER` characters (or about a
  quarter of the model's context, if that is less), all but the newest
  `CONTEXT_KEEP_TOOL_RESULTS` are replaced by a one-line stub (the stored chat
  keeps them). Short results, and all results of the latest step, stay. The clearing point only ever moves forward, in jumps, so
  the prompt cache survives between jumps.
- **Sub-agents**: the `delegate` tool hands a self-contained reading task to a
  helper running the same loop with only web + clock tools, on the default
  model and effort (`SUBAGENT_MAX_ITERATIONS` caps its rounds). Only its short,
  sourced answer returns, so a dozen scraped pages cost the caller a few
  paragraphs. Offered on every surface, deep research included.
- **Cache-friendly system prompt**: the prefix (wiki home page + day-frozen
  date + wiki index) is byte-identical across turns so the provider's prompt
  cache never invalidates. Anything fresher comes from tools (`current_time`,
  `read_wiki_page`, `search_wiki`); only an actual wiki edit busts the cache —
  the price of learning, paid once per edit.
- **Thinking is provider-aware**: OpenRouter via its unified
  `reasoning: {enabled, effort}`, anything else via `reasoning_effort`. The
  levels offered are the model's own when `/models` lists them
  (`reasoning.supported_efforts`, as OpenRouter and Basalt do), else low /
  medium / high; an effort the model lacks is sent as the nearest it has. On tool-call turns the streamed
  `reasoning_details` are replayed so Claude keeps its signed thinking blocks.
  Reasoning is read back from whichever
  field the provider emits (`reasoning_content` / `reasoning` /
  `reasoning_details`) and shown in the collapsible process trace.

### Models & retries

- Every **new** conversation (web, DM, channel) starts on `DEFAULT_MODEL`
  (+ `DEFAULT_EFFORT`).
- A conversation's stored model is **provenance, not preference**: every turn
  — new or resumed, web or DM — starts on the freshly resolved default, and
  each reply is tagged with the model that produced it (the web UI's
  `▸ MODEL · provider/model` label). An explicit pick (web picker or
  `/model`) overrides for that session.
- **No fallback model**: a model that fails shows the API's error. Network
  errors, timeouts, rate limits and 5xx are retried on the *same* model
  (`agent.py:with_retries`, `SEND_RETRIES` times, waiting `SEND_RETRY_DELAY` ×
  attempt); a 4xx such as a bad key or unknown model is shown at once. The
  OpenAI SDK's own retries are off so the two don't multiply.
- A conversation stored under a retired provider moves to the default model
  on its next turn (`agent.py:resolve_for_turn`).

### Settings

**There is no `.env` file.** Configuration lives in `data/settings.db` and is
edited in the web UI (sidebar → Settings), applied from the next read. Each
setting is declared once in `app/settings.py` — type, default, bounds, category,
and whether it is a secret — and the UI form is generated from that, so adding a
setting there makes it appear in the UI with no frontend change.

Values resolve **stored > default**. *Reset* on a field drops the stored value
and the built-in default takes over — the escape hatch when a value set through
the UI turns out to be wrong. Only fields you actually change are submitted, so
saving one setting never silently pins its neighbours. A field marked *needs
restart* (currently only the Discord bot token) is stored immediately but picked
up when the app next starts.

API keys are **write-only**: they are never sent to the browser, so the UI shows
only whether one is set. Leaving a key field blank keeps the stored key; *Reset*
clears it. **Test connection** probes each provider's `/models` with the saved
credentials before you commit to them. Changing a key or base URL clears the
cached model catalog, which would otherwise keep serving the old key's catalog
for up to a day.

**Paths are the one exception** and the only thing still read from the process
environment: `DATA_DIR`, `WORKSPACE_DIR`, `WIKI_DIR`, `WIKI_PUBLIC_DIR` and
`MCP_CONFIG_PATH`. The settings database lives inside `DATA_DIR`, so a path
cannot be read from the database that a path locates. Set them through compose's
`environment:` block if the defaults don't suit; otherwise nothing needs setting.

**Upgrading from `.env`**: on the first start against a database that has never
been migrated, every setting present in the process environment is imported into
the store, once, and the environment is ignored from then on. So the upgrade is:
start once with the old `.env` still in place, confirm the log line naming what
was imported, then delete `.env` and drop `env_file` from `docker-compose.yml`.
A value identical to its built-in default is skipped rather than stored as a
redundant override, and one that no longer validates is logged and skipped
rather than blocking startup.

**Backups matter more now.** `data/settings.db` holds the only copy of the
Discord bot token and every API key. It is gitignored and bind-mounted from
`./data`; losing it means re-entering those secrets by hand.

In code, read settings through the live object — never copy one into a module
constant, or it stops tracking changes:

```python
from .config import settings
timeout = settings.BASH_TIMEOUT   # re-read every time
```

### Context windows

The context meter needs each model's maximum context. Most providers report it
on `/models` as `context_length` (or `context_window` / nested `meta`), and
`config._context_of` reads whichever shape turns up (llama.cpp's
`meta.n_ctx_train` included). For a non-OpenRouter endpoint the probe also asks
the server root's `/props` (llama.cpp, per model in router mode) for the `n_ctx`
it is actually running with, which wins over the training context. A model whose
catalog entry omits it simply shows no meter.

### Discord

- Responds to DMs, @mentions, and replies to its own messages. Channel context
  is built from **live Discord history** (hybrid time/count window — Discord is
  the source of truth, not SQLite); people are referred to by display name.
  Extra channel tools: `fetch_user_messages`, `fetch_channel_history`.
- Posts live `-#` tool-status lines, chunks replies over the 2000-char limit,
  reads image attachments, understands pasted YouTube links. Replies
  quote-reply in channels but send plain messages in DMs (1-on-1, no need).
  Optional **DM streaming** (`DISCORD_STREAM_DMS=true`, off by default): the
  reply is sent early and edited in place as tokens arrive (~1 edit/s — the
  most Discord's API allows); off, the reply lands as one complete message.
- **Voice messages in DMs** are transcribed locally and answered as normal
  text replies — see *Voice & audio*.
- **DM slash commands** (hidden from channel autocomplete): `/new`, `/resume`,
  `/model`, `/rename`, and `/research` — all argument-free. `/resume` opens a dropdown of
  conversations (with a group filter first when groups exist), `/model` a
  provider dropdown then that provider's models (◀ ▶ paged past Discord's
  25-option cap), and `/rename` pops a native **modal form** to rename the
  active chat and set its group. `/model` right after `/new` works: it creates
  the pending conversation and sets its model.
  `/new` and `/resume` confirmations are posted non-ephemerally so session
  boundaries stay visible in DM history. DMs and the web UI share one
  conversation pool (`/resume` works across surfaces). Channel @mentions are
  stateless and always use the default model.
- The shell/file tools are **withheld from Discord** (multi-user) unless
  `DISCORD_ENABLE_SHELL=true`.
- **DMs are owner-only.** A DM is the owner surface — it carries the private
  wiki read-write, and `/resume` can open any stored conversation including the
  web UI's. Discord has no owner-only-DM setting (anyone sharing a server with
  the bot can message it), so the bot enforces it: non-owner DMs are ignored
  silently, and the DM slash commands reject non-owners. The owner is the
  Discord application owner, or `DISCORD_OWNER_ID` if set; if neither resolves
  it fails closed. **Channel @mentions stay open to everyone** — they run on the
  public wiki (see below).

### LLM-Wiki (memory + system prompt + skills, unified)

Everything the assistant durably knows is a directory of markdown pages
(`wiki/`, one file per page with a one-line `summary` in frontmatter) that
**the model curates itself** — no extraction pipeline, no vector store, no
side containers. The model is the memory system:

- **`home.md` is the system prompt** (the old soul.md): identity, principles,
  and the standing instruction to read the wiki before answering and write
  back what it learns.
- **Every other page** appears in every system prompt as an index line
  (name + summary). The model calls `read_wiki_page` when a summary is
  relevant, `search_wiki` (keyword search) when unsure which page, and
  `write_wiki_page` to save durable facts, corrections, and procedures that
  worked. A write replaces the whole page, so it's told to read-then-fold-in.
- Pages are plain files: browse/edit/delete them in the **wiki** tab in the
  sidebar, or with any editor (`wiki/` is a directory mount — edits apply on
  the next turn, no restart).
- **Only `home.md` is committed** — it's the stock system prompt a fresh
  install starts from (created automatically if missing). Everything else in
  `wiki/` is personal: pages the model accumulates about *its* owner. Those
  are gitignored, like `data/`.

#### Two spaces: private vs. Discord channel

The wiki is split into two **independent** corpora, each with its own `home`
page, index, and pages. Nothing merges them, and no code path resolves one
space's name into the other's directory:

| space | directory | who sees it | access |
| --- | --- | --- | --- |
| `private` | `WIKI_DIR` (`./wiki`) | web UI, Discord **DMs**, research runs, cron jobs | read + write (read-only for cron/research) |
| `public` | `WIKI_PUBLIC_DIR` (`./wiki-public`) | Discord **channel** mentions | read + write |

This is the privacy boundary. A channel turn's system prompt is built from the
*public* home page and *public* index, and its `read_wiki_page` / `search_wiki`
/ `write_wiki_page` tools are bound to the public directory when the registry
is constructed — so a channel user cannot read, search, or even learn the
*names* of the owner's private pages. There is no page name they could ask for
that reaches them; it's structural, not a prompt instruction. Conversely the
owner's surfaces never read the public space, so channel-authored text can't
walk into an owner prompt.

The channel writes its own space freely (that's how it remembers the server),
with one exception: **`home` is not writable from a channel**, since it *is*
the system prompt — the persona and its rules stay owner-only.

The **web UI is the only place that sees both**: the wiki tab has 🔒 Private /
\# Discord channel tabs, so you curate the channel's wiki yourself. (The API
takes `?space=private|public`, defaulting to private.)

### Scheduled jobs

Defined in the web UI (**cron** button) — name + prompt + 5-field cron
(evaluated in `HARNESS_TZ`) + Discord destination (channel or DM) — **or
conversationally**: the agent has `schedule_job` / `list_scheduled_jobs` /
`cancel_scheduled_job` tools, so "remind me tomorrow at 9am…" or "every
morning send me AI news" works from any **owner** surface — the web UI and
DMs. Channel mentions don't get the job tools: a job runs against the
private wiki and can be pointed at any channel, so `schedule_job` in a
channel would be a way around the wiki boundary ("run this prompt in a
minute, deliver here"), `list_scheduled_jobs` would print every job's
prompt, and `cancel_scheduled_job` would let anyone delete yours. Restoring
them to channels means recording the creator's space on the job and running
it there. Recurring jobs use cron;
one-time jobs use an `at` timestamp and disarm after running. Each run is a
headless agent turn (default model, research tools, no shell) posted to the
target — a DM to the bot owner by default. Enable/disable/edit/delete/Run-now
in the dialog; jobs persist in SQLite and share the bot's process.

Every run is also **saved as a resumable conversation** — titled
`<date time> — <job>`, grouped under a
collapsible `Cron: <job>` sidebar folder, full tool trail included — so you
can open it and ask follow-up questions about the result. DM-targeted jobs
additionally switch the recipient's **active DM session** to the new run:
just replying in the DM asks follow-ups against the briefing (`/resume`
switches back). Each job keeps its newest `CRON_KEEP_RUNS` runs (default 30;
older ones are auto-deleted — move a run out of its group to keep it).

### Deep research

Owner surfaces (web + DMs) have a `deep_research` tool. Arm research mode with
the **Deep Research** pill in the web composer, or `/research` in a Discord DM
(a toggle: run it again to switch back to normal chat) — the agent then asks a
couple of **scoping questions** about your request instead of answering it,
and once the scope is clear hands off to a **background run**: 6-10 search angles,
full-page scrapes of the best sources, cross-checking, then a structured
**cited report**. The run is its own conversation (sidebar group *Research*,
full tool trail) with a roomier tool budget (`RESEARCH_MAX_ITERATIONS`); when
it finishes — minutes later — the report is **delivered where it was asked
for**: a web-launched run posts a link back into the chat that asked; a
DM-launched run sends the full report to the owner's DM and switches the DM
session to it, so replying asks follow-ups (same convention as cron
briefings). Research mode auto-disarms once the run launches (and in DMs on
`/new` and `/resume` — session boundaries reset to normal chat; `/model`
doesn't); asking for
"deep research on …" in plain words also works without arming. Research runs
get read-only tools (web/wiki — no shell, no wiki writes).

### Document attachments

Drop a **PDF or text file** (md/csv/json/code/…) into the web composer
(drag-drop anywhere, attach button, or paste) or a **Discord DM** and ask
about it. Text is extracted once at upload (pypdf for PDFs; rejected upfront
if unreadable — e.g. scanned image PDFs) and cached in a sidecar next to the
stored file; each turn injects it into the prompt inside
`[Attached file: …]` markers, capped at `DOC_MAX_CHARS` per document (~400K
chars ≈ 100-150K tokens — sized for big-context models). The file itself
shows as a chip on the message (click to open) and lives in the
conversation's upload dir like any media.

### Tools & MCP

- **Builtin**: `read_file`, `write_file`, `edit_file`, `list_dir`, `bash`
  (workspace = `WORKSPACE_DIR`), `current_time`.
- **Wiki**: `read_wiki_page`, `search_wiki`, `write_wiki_page`, bound to one
  space per surface — private for the owner, public for Discord channels; see
  the LLM-Wiki section.
- **Scheduling**: `schedule_job`, `list_scheduled_jobs`, `cancel_scheduled_job`
  — owner surfaces only (they ride with the private wiki; see *Scheduled jobs*).
- **Web**: `web_search` and `image_search` run in-process (`app/search.py`)
  over the pooled `BRAVE_API_KEYS` and `TAVILY_API_KEYS` — tried in
  `SEARCH_PROVIDER_ORDER`, with a key sidelined on a 429/quota error and the
  next one used — so searching costs no Firecrawl credits; with no search key
  set, `web_search` falls back to Firecrawl's `/v2/search`. Identical queries
  are cached for `SEARCH_CACHE_TTL` seconds unless they look time-sensitive. `image_search` returns
  direct image URLs the model embeds in replies (Discord auto-embeds bare
  URLs; the web UI renders markdown images). `web_scrape`, `web_map` and
  `web_crawl` go to Firecrawl (`FIRECRAWL_API_URL`) — the cloud at
  `https://api.firecrawl.dev` with `FIRECRAWL_API_KEY`, or a self-hosted
  instance with no key. `FIRECRAWL_API_KEY` may list several keys
  (comma-separated): each is used until Firecrawl answers 402 (out of
  credits), then it is skipped until its billing period renews (read from
  `/v2/team/credit-usage`) and the next key takes over. The status page shows
  each key's remaining credits. `web_scrape` gives Firecrawl 60 s per page; there is
  no fallback scraper, so a page Firecrawl can't read is reported as failed.
- **MCP**: declare servers in `mcp.json`; tools are exposed as
  `mcp__<server>__<tool>`.

### Web UI

Streaming SSE chat, vanilla JS. **Theme switch** (system / light / dark,
top-right corner).

- **Replies run on the server** (`app/turns.py`), not in the browser's request:
  closing the tab, sleeping the computer or opening another chat doesn't stop
  one. Opening the chat again replays the running turn and follows it live;
  only the stop button, or deleting or rewinding the chat, ends it. Restarting
  the bot does cut off whatever is running. Cron and deep research runs go
  through the same path, so they can be watched and stopped the same way; a
  stopped cron run sends nothing.

- **Composer**: provider/model **chip** opening a popover (provider select +
  searchable model combobox, last choice remembered); **thinking toggle** +
  effort select; **attachments** — images (attach/paste/drag) and documents
  (see *Document attachments*); **mic** voice input (see *Voice & audio*);
  auto-expanding input with a fullscreen toggle; a **context meter** (used
  vs. the model's max context — see *Context windows*).
- **Responses**: collapsible **process trace** (reasoning + nested tool
  calls, live activity light, timers — with parallel tools the header counts
  down what's still running, e.g. "3 tools running · web_scrape ×3"); **per-response metrics** (wall time,
  thinking time, tok/s); **stop** mid-turn; the per-reply model tag; a hover
  toolbar with **copy / retry / edit-and-resend / read-aloud**.
- **Settings page**: the entire server configuration — the endpoint and its key,
  the default model and model filter, agent limits, timezone, Discord (token, context
  window), voice/document caps — generated from the server's spec and applied
  live (see *Settings*).
- **Sidebar**: history grouped Today / Yesterday / Previous 7 days / dates;
  a **⋮ menu** on each chat and group header (rename / move to group /
  delete — destructive actions behind an in-app confirm dialog). **Groups**
  are first-class and sync with Discord's `/rename` and `/resume` filter:
  they can exist empty, renaming onto an existing name merges, deleting a
  group returns its chats to the root list (nothing else deleted). Full-page
  **search** (title matches + FTS5 full-text over message bodies, highlighted
  snippets). Tabs for the **wiki** (browse/edit pages, `home` = the system
  prompt), **cron** (scheduled jobs), **settings**, and **status** (provider health,
  search-API quota, per-model reply counts, storage footprint,
  Discord/scheduler state).

### Voice & audio

- **In — local**: speech is transcribed by in-process **faster-whisper**
  (`STT_MODEL`, multilingual, no cloud). Two entry points: the web mic button
  (needs HTTPS or localhost) and Discord DM voice messages / audio
  attachments. A DM recording is kept and replays as a player above its
  transcript when the chat is opened in the web UI.
- **Out — on demand only**: nothing is synthesized automatically. The
  read-aloud button on a reply calls **edge-tts** (online, keyless) once —
  picking `TTS_VOICE` or `TTS_VOICE_ZH` by the reply's language, capped at
  `TTS_MAX_CHARS` — persists the mp3 on the message, and is play/pause from
  then on.
- **Storage**: all media (images, recordings, TTS clips) lives in
  `data/uploads/<conversation-id>/` — a chat owns its files, so deleting the
  chat deletes them.

## Configuration reference

All of these are edited in the web UI (sidebar → Settings) and stored in
`data/settings.db`. The table is a map of what exists, not a file to write —
only the path variables at the end are read from the environment.

| Variable | What it does |
| --- | --- |
| `LLM_BASE_URL` / `LLM_API_KEY` | The OpenAI-compatible endpoint (default OpenRouter); the key is optional |
| `OPENROUTER_PROVIDERS` | OpenRouter only: comma-separated upstream hosts to force (e.g. `google-vertex/global`) |
| `DEFAULT_MODEL` | Model for every new conversation (blank = first model in the endpoint's catalog) |
| `DEFAULT_EFFORT` | Default reasoning effort (`high`; the levels come from the endpoint when it lists them for the model) |
| `MODEL_FILTER` | Comma-separated substrings; only matching model ids are listed in the pickers (blank = all) |
| `PROVIDER_MODELS_CACHE_TTL` | Model catalog cache lifetime in seconds (default 86400) |
| `SEND_RETRIES` / `SEND_RETRY_DELAY` | Same-model retries on transient errors, and the base wait between them |
| `CONTEXT_CLEAR_TRIGGER` / `CONTEXT_KEEP_TOOL_RESULTS` | Clear older tool results once those in context exceed this many chars, keeping the newest N |
| `SUBAGENT_MAX_ITERATIONS` | Tool budget for one `delegate` task (the helper uses the default model and effort) |
| `DISCORD_BOT_TOKEN` | Run the Discord bot (blank for web UI only; needs a restart) |
| `DISCORD_ENABLE_SHELL` | Allow shell/file tools from Discord (default off) |
| `DISCORD_OWNER_ID` | User id allowed to DM the bot (default: the Discord application owner) |
| `DISCORD_STREAM_DMS` | Edit-in-place streaming for DM replies (default off) |
| `STT_MODEL` | faster-whisper model for the mic button + DM voice messages (tiny/base/small/medium, default base) |
| `TTS_VOICE` / `TTS_VOICE_ZH` / `TTS_MAX_CHARS` | edge-tts voices for the read-aloud button — default and Chinese, picked per reply by language — and clip length cap |
| `RESEARCH_MAX_ITERATIONS` | Tool-loop budget for one deep-research run (default 40) |
| `DOC_MAX_CHARS` | Per-document cap on extracted text injected into the prompt (default 400K) |
| `HARNESS_TZ` | IANA timezone for the frozen prompt date and cron |
| `CRON_KEEP_RUNS` | Newest cron-run conversations kept per job (default 30) |
| `WORKSPACE_DIR` † | Working directory for the bash/file tools |
| `WIKI_DIR` † | LLM-Wiki pages directory, private space (default `./wiki`) |
| `WIKI_PUBLIC_DIR` † | Discord-channel wiki directory, public space (default `./wiki-public`) |
| `DATA_DIR` † | SQLite DBs and uploads (default `./data`) |
| `MCP_CONFIG_PATH` † | MCP server definitions (default `./mcp.json`) |
| `FIRECRAWL_API_URL` | Firecrawl backend for scrape/map/crawl (`https://api.firecrawl.dev` or self-hosted) |
| `FIRECRAWL_API_KEY` | Firecrawl cloud API key(s), comma-separated, used in order until each runs out (secret; blank when self-hosted) |
| `BRAVE_API_KEYS`, `TAVILY_API_KEYS` | Search keys for `web_search` / `image_search` (secret; comma-separated to pool several) |
| `SEARCH_PROVIDER_ORDER` | Which search provider is tried first (default `brave,tavily`) |
| `BRAVE_MONTHLY_LIMIT` | Brave's monthly allowance, for the status page's remaining-quota row (0 = show the count only) |
| `SEARCH_CACHE_TTL` | Seconds an identical search is answered from memory (default 900; 0 disables) |

† Read from the process environment (compose's `environment:` block), not the
settings store — the store's database lives inside `DATA_DIR`.

## Notes

- The web UI is **single-user and local**; `bash`/file tools run arbitrary
  commands in `WORKSPACE_DIR`. Don't expose it to untrusted networks.
- Tool-calling reliability depends on the model — models trained for tool use work best.
