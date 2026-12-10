# abliteratedllmbot

A Telegram bot that talks to a **local, uncensored (abliterated) LLM served by
[Ollama](https://ollama.com)**. It long-polls Telegram, streams answers **live**
into a single edited message, shows the model's reasoning separately, and renders
rich Markdown (the [pantherabot](https://github.com/format37/pantherabot) way).

> ⚠️ **This fronts an uncensored model.** Keep `allowed_user_ids` restricted to
> people you trust. The default is a single owner. Do not expose it publicly.

## Features

- **Polling** (no webhook, no public URL needed).
- **Streaming** — answer appears token-by-token in one live-edited message,
  throttled and rolled over near Telegram's 4096-char limit.
- **Reasoning shown separately** — inline `<think>…</think>` is split out into its
  own message; capability-gated and suppressed when empty.
- **Multi-turn memory** per chat, `/reset` to clear, configurable cap.
- **Model switching** — `/model` opens a paged picker over the models Ollama has;
  picking one unloads the old model and warms the new one.
- **Rich formatting** — `sendRichMessage` (32768 chars) via an optional local Bot
  API server, degrading to MarkdownV2 → `.txt` → plain.
- **Images** — text-only models reply with a note (optional vision-model fallback).
- **Group chats** — answers only when asked: a message starting with `/.`, or a
  reply to one of the bot's messages; the answer replies to the request. It reads
  the rest of the conversation, other bots included, as context.
- **Uncensored-model hardening** — strips leaked chat-template tokens
  (`<|im_start|>`, `<|endoftext|>`, …) that this class of GGUF emits.

See **[SPEC.md](./SPEC.md)** for the full design and **[PLAN.md](./PLAN.md)** for
the implementation milestones.

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) running locally with a model pulled, e.g.:
  ```bash
  ollama pull qwen3.6-abliterated:35b-a3b
  ```
- A Telegram bot token from [@BotFather](https://t.me/BotFather).
- (Optional) the local Bot API server for true rich messages.

## Quick start

Both paths need the same two local files, neither of which is committed:

```bash
cp config.example.yaml config.yaml      # then set telegram.allowed_user_ids
cp .env.example .env                     # then set TELEGRAM_BOT_TOKEN
```

Your Telegram user ID goes in `config.yaml → telegram.allowed_user_ids`
(get it from [@userinfobot](https://t.me/userinfobot)). Ollama must already be
running on the host with your model pulled.

### Docker Compose (recommended)

```bash
docker compose up --build -d      # build + run in the background
docker compose logs -f            # follow; expect "Ollama reachable"
docker compose down               # stop
```

That's it — no Python toolchain, no venv. `restart: unless-stopped` brings the
bot back after a reboot, and logs are capped at 3×10 MB.

`config.yaml` and `.env` are bind-mounted, never baked into the image, so
editing them and running `docker compose restart` is enough to pick up changes
(a code change still needs `--build`).

**Reaching Ollama from inside the container.** `config.yaml` ships with
`ollama.host: http://localhost:11434`, and inside a container `localhost` is the
*container itself* — so that address would fail. Compose therefore sets
`OLLAMA__HOST=http://host.docker.internal:11434` for you (env overrides yaml, and
only that one key), which is mapped to the host via `extra_hosts`. You don't have
to change `config.yaml`, and it keeps working for a bare-metal run.

If Ollama is itself a container on a shared Docker network, point the bot at it
by service name instead — set this in `.env` and Compose will use it:

```bash
OLLAMA__HOST=http://ollama:11434
```

Ollama must be listening on more than loopback for the host mapping to work
(`OLLAMA_HOST=0.0.0.0`); check with `curl http://localhost:11434/api/version`.

**File ownership.** The container runs as `1000:1000` rather than root, so
anything it writes into the bind-mounted `./data` (i.e. `history.db`, once
`memory.persist` is on) stays owned by your host user — otherwise Docker creates
those files as `root` and a later bare-metal run can't write them. `1000` is the
first user on most Linux hosts; if `id -u` prints something else, tell Compose
once:

```bash
echo "UID=$(id -u)" >> .env && echo "GID=$(id -g)" >> .env
```

(Docker Desktop on macOS/Windows maps ownership itself and ignores this.) If you
already have a root-owned `data/` from an earlier run, reset it without sudo via
`docker run --rm -v ./data:/d alpine chown -R $(id -u):$(id -g) /d`.

### Local Python

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt         # or: pip install -e .

python -m abliteratedllmbot              # uses ./config.yaml
```

## Commands

The bot works without this, but registering the commands with
[@BotFather](https://t.me/BotFather) gives you the `/` autocomplete menu in
Telegram. Send BotFather `/setcommands`, pick the bot, and paste:

```
start - who am I and which model is backing me
help - list the available commands
reset - clear this chat's memory
interrupt - stop the answer being generated
prompt - show or set this chat's system prompt
stats - last generation's tokens/sec
think - toggle showing the model's reasoning
model - pick the model this chat talks to
status - which models Ollama has loaded
load - warm the model into memory
unload - free the model from memory
```

(BotFather's format: no leading slash, one `command - description` per line.)

### `/prompt`

`/prompt you are a helpful assistant` replaces the system prompt for this chat;
everything after the command is taken verbatim, so a multi-line prompt keeps its
line breaks. `/prompt` alone shows the prompt in use (default or custom), and
`/prompt reset` returns to `system_prompt` from the config. The chat's memory is
kept when the prompt changes — `/reset` if the old turns shouldn't carry over.
Like `/model`, the choice is **per chat** and in memory: a restart returns every
chat to the configured prompt.

### `/model`

Opens an inline picker over the models Ollama actually has (`/api/tags`), minus
the ones that can't chat — an embedding model like `nomic-embed-text` would only
ever fail, so it is never offered. One full model name per button,
`commands.models_per_page` (default 5) per page, with `◀ 2/3 ▶` navigation once
there is more than one page; the picker opens on the page holding your current
model, marked `✅`.

Picking a model **unloads the old one, warms the new one, and only then switches**
— with `keep_alive: -1m` (never auto-unload) two 30B models would otherwise share
your VRAM. Expect the cold load to take a couple of minutes. If the new model
fails to load, the old one stays active. The choice is **per chat** and lives in
memory: a restart returns every chat to `ollama.model` from the config.

Five of those are **conditional**: `/stats` is registered only when
`commands.enable_stats` is set, `/model` only when `commands.allow_model_switch`
is, and `/status` `/load` `/unload` only when `commands.enable_model_admin` is.
All default to true. (`/start` `/help` `/reset` `/interrupt` `/prompt` `/think` are always registered.)
If you turn any off, drop those lines — BotFather cannot see your `config.yaml`,
so a disabled command would still sit in the menu and silently do nothing.

The menu is global to the bot, but access is not: a user outside
`telegram.allowed_user_ids` sees the commands and gets `⛔ You are not authorized`
for every one of them (in private chat; in a group they are ignored silently).

## Group chats

Add the bot to a group and it stays quiet. It answers only:

- a message that **starts with `/.`**: `/. what is a monad?` (the prefix is
  stripped before the model sees it), or
- a **reply to one of its own messages**, which continues the conversation.

Only `telegram.allowed_user_ids` can ask. Other members get no reply and no "not
authorized" notice.

It **reads** the rest of the group, though: other members' messages and other
bots' too. When you ask, the model sees what was said since its last answer in that
group (the latest `groups.context_messages`, 50 by default), with each sender's
name, so you can ask "what did they decide?". Media shows up as a tag such as
`[photo]`; the model never sees the file itself. Other bots are context only: the
bot never answers a bot, even one that uses `/.` or replies to it. Each answer
replies to the message that asked for it. The group has its own memory, separate
from your private chat. Commands such as `/reset` and `/interrupt` work there too,
for allowed users. In private chat nothing changes: every message is answered, and
a leading `/.` is simply dropped.

**Turn off privacy mode first.** By default Telegram hides most group messages
from bots. A bot in privacy mode receives commands and replies to its messages, but
not `/.` (a command name needs letters, so `/.` is not a command to Telegram).
Send [@BotFather](https://t.me/BotFather) `/setprivacy`, pick the bot, choose
**Disable**, then **remove the bot from the group and add it back**, because the
change only applies when it joins. Making the bot a group admin works too. If
privacy mode is still on, the bot logs a warning at startup.

**To read other bots, turn on Bot-to-Bot Communication Mode** for this bot in
@BotFather as well. Telegram never delivers bots' messages to a bot without it.
It is a separate switch from Secretary Mode (Telegram Business), and Telegram has
no API that reports it, so the bot cannot check it for you.

Settings live under `groups:` (`enabled`, `prefix`, `context_messages`) in
`config.yaml`.

## Configuration

All non-secret settings live in `config.yaml` (**gitignored**); the annotated
canonical schema is [`config.example.yaml`](./config.example.yaml). The only
secret, `TELEGRAM_BOT_TOKEN`, lives in `.env`. Any nested key can be overridden by
an env var using the `__` delimiter, e.g. `OLLAMA__MODEL=qwen3.5:27b`.

Rich messages are **on by default and need no extra infrastructure**: the
official `api.telegram.org` implements `sendRichMessage` (Bot API 10.1), so
headings, tables and **native LaTeX** (`$$…$$`) render out of the box. This is
what makes a maths answer show as typeset formulas instead of raw `$$` markup.

`telegram.base_url` (e.g. `http://localhost:8081/bot`) is therefore optional —
point it at a local Bot API server only if you want its *other* benefits, chiefly
the 2 GB file-download limit instead of the official API's 20 MB. Formatting does
not depend on it, nor on polling vs webhook. Set
`formatting.rich_requires_base_url: true` to gate rich on a base_url anyway.

## Deployment

- **Docker Compose** — see [Quick start](#docker-compose-recommended) above;
  `restart: unless-stopped` already survives reboots, so there's nothing else to
  install.
- **systemd** (bare metal) — edit the paths in
  [`deploy/abliteratedllmbot.service`](./deploy/abliteratedllmbot.service), then:
  ```bash
  sudo cp deploy/abliteratedllmbot.service /etc/systemd/system/
  sudo systemctl daemon-reload && sudo systemctl enable --now abliteratedllmbot
  ```

## Development

```bash
pip install -e '.[dev]'
pytest -q                    # pure-logic tests (no bot / no Ollama)
pytest -q -m ollama          # integration tests against a live Ollama (opt-in)
```

Build order and Definitions of Done are in [PLAN.md](./PLAN.md). Start with
Milestone 1a (`tests/test_reasoning.py`) — it's pure and already green.

## License

MIT — see [LICENSE](./LICENSE).
