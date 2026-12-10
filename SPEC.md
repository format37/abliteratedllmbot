# abliteratedllmbot — Technical Specification

A Telegram bot that fronts a **local, uncensored (abliterated) LLM served by Ollama**. Long‑polling, single‑owner by default, streams answers live into one edited message, shows the model's reasoning separately, and renders rich Markdown the way [`pantherabot`](../pantherabot) does.

> This document **freezes the contracts** (config keys, the stream‑delta type, the concurrency policy, the formatting chain). It is the single source of truth the implementation session builds against. Where a fact was verified against the live machine it is marked **[V]** and detailed in [Appendix A](#appendix-a--verified-facts).

---

## 1. Goals & scope

| # | Requirement | Decision |
|---|---|---|
| 1 | Telegram mode | **Polling** (`getUpdates`); no webhook |
| 2 | Model | Local Ollama, configurable; default `qwen3.6-abliterated:35b-a3b` at `http://localhost:11434` |
| 3 | Access | Only `allowed_user_ids` (default `[106129214]`); others get **reply‑once** denial (silent in groups, §11) |
| 4 | Repo | Public git; **`.env` and `config.yaml` gitignored**; ship `*.example` templates |
| 5 | Streaming | **Edit one message live**, throttled; roll over near the 4096 limit |
| 6 | Memory | **Multi‑turn per chat**; `/reset` clears; configurable cap; oldest‑turn trimming |
| 7 | Images | Default **reject‑with‑note** (default model is text‑only); optional vision‑model fallback |
| 8 | Reasoning | **Show thinking in a collapsed (tap‑to‑expand) block above the answer**; capability‑gated; suppressed when empty |
| 9 | Typing | `typing` chat action during the cold‑load / pre‑first‑token gap |
| 10 | Formatting | pantherabot **rich** path: `sendRichMessage` → `.txt` → MarkdownV2 → plain |

**Non‑goals for v1:** inline queries, tool calling, SQLite persistence, audio/voice. All are v1.1 candidates (see [PLAN.md](./PLAN.md) Milestone 6). *(`/model` switching and group chats were v1 non‑goals; both shipped — see §11.)*

---

## 2. The abliterated model — what the design must absorb

Everything below was verified live (Ollama 0.20.5) and **drives non‑obvious design choices**:

- **[V] No structured thinking.** `POST /api/chat` with `think:true` on `qwen3.6-abliterated:35b-a3b` returns HTTP `{"error":"…does not support thinking"}` and **zero** stream lines. `think:true` must **never** be sent to a model whose `/api/show` capabilities lack `"thinking"`.
- **[V] Inline `<think>` blocks instead.** The abliterated model wraps replies in an inline `<think>…</think>` block inside `message.content` (often **empty**, e.g. `<think>\n\n</think>\n\nHi there!`). So "show thinking separately" is implemented by **parsing inline tags out of the content stream**, not by reading `message.thinking`.
- **[V] Special‑token leakage.** Even at `done_reason:"stop"` the GGUF can emit chat‑template tokens into visible content (e.g. `…OK<|endoftext|><|im_start|>…`). A **sanitizer** + sampler `stop` sequences are mandatory, not optional.
- **[V] Big context, slow cold start.** `context_length` = **262144**; first request cold‑loads the 35B MoE in **~156 s** (`load_duration ≈ 1.57e11 ns`). ⇒ `request_timeout` must be ≥ 600 s and `keep_alive` should hold the model warm.
- **[V] `done_reason`** is `"stop"` on natural end, `"length"` when `num_predict` is hit. `num_predict` caps **total** output (reasoning + answer).
- **[V] Structured thinking DOES work on capable models** (`gpt-oss`, `qwen3.5`, `qwen3.6:35b-a3b`) — so the client keeps a structured path for when a thinking‑capable model is configured.

Consequence: the reasoning feature has **three modes** (`reasoning.think_mode`): `auto` (structured if capable → else inline‑parse), `inline` (always parse tags), `off` (strip thinking entirely).

---

## 3. Architecture

```
                    Telegram (long polling, official API or local Bot API server)
                                   │  Update
                                   ▼
┌───────────────────────────── telegram_bot.py ─────────────────────────────┐
│  access_control decorator → per‑chat task registry (cancel‑and‑supersede)  │
│  handlers: /start /help /reset /stats /think, on_text, on_photo, on_error  │
│  TypingAction (cold‑load gap)                                              │
└───────┬──────────────────────────────────────────────┬────────────────────┘
        │ build messages                                │ Delta stream
        ▼                                               ▼
   history.py                                     streaming.py
   Message / InMemoryStore / trim_history          RenderDriver + MessageEditor
        │                                               │ finalize
        ▼                                               ▼
   ollama_client.py  ── Delta(kind,…) ──►         formatting.py
   AsyncClient wrapper, capability cache,          rich → .txt → MarkdownV2 → plain
   resolve_think, InlineThinkSplitter, sanitize    (pantherabot chain)
        │
        ▼
   Ollama /api/chat (stream), /api/show (capabilities)
```

**Module map** (flat package `abliteratedllmbot/`):

| Module | Responsibility | Milestone |
|---|---|---|
| `config.py` | Frozen `Settings` (pydantic‑settings, yaml+env). **Contract.** | 0 |
| `errors.py` | Typed exceptions + the `Delta` dataclass. **Contract.** | 0 |
| `reasoning.py` | `InlineThinkSplitter`, `sanitize_content` (pure, unit‑tested). | 1 |
| `ollama_client.py` | Capability cache, `resolve_think`, `chat_stream() → AsyncIterator[Delta]`. | 1 |
| `history.py` | `Message`, `InMemoryStore`, `trim_history`. | 2 |
| `streaming.py` | `MessageEditor`, `RenderDriver` (the live‑edit state machine). | 3 |
| `formatting.py` | Finalize chain incl. `sendRichMessage` POST. | 3 |
| `telegram_bot.py` | Handlers, access control, typing, task registry, error handler. | 4 |
| `__main__.py` | Load config → build `Application` → `run_polling`. | 4 |

---

## 4. FROZEN CONTRACT — the stream delta

The **Ollama client owns** capability gating, inline‑think splitting, and sanitisation, and yields exactly one type. The renderer consumes it and knows nothing about Ollama.

```python
# errors.py
from dataclasses import dataclass, field
from typing import Literal, Optional

@dataclass
class Delta:
    kind: Literal["thinking", "content", "done", "error"]
    text: str = ""                       # incremental text (thinking|content)
    done_reason: Optional[str] = None    # "stop" | "length" | ...  (kind="done")
    stats: dict = field(default_factory=dict)   # eval_count, *_duration (kind="done")
    error: Optional[str] = None          # human message (kind="error")
```

**Rules**
- Ordering: zero+ `thinking` deltas, then zero+ `content` deltas, then exactly one terminal delta (`done` **or** `error`).
- `thinking` deltas are emitted **only** when reasoning text actually exists (structured `message.thinking`, or a non‑empty inline `<think>` block). An empty `<think></think>` produces **no** thinking delta.
- **Pre‑stream** failures (Ollama unreachable, model missing) → the client **raises** a typed exception (`OllamaUnavailableError`, `ModelNotFoundError`) *before* yielding anything. The handler catches these and replies with a friendly error; no partial message is created.
- **Mid‑stream** failures (connection dropped after tokens) → the client yields `Delta(kind="error", …)` after whatever content it already produced, so the renderer can show *partial answer + error note*.
- All `content` text is already **sanitised** (special tokens stripped) by the time it leaves the client.

```python
# errors.py
class BotError(Exception): ...
class OllamaUnavailableError(BotError): ...   # connect refused / timeout pre-stream
class ModelNotFoundError(BotError): ...       # /api/show 404
class ThinkingUnsupportedError(BotError): ...  # defensive; should be prevented by gating
```

---

## 5. Ollama client (`ollama_client.py`)

Transport: the official **`ollama` AsyncClient (0.5.1, already installed)** — `chat()` accepts `model, messages, stream, think, format, options, keep_alive`. (Rationale for choosing it over raw httpx: it is present, typed, and its streaming yields the same NDJSON chunks we verified; we still wrap it so the rest of the bot depends only on `Delta`.)

```python
class OllamaClient:
    def __init__(self, cfg: OllamaConfig): ...
    async def startup(self) -> None                      # warm capability cache for model + vision_model
    async def close(self) -> None
    async def capabilities(self, model: str) -> set[str] # cached /api/show; {'completion',['thinking'],['vision'],['tools']}
    def resolve_think(self, model: str) -> bool          # cfg think_mode + 'thinking' in caps
    async def chat_stream(
        self, *, messages: list[dict], model: str | None = None,
        images: list[bytes] | None = None,
    ) -> AsyncIterator[Delta]: ...
```

**`chat_stream` behaviour**
1. `model = model or cfg.model`. Look up capabilities (raise `ModelNotFoundError` if `/api/show` 404).
2. `think = resolve_think(caps)`. **Only** `think_mode == "auto"` on a model whose caps include `"thinking"` sends `think:true`; `"inline"` (always parse tags per §2) and `"off"` send **no** `think` param — never `think:true` to an incapable model **[V]**.
3. Build options from `cfg.options` + `stop = cfg.stop`. Attach `images` (base64) only on the vision path.
4. Stream chunks. For each chunk:
   - **Structured path** (`chunk.message.thinking` present): emit `Delta("thinking", text=…)` / `Delta("content", text=…)`.
   - **Inline path** (no `thinking` field): feed `chunk.message.content` through the per‑stream `InlineThinkSplitter`, which classifies text as thinking vs content across chunk boundaries.
   - Sanitise every content span before emitting (carry buffer of `len(longest_token)-1`).
5. On the terminal chunk emit `Delta("done", done_reason=…, stats={eval_count, prompt_eval_count, total_duration, load_duration})`.
6. Wrap transport exceptions: pre‑first‑chunk → raise typed; after first chunk → `yield Delta("error", …)`.

**Options defaults** (`config.example.yaml`): `temperature 0.7, top_p 0.9, top_k 40, num_ctx 32768, num_predict 8192`, `stop: ["<|im_start|>","<|im_end|>","<|endoftext|>"]`, `keep_alive 30m`, `request_timeout 600`, `connect_timeout 10`. `num_ctx` is capped well under the 262144 max for VRAM; expose it. 32768 is also Ollama's own default context on a 24 GB GPU (`OLLAMA_CONTEXT_LENGTH` unset), so an `ollama run` session in a terminal shares the bot's runner: a different `num_ctx` makes Ollama reload the model on every switch between the two. `memory.max_tokens` defaults to `num_ctx − num_predict` = 24576.

---

## 6. Reasoning split + sanitise (`reasoning.py`, pure & unit‑tested first)

```python
class InlineThinkSplitter:
    """Stateful, streaming splitter for inline <think>…</think>.
    feed(text) -> list[tuple[kind, span]] where kind in {'thinking','content'}.
    Holds a carry buffer so a tag split across chunks ('<thi' | 'nk>') is handled.
    Suppresses whitespace-only thinking spans (empty <think>\\n\\n</think>)."""
    def feed(self, text: str) -> list[tuple[str, str]]: ...
    def flush(self) -> list[tuple[str, str]]: ...

SPECIAL_TOKEN_RE = re.compile(r"<\|[a-zA-Z0-9_]+\|>")  # <|im_start|>, <|endoftext|>, …

def sanitize_content(text: str, extra: list[str] = ()) -> str: ...
```

The splitter and sanitiser are **the same layer**; the client applies `sanitize_content` to every `content` span (with a trailing carry so a token straddling chunks isn't missed). These two classes are the **first** thing built and are exhaustively unit‑tested against the verified samples (empty think block, straddled tag, trailing `<|endoftext|><|im_start|>` leak).

---

## 7. History (`history.py`)

```python
@dataclass
class Message:
    role: Literal["system","user","assistant"]
    content: str
    # vision turns are STATELESS in v1 (not stored) — see §9

class InMemoryStore:                     # dict[chat_id -> list[Message]]
    def get(self, chat_id: int) -> list[Message]: ...
    def append(self, chat_id: int, msg: Message) -> None: ...
    def reset(self, chat_id: int) -> None: ...

def build_messages(cfg, history, user_text) -> list[dict]: ...  # system + trimmed history + user
def trim_history(history, *, max_turns, max_tokens, chars_per_token) -> list[Message]: ...
```

- Trim by **turns first, then token budget**. Token estimate = `len(text) / chars_per_token`. Default `chars_per_token = 2.5` — deliberately low because the owner's usage is heavily **Cyrillic**, which tokenises denser than the naive `/4` [reviewer‑flagged]. When a prior `done` delta carried `prompt_eval_count`, calibrate the estimate against it.
- Always keep the system prompt; drop oldest user/assistant pairs.
- `/reset` clears the chat's list. v1 is **in‑memory** (lost on restart); v1.1 adds optional SQLite (`memory.persist`, `memory.db_path`).
- Groups also keep a `GroupLog` of what the group said, read into the next request's user turn and consumed when that turn is stored (§11). History itself stays user/assistant pairs.

---

## 8. Streaming render state machine (`streaming.py`) — the crux

Honors **edit‑one‑message‑live + thinking‑separate + rollover + throttle**.

### States
```
IDLE ──thinking deltas (accumulate)──► THINKING ──first content──► ANSWER ──done──► DONE
  └───────────────────────first content delta──────────────────────────►┘
      (reasoning is collapsed above the answer at finalize, not shown live)
error at any point ──► finalize partial + append error note (plain, no reasoning)
```

### Objects
- **`MessageEditor`** — owns exactly one Telegram message; `feed(text)` appends to a buffer; flushes an `edit_message_text` when **`chars_since_edit ≥ batch_size`** *or* **`now-last_edit ≥ min_edit_interval`**; on a trailing timeout does a final flush; **rolls over** to a new message when the buffer would pass `rollover_chars` (3900), splitting on the last newline/space. Keeps `effective_interval` as a **local** (never mutates shared `Settings`) and multiplies it on `RetryAfter`.
- **`RenderDriver`** — consumes `AsyncIterator[Delta]`. Reasoning (`thinking` deltas) is **accumulated** (capped at `max_thinking_chars`, gated by `show_thinking`), not streamed live — the typing indicator covers the reasoning gap. The first `content` delta opens the answer `MessageEditor` (leading whitespace stripped). On `done` it hands the answer **and** the accumulated reasoning to `formatting.finalize()`, which renders the reasoning as a **collapsed, tap‑to‑expand MarkdownV2 blockquote** (`expandable_blockquote`, verified on the official API) directly above the answer in the same message. On `error` the partial answer + note stays plain (no reasoning block).

### Flush mechanism
A single `asyncio.Queue` fed by the delta consumer; the editor loop does `asyncio.wait_for(queue.get(), timeout=max_interval_seconds)` to get **trailing‑edge** flushes for free (D3 model), with `batch_size`/`min_edit_interval` as the leading‑edge knobs.

### Telegram‑error handling in the editor
| Error | Handling |
|---|---|
| `RetryAfter` (429) | sleep `min(retry_after, max_retry_after)`; grow local interval ×1.5 |
| `BadRequest "not modified"` | ignore (identical content) |
| `BadRequest "can't parse entities"` | only possible on the rich/markdown finalize — fall down the chain; **never during streaming** (streaming is `parse_mode=None`) |
| `BadRequest "message to edit not found"` | user deleted it → stop editing, keep consuming the stream for history/logging |

### Concurrency — FROZEN: cancel‑and‑supersede
A **per‑chat task registry** `dict[chat_id, asyncio.Task]` in `bot_data`. A new prompt for a chat with a live task **cancels** it (finalize cleanup guarded by `try/except CancelledError` + `asyncio.shield` on the last edit; optionally append `superseded_note`) then starts the new one. Registration is atomic **before** the first await, so two near‑simultaneous messages can't both start (avoids the TOCTOU a lock‑inspection would have). App uses `concurrent_updates(True)` so different chats run in parallel.

### Rate limiting covers sends too
Rollover `send_message`, the thinking bubble, and typing are all to the **same chat**; throttle **new sends** as well as edits and handle `RetryAfter` uniformly on both. Rollover is rare by design (3900‑char messages).

### Typing indicator
A background task sends `ChatAction.TYPING` every `refresh_interval` (4 s) starting at accept; when `typing.stop_after_first_token` (default true) it **stops as soon as the first real message is on screen** — typing is most valuable only during the ~156 s cold‑load gap, and flickering "typing…" over a growing message is noise.

---

## 9. Images (`telegram_bot.on_photo`)

1. Download the largest `PhotoSize`.
2. `caps = await client.capabilities(active_model)`.
3. Branch on `images.mode`:
   - **`reject_note`** (default): reply `images.note`, then process the **caption text** (if any) as a normal text prompt. Image discarded.
   - **`caption_only`**: silently process caption only.
   - **`vision_fallback`**: route image+caption to `ollama.vision_model` (`qwen3-vl:30b-a3b-instruct-q8_0`, `'vision'` capable **[V]**).
4. **History rule (v1):** vision turns are **stateless** — not appended to history — to avoid contaminating the text model's context with turns it can't reconstruct. Documented; revisited in v1.1.

> pantherabot's Telegram file paths carry a `token:`‑prefix that breaks bind mounts on Linux; if this bot ever runs behind the **local Bot API server**, reuse pantherabot's `re.sub(r'^/[^/]+:', '/', path)` cleanup and the `mount --bind` note.

---

## 10. Formatting / finalize (`formatting.py`) — pantherabot rich chain

Streaming stays **plain** (`parse_mode=None`) so intermediate edits can never throw. Exactly **one** finalize pass runs on the whole answer, governed by `formatting.finalize_mode`:

```
finalize(chat_id, full_text, scratch_msg_ids):
  if mode == "plain":       leave scratch as-is.
  if mode == "markdown_v2": edit scratch in place with MarkdownV2 (placeholder-escape);
                            on BadRequest → revert to plain.  (in place, no "swap")
  if mode == "rich":        try sendRichMessage (always, unless rich_requires_base_url=true and no base_url)
                              → on ok: delete scratch, message re-appears rich (32768 cap)
                              → on fail/>rich_max_chars:
                                   if len>txt_fallback_over: send .txt document, delete scratch
                                   else: fall to markdown_v2 in place
```

**`send_rich_message`** is ported verbatim from pantherabot: `POST {base_url}/bot{token}/sendRichMessage` with `{"chat_id", "rich_message":{"markdown":…}}`, `ok` → True else False. **MarkdownV2** reuses pantherabot's placeholder‑token trick (`&&&`→`*`, `%%%`→`_`, `@@@`→`__`, `~~~`→`~`, protect ` ``` ` / `||`) around `telegram.helpers.escape_markdown(version=2)`.

> **`sendRichMessage` is served by the OFFICIAL API — a local Bot API server is not required.** Verified against `api.telegram.org`: an unknown method returns `404 Not Found`, whereas `sendRichMessage` returns `400 "rich message must be non-empty"`, and a real call returns `ok: true`. When no `base_url` is set, `send_rich_message` falls back to `OFFICIAL_API_BASE` (`https://api.telegram.org/bot`) rather than bailing out.
>
> This corrects an earlier assumption in this SPEC. Formatting is **orthogonal to polling vs webhook** — that choice only affects how *updates are received*, never how messages are *rendered*. pantherabot runs a local server for its file-size limits (2 GB vs 20 MB), not for rich output.

Default `finalize_mode: rich` with `rich_requires_base_url: false` is **safe everywhere** and is what makes LaTeX render. Setting `rich_requires_base_url: true` with no `base_url` degrades to `markdown_v2`, which **cannot** render maths — formulas arrive as raw `$$…$$`. `telegram.base_url` remains optional, for a local Bot API server's other benefits.

---

## 11. Access control & commands

- **`access_control(allowed_ids, cfg)`** decorator wraps every handler; unauthorized `effective_user.id` → `on_denied` policy: `reply_once` (default; a `bot_data` set suppresses repeats — resets on restart, acceptable for v1), `reply_always`, or `ignore`.
- **Commands (v1):** `/start` (greeting + who‑am‑I), `/help`, `/reset` (clear history), `/interrupt` (cancel this chat's in‑flight generation: reuses the §8 cancel path — the partial answer is sealed with `streaming.interrupted_note` instead of the supersede note, nothing is stored, and closing the HTTP stream makes Ollama abort the generation server‑side; replies "nothing is generating" when idle), `/prompt` (per‑chat system prompt: `/prompt <text>` sets it — the raw remainder after the command, so newlines survive; `/prompt` shows the one in use; `/prompt reset` restores `system_prompt` from config. Stored in `bot_data['_system_prompt'][chat_id]` and folded into the chat's `Settings` copy by `_chat_cfg`, so generations and the `/stats` estimate follow it. Memory is kept on change; in‑memory, a restart returns to the default), `/stats` (last‑gen tokens/sec + durations from the `done` stats, in‑memory), `/think` (per‑chat toggle of `show_thinking`). **Model‑admin commands** (gated by `commands.enable_model_admin`, default true): `/status` (which models Ollama holds in VRAM + auto‑unload time, via `/api/ps`), `/load` (warm the model — an empty `generate` with `keep_alive` and `options.num_ctx`: without it Ollama loads at its default context and the first chat reloads at the configured one), `/unload` (evict now, `keep_alive:0`).

### `/model` — the paged picker (gated by `commands.allow_model_switch`, default true)

- **Source of truth is Ollama, not config.** `client.chat_models()` lists `/api/tags` and keeps only names whose cached `/api/show` capabilities include `completion` — embedding‑only models (`nomic-embed-text`, `bge-m3` report `['embedding']`) are never offered, because their button could only ever fail.
- **Layout.** One full model name per row, `commands.models_per_page` (default 5) per page. The chat's current model is marked `✅`. Beyond one page a nav row is appended: `◀` only when a previous page exists, `▶` only when a next one does, and always an inert counter button (`2/3`) between them. The picker opens on the page *holding the current model*, not blindly on page 1.
- **`callback_data` is capped at 64 bytes** and model names run long, so a button carries `mdl:s:<blake2s‑8 digest>` and `bot_data['_model_tokens']` maps it back to the exact name shown. Nav is `mdl:p:<page>`; the counter is `mdl:noop`. A token from a previous process no longer resolves → the menu says it is stale rather than switching to the wrong model. Pages are clamped, so a stale keyboard cannot scroll off either end.
- **Scope is per‑chat**, like `/think`: `bot_data['_model'][chat_id]`, folded into a *copy* of `Settings` by `_chat_cfg` (which is why every generation, `/load`, `/unload`, `/status` and `/start` follow the choice). The shared `Settings` is never mutated, and `config.yaml`'s `ollama.model` remains the default for chats that never chose. In‑memory: a restart returns every chat to the default. An explicit per‑turn model (the vision path, §9) still wins.
- **Selecting = unload old → warm new → confirm.** With `keep_alive` pinned (`-1m`) two 30B models would otherwise sit in VRAM together. A failed load is **rolled back** to the chat's previous model ("a switch that never loaded is not a switch"); a failed *unload* is non‑fatal and only logged. The old model is skipped if `/api/ps` says it is not resident.
- **A switch is declined while *any* chat is generating** — a live stream is reading from the old model, and evicting it out from under an answer in progress is not the picker's call. The cancel‑and‑supersede policy (§8) is for *newer messages*, not for a menu tap. The user is told to retry when it finishes.
- **One switch at a time, and the chat is pointed at the new model *before* the warm‑up.** Both writes (`_switching[chat_id]`, `_model[chat_id]`) land **before the first await**, so — exactly as in `_dispatch_generation` (§8) — the event loop cannot interleave between the guards and the claim. This closes two races that PTB's `concurrent_updates(True)` otherwise opens across the ~2.5 min load:
  - a **second tap** would start a second unload/load pair, leaving *both* models resident (the very thing this design exists to prevent) and the chat on whichever load finished last rather than the one tapped. It is now declined ("already switching to …").
  - a **message typed while the user waits** would resolve to the *old* model and cold‑load the model we just evicted, right back beside the new one. Claiming early means that turn targets the model being warmed; Ollama queues it behind the load and answers it. (Note `unload` is Ollama's `expireRunner` — it waits for the refcount to reach zero and never aborts a running generation, so the eviction itself is safe.)
- **Model names are qualified before they are compared** (`_qualify`). `/api/tags` and `/api/ps` always answer fully‑qualified, so a bare `ollama.model: gemma3` (legal — the server resolves it) would match nothing: no `✅` in the picker, the wrong opening page, and `old in resident` false ⇒ **the old model silently never unloaded**. A bare name is tagged `:latest` the way the server reports it; a `:` is only meaningful in the last path segment (`registry/name:tag`).

### Group chats (`groups.enabled`, default true; `groups.prefix`, default `/.`; `groups.context_messages`, default 50)

- **A group is not a conversation with the bot.** In a `group`/`supergroup` the bot answers **only** a message addressed to it: one that **starts with `groups.prefix`** (the prefix is stripped, `/.x` and `/. x` alike) or one that is an **explicit reply to one of the bot's own messages**. Everything else (the group's own chatter) is never answered: no generation, no typing action, no image note. It is **read**, though (next bullet). `request_text()` is the single gate, shared by `on_text` and `on_photo` (a photo's caption follows the same rule). A forum topic's implicit `reply_to_message` (the topic's `forum_topic_created` service message) never counts as a reply to the bot.
- **The bot reads the whole group, other bots included.** `on_group_message` is registered in handler group **−1**, outside `access_control`, so PTB runs it before the group‑0 handlers for the same update. It records every group message that is not a command or a service message, from anyone, into `GroupLog` (`history.py`): a line `"<speaker>: <content>"` per message, at most `groups.context_messages` per group (oldest dropped; `0` records nothing). The speaker is the sender's full name, `"<name> (bot)"` for another bot, or the chat's title for a message sent as a chat (an anonymous admin, a linked channel's post). Content is the text or caption with the prefix dropped, behind a media tag (`[photo]`, `[file]`, `[sticker 👍]`, …); the model never receives a group's media, only the tag.
  - **A request reads what came before it.** In a group, `_dispatch_generation` folds the request into **one user turn** (`group_turn`) *before the task is created* (the same no‑await window as the §8 registry): `Recent messages in this group:` + the log's lines before the request + `Message to you:` + `"<speaker>: <request>"`. With nothing to read, the turn is the request line alone; in a group the model is always told who asks. The earlier lines get at most `memory.max_tokens // 2` (estimated with `memory.chars_per_token`); those that do not fit are dropped oldest first, so what is shown has no gap. Folding into the request keeps the history a sequence of user/assistant pairs, so §7 trimming applies unchanged.
  - **A line is read once.** When the turn is stored in history (§8 success path), the lines it read and the request's own line are consumed from the log. A turn that is **not** stored (superseded, interrupted, a pre‑stream error, a stateless vision turn, `memory.enabled: false`) consumes nothing: the next request reads those lines again, the lost request among them. Chatter that arrives while an answer streams stays for the next request. `/reset` clears the group's log with its history. In memory, like the history: a restart forgets it.
  - **Other bots are context only.** `access_control` drops every update whose sender `is_bot`, before the allow‑list (a bot id in `allowed_user_ids` changes nothing), in groups and private chats alike, **silently**: a denial notice is a message the other bot could answer, and Telegram requires bot‑to‑bot handling to terminate predictably. So a bot's `/.` request, its reply to the bot, or its command is read and never answered: the bot never sends anything in response to another bot, and no loop can start from it.
- **Who may ask is unchanged:** `telegram.allowed_user_ids`. But in a group a refusal is **always silent**, whatever `access.on_denied` says. The policy's notice exists for a private chat. In a shared chat it would post "not authorized" into everyone's conversation. This holds for commands and button presses too (a denied callback is still answered, silently).
- **The answer replies to its request** (`reply_parameters`, `allow_sending_without_reply`), so it is clear whose question it answers, and a reply to it continues the thread. Only the opening message quotes the request. Rollover continuations follow it directly. Finalize's in‑place edits keep the reply; its fallbacks that send a *new* message (`sendRichMessage`, the `.txt` document) quote the request again. In a private chat nothing is threaded.
- **State is per chat, as everywhere.** The group has its own memory, `/model`, `/prompt` and `/think`, separate from the owner's private chat. Cancel‑and‑supersede (§8) applies per group. Commands work in a group for allowed users. `groups.enabled: false` makes the access gate drop every group update, commands and buttons included.
- **Private chat is unchanged**, except that a leading prefix is dropped, so the group habit does not leak "/." into the prompt.
- **Telegram privacy mode must be off.** Under privacy mode (BotFather's default) a group bot receives only commands and replies to its own messages. `/.` is not a `bot_command` entity (a command name needs letters), so prefixed requests would never arrive, while replies would. getMe's `can_read_all_group_messages` reports the mode. At startup `_log_groups` logs the rule and **warns** when it is `false`. Fix: BotFather `/setprivacy` → Disable, then re‑add the bot to the group (the mode applies on join), or make the bot a group admin. With privacy on, the group's conversation does not reach the reader either.
- **Other bots' messages need Bot‑to‑Bot Communication Mode** (Bot API 10.0, 2026‑05‑08), a BotFather switch. Without it Telegram delivers no bot's message to a bot. With it, a bot that has privacy off (or is an admin) receives the group's bot messages, not only those addressed to it. It arrives as an ordinary `message` update, so polling and `allowed_updates` need nothing new. It is **not** Secretary Mode (Telegram Business, getMe's `can_connect_to_business`). `setMySettings(can_communicate_with_bots)` can set it, but there is no getter and getMe (`BotFullInfo`) has no field for it, so unlike privacy mode the bot cannot check it at startup; `_log_groups` only names the requirement.

---

## 12. FROZEN CONTRACT — configuration

`.env` (gitignored) holds **only** `TELEGRAM_BOT_TOKEN` (+ optional overrides). Everything else lives in `config.yaml` (**gitignored**; `config.example.yaml` committed). Loaded via **pydantic‑settings 2.13** `YamlConfigSettingsSource` layered under env (**env > yaml**). Validated on startup with clear errors. The canonical schema is the annotated [`config.example.yaml`](./config.example.yaml); every key below is final:

```
telegram:   allowed_user_ids, base_url, drop_pending_updates, long_poll_timeout, poll_interval
access:     on_denied, denial_message
ollama:     host, model, vision_model, keep_alive, connect_timeout, request_timeout,
            options.{temperature,top_p,top_k,num_ctx,num_predict,seed}, stop[]
system_prompt
reasoning:  think_mode(auto|inline|off), show_thinking, max_thinking_chars
memory:     enabled, max_turns, max_tokens, chars_per_token, persist, db_path
streaming:  batch_size, min_edit_interval, max_interval_seconds, rollover_chars,
            supersede_policy(cancel), placeholder_text, empty_response_text,
            error_note, superseded_note, interrupted_note, max_retry_after
formatting: finalize_mode(plain|markdown_v2|rich), rich_requires_base_url, rich_max_chars, txt_fallback_over
sanitize:   strip_special_tokens, extra_tokens[]
images:     mode(reject_note|caption_only|vision_fallback), note
typing:     enabled, refresh_interval, stop_after_first_token
commands:   allow_model_switch, models_per_page, enable_stats, enable_model_admin
groups:     enabled, prefix, context_messages
logging:    level
```

There is exactly **one** name for each concept (this resolves every naming conflict the four sub‑designs had, e.g. `allowed_user_ids` lives under `telegram`, the model under `ollama.model`, the reasoning cap is `reasoning.max_thinking_chars`, the edit gap is `streaming.min_edit_interval`).

---

## 13. Deployment

- **Bare metal / systemd:** `deploy/abliteratedllmbot.service` runs `python -m abliteratedllmbot` as the owner; Ollama reachable at `localhost:11434`.
- **Docker:** `Dockerfile` + `docker-compose.yml`. Container reaches host Ollama via `extra_hosts: ["host.docker.internal:host-gateway"]` and `ollama.host: http://host.docker.internal:11434` (or `network_mode: host`). `config.yaml` and `.env` bind‑mounted, never baked into the image.
- **Rich messages** require the user's local Bot API server (`format37/telegram_bot`) on `:8081`; optional. Without it the bot runs fully on the official API with MarkdownV2 finalize.

---

## 14. Security (public repo)

- **Never commit** `.env` or `config.yaml`. `.gitignore` covers `.env`, `config.yaml`, `*.db`, `__pycache__`, `.venv`.
- `allowed_user_ids` defaults to a single owner — this is an **uncensored** model; the README must warn against opening access.
- No secret in `config.example.yaml`; token only via env.

---

## Appendix A — Verified facts

All checked on this host, 2026‑07‑12, Ollama **0.20.5** at `http://localhost:11434`:

| Fact | How verified |
|---|---|
| `qwen3.6-abliterated:35b-a3b` caps = `['completion']`; `context_length` 262144 (`qwen35moe.context_length`) | `curl /api/show` |
| `think:true` on it → `{"error":"…does not support thinking"}`, 0 stream lines | `curl /api/chat -d '{…,"think":true}'` |
| It emits inline `<think>…</think>` in `content` (often empty); no `message.thinking` field | streamed NDJSON parse |
| It leaks `<\|endoftext\|><\|im_start\|>…` into content even at `done_reason:"stop"` | `curl … 'Reply with exactly: OK'` |
| Cold load ≈ 156.8 s (`load_duration 156778044475`) | `done` chunk of first 35B gen |
| `done_reason` `"stop"` natural / `"length"` at `num_predict` | short vs `num_predict:200` runs |
| Structured thinking works on `gpt-oss`, `qwen3.5`, `qwen3.6:35b-a3b` | `/api/show` caps + `think:true` stream |
| `qwen3-vl:30b-a3b-instruct-q8_0` caps = `['completion','vision','tools']` | `/api/show` |
| `ollama` py pkg 0.5.1 `AsyncClient.chat(model,messages,stream,think,format,options,keep_alive)` | `pip show` + `inspect.signature` |
| `pydantic-settings` 2.13.1 has `YamlConfigSettingsSource`; pydantic 2.12.5, httpx 0.28.1 present | import + `pip show` |
| PTB latest stable **22.8** (async, Py≥3.9); `escape_markdown(text,version=1,…)` (v2 must be explicit); `RetryAfter.retry_after`, `BadRequest`, `Conflict` exist; `ChatAction.TYPING == 'typing'` | PTB docs (WebFetch) |
| Telegram text limit 4096 UTF‑16 code units; identical edit → 400 "not modified"; flood → 429 `retry_after` | Telegram Bot API docs |
| Bots see other bots' group messages only with Bot‑to‑Bot Communication Mode (Bot API 10.0); no getter: `getMySettings` → 404, getMe has no field for it; `can_read_all_group_messages: true` after `/setprivacy` → Disable | `core.telegram.org/api/bots/bot-to-bot`; `curl getMe`, `curl getMySettings` (2026‑12‑10) |

## Appendix B — pantherabot lineage

Reused ideas/code from [`../pantherabot`](../pantherabot): `send_rich_message` (raw `sendRichMessage` POST, 32768 cap), the MarkdownV2 placeholder‑escape trick, the `.txt`‑document fallback for >4096, the local Bot API server wiring (`API_URL`/`FILE_URL`, `mount --bind` for `token:` paths), and its `pyTelegramBotAPI` heritage (offered as an alternative framework). This bot **adds** live streaming, capability‑gated reasoning, and the uncensored‑model sanitiser, which pantherabot (whole‑answer, Claude‑backed) never needed.
