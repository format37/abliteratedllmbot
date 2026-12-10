"""Per-chat conversation memory + trimming, and what each group said. Pure logic, no
I/O. See SPEC.md §7 and §11.

STATUS: stub (Milestone 2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

from .config import MemoryConfig

Role = Literal["system", "user", "assistant"]


@dataclass
class Message:
    role: Role
    content: str
    # v1: vision turns are stateless and NOT stored here (SPEC §9).


class InMemoryStore:
    """dict[chat_id -> list[Message]]. v1.1 adds an optional SQLite-backed store."""

    def __init__(self) -> None:
        self._chats: Dict[int, List[Message]] = {}

    def get(self, chat_id: int) -> List[Message]:
        return list(self._chats.get(chat_id, []))

    def append(self, chat_id: int, msg: Message) -> None:
        self._chats.setdefault(chat_id, []).append(msg)

    def reset(self, chat_id: int) -> None:
        self._chats.pop(chat_id, None)


# --- what a group said (SPEC §11) --------------------------------------------

@dataclass
class GroupLine:
    seq: int
    message_id: Optional[int]
    text: str  # "Speaker: what they wrote"


class GroupLog:
    """Each group's latest messages, oldest first, for the bot to read before it answers.

    Everyone's messages are recorded, other bots' included; at most ``limit`` per group.
    A line leaves the log when a turn that read it is stored in history (``consume``),
    so the history never holds it twice, and a turn that is not stored (superseded,
    interrupted, a stateless vision turn) leaves it for the next request to read."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._chats: Dict[int, List[GroupLine]] = {}
        self._seq = 0

    def record(self, chat_id: int, message_id: Optional[int], text: str) -> None:
        if self.limit <= 0:
            return
        self._seq += 1
        lines = self._chats.setdefault(chat_id, [])
        lines.append(GroupLine(self._seq, message_id, text))
        del lines[: max(0, len(lines) - self.limit)]

    def before(self, chat_id: int, message_id: Optional[int]) -> Tuple[List[str], Optional[int]]:
        """The lines recorded before ``message_id`` and the seq to consume up to once the
        turn is stored: the request's own line too, so it is not read again as chatter.
        A request that is not in the log (reading off, or pushed out) gets every line."""
        lines = self._chats.get(chat_id, [])
        for i, line in enumerate(lines):
            if message_id is not None and line.message_id == message_id:
                return [x.text for x in lines[:i]], line.seq
        return [x.text for x in lines], (lines[-1].seq if lines else None)

    def consume(self, chat_id: int, upto_seq: Optional[int]) -> None:
        if upto_seq is None or chat_id not in self._chats:
            return
        self._chats[chat_id] = [x for x in self._chats[chat_id] if x.seq > upto_seq]

    def reset(self, chat_id: int) -> None:
        self._chats.pop(chat_id, None)


def group_turn(
    earlier: List[str],
    request: str,
    *,
    budget_tokens: int,
    chars_per_token: float,
) -> str:
    """The user turn for a request in a group: what the group said before it, then the
    request. Earlier lines are kept newest first while they fit ``budget_tokens``; the
    rest, oldest first, are left out, so what is shown has no gaps."""
    kept: List[str] = []
    used = 0
    for line in reversed(earlier):
        cost = estimate_tokens(line, chars_per_token)
        if used + cost > budget_tokens:
            break
        kept.append(line)
        used += cost
    if not kept:
        return request
    kept.reverse()
    return ("Recent messages in this group:\n" + "\n".join(kept)
            + "\n\nMessage to you:\n" + request)


def estimate_tokens(text: str, chars_per_token: float) -> int:
    return int(len(text) / chars_per_token) + 1


def calibrate_chars_per_token(
    total_chars: int,
    prompt_eval_count: int,
    *,
    floor: float = 1.5,
    ceil: float = 6.0,
) -> float:
    """Observed chars/token from a real ``prompt_eval_count`` (SPEC §7), clamped to a
    sane band so a degenerate stat can't wreck future estimates. The bot feeds this
    back into ``memory.chars_per_token`` after a generation reports its token count."""
    if total_chars <= 0 or prompt_eval_count <= 0:
        return max(floor, min(ceil, (total_chars / prompt_eval_count) if prompt_eval_count else ceil))
    return max(floor, min(ceil, total_chars / prompt_eval_count))


@dataclass
class ContextUsage:
    """How full the model's context window is, from REAL tokenizer counts.

    ``prompt_eval_count`` is the whole prompt, not just the tokens newly evaluated
    after a KV-cache hit (verified against Ollama: it grows with the prompt), so it
    is a truthful occupancy measure rather than an estimate.

    ``used`` is prompt + answer: that is what sits in the window when generation ends,
    and what the NEXT turn's prompt carries forward. ``headroom`` is what is left for
    the next answer — if it drops below num_predict, the model cannot produce a full
    reply and Ollama starts evicting the oldest context."""

    prompt: int
    answer: int
    limit: int          # ollama.options.num_ctx
    # False before the first generation of a chat: no tokenizer count exists yet, so the
    # figure is a chars_per_token estimate. Shown with "~" rather than hidden — a fresh
    # chat still occupies the window (system prompt), and "no stats" told the user nothing.
    exact: bool = True

    @property
    def used(self) -> int:
        return self.prompt + self.answer

    @property
    def percent(self) -> float:
        return 100.0 * self.used / self.limit if self.limit > 0 else 0.0

    @property
    def headroom(self) -> int:
        return max(0, self.limit - self.used)

    def bar(self, width: int = 10) -> str:
        """A coarse ▓/░ gauge — 'vague but useful' at a glance."""
        if self.limit <= 0:
            return "░" * width
        filled = min(width, round(width * self.used / self.limit))
        return "▓" * filled + "░" * (width - filled)

    def is_tight(self, num_predict: int) -> bool:
        """True when the next answer can no longer fit -> oldest turns get evicted."""
        return self.headroom < num_predict


def estimate_context_usage(
    system_prompt: str,
    history: List[Message],
    memory: MemoryConfig,
    limit: int,
) -> ContextUsage:
    """Occupancy WITHOUT a tokenizer count — for a chat that has not generated yet.

    Uses the same chars_per_token estimate the trimmer runs on, so /stats agrees with
    what trim_history will actually do. Marked inexact so the UI can say so."""
    tokens = estimate_tokens(system_prompt, memory.chars_per_token) if system_prompt else 0
    if memory.enabled:
        tokens += sum(estimate_tokens(m.content, memory.chars_per_token) for m in history)
    return ContextUsage(prompt=tokens, answer=0, limit=limit, exact=False)


def _split_system(history: List[Message]):
    """Peel off a leading system message (kept verbatim) from the u/a body."""
    if history and history[0].role == "system":
        return [history[0]], list(history[1:])
    return [], list(history)


def _group_turns(body: List[Message]) -> List[List[Message]]:
    """Group a user/assistant sequence into turns — normally ``[user, assistant]``
    pairs. Defensive against a leading assistant or a trailing lone user so trimming
    never splits a pair or loses alignment."""
    turns: List[List[Message]] = []
    i, n = 0, len(body)
    while i < n:
        if body[i].role == "user" and i + 1 < n and body[i + 1].role == "assistant":
            turns.append(body[i : i + 2])
            i += 2
        else:
            turns.append([body[i]])
            i += 1
    return turns


def trim_history(
    history: List[Message],
    *,
    max_turns: int,
    max_tokens: int,
    chars_per_token: float,
) -> List[Message]:
    """Drop oldest user/assistant turns until within max_turns AND max_tokens.
    A system message (if present at index 0) is always kept. (SPEC §7)

    Turns first, then token budget: cap the count to the most recent ``max_turns``
    pairs, then drop whole oldest pairs until the estimated token total (system
    included) fits ``max_tokens``. The system prompt is never dropped even if it
    alone exceeds the budget."""
    if not history:
        return []
    system, body = _split_system(history)
    turns = _group_turns(body)

    # 1) turn cap — keep the most recent max_turns turns.
    if max_turns >= 0 and len(turns) > max_turns:
        turns = turns[-max_turns:] if max_turns > 0 else []

    # 2) token budget — drop oldest whole turns until within max_tokens.
    def toks(msgs: List[Message]) -> int:
        return sum(estimate_tokens(m.content, chars_per_token) for m in msgs)

    sys_toks = toks(system)
    flat = [m for t in turns for m in t]
    while turns and sys_toks + toks(flat) > max_tokens:
        turns.pop(0)
        flat = [m for t in turns for m in t]

    return system + flat


def build_messages(
    system_prompt: str,
    history: List[Message],
    user_text: str,
    memory: MemoryConfig,
) -> List[dict]:
    """system + trim_history(history) + current user, as Ollama chat dicts.

    When memory is disabled the turn is stateless (system + current user only).
    The trim budget reserves room for the system prompt and the incoming user turn,
    so the WHOLE prompt — not just the stored history — stays under ``max_tokens``."""
    if memory.enabled:
        reserve = estimate_tokens(system_prompt, memory.chars_per_token) + estimate_tokens(
            user_text, memory.chars_per_token
        )
        budget = max(0, memory.max_tokens - reserve)
        trimmed = trim_history(
            history,
            max_turns=memory.max_turns,
            max_tokens=budget,
            chars_per_token=memory.chars_per_token,
        )
    else:
        trimmed = []

    msgs: List[dict] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.extend({"role": m.role, "content": m.content} for m in trimmed)
    msgs.append({"role": "user", "content": user_text})
    return msgs
