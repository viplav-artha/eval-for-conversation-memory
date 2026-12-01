"""Turn-by-turn replay state: decide, for each incoming chat request, whether it is the next haystack turn.

Decisions:
  MATCH        the last user message is the next dataset user turn -> answer with the stored assistant text
               and advance the pointer.
  REPEAT       the last user message is the turn we just served (the gateway retried) -> answer again with the
               same text and do NOT advance.
  PASSTHROUGH  anything else (compaction summaries, the final question, heartbeats, ...) -> forward to the real
               model.

Matching is on normalized text (whitespace collapsed). The gateway may wrap a user message with a little
metadata, so the dataset text only has to be CONTAINED in the request text, with limits so that a long
request that merely embeds the turn (for example a summarization prompt that contains the whole
conversation so far) does not count as a match.
"""
from __future__ import annotations

import threading
from collections import Counter

from .dataset import Haystack, Pair, norm

MATCH, REPEAT, PASSTHROUGH = "match", "repeat", "passthrough"


def message_text(message: dict) -> str:
    """Text of one OpenAI-style message; content may be a string or a list of parts."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in (None, "text"))
    return ""


def last_user_text(messages: list[dict]) -> str | None:
    for m in reversed(messages):
        if m.get("role") == "user":
            return message_text(m)
    return None


class ReplayState:
    def __init__(self, haystacks: dict[str, Haystack], max_wrap: int = 1500, min_contain: int = 30):
        self.haystacks = haystacks
        self.max_wrap = max_wrap          # extra characters allowed around the dataset text in a request
        self.min_contain = min_contain    # shorter dataset texts must be at the start or end, not just inside
        self._lock = threading.Lock()
        self.active: Haystack | None = None
        self.next = 0
        self.stats: Counter = Counter()

    # ----- control -----
    def start(self, haystack_id: str) -> dict:
        if haystack_id not in self.haystacks:
            raise KeyError(haystack_id)
        with self._lock:
            self.active = self.haystacks[haystack_id]
            self.next = 0
            self.stats = Counter()
            return self._state_unlocked()

    def stop(self) -> dict:
        with self._lock:
            self.active = None
            return self._state_unlocked()

    def state(self) -> dict:
        with self._lock:
            return self._state_unlocked()

    def peek(self) -> dict | None:
        """The next expected turn, without advancing. None if no haystack is active."""
        with self._lock:
            if self.active is None:
                return None
            pairs = self.active.pairs
            base = {"active": self.active.haystack_id, "total_turns": len(pairs)}
            if self.next >= len(pairs):
                return {**base, "turn": None, "done": True, "user": None, "expected_reply": None}
            p = pairs[self.next]
            return {**base, "turn": self.next, "done": False, "user": p.user, "expected_reply": p.assistant}

    def _state_unlocked(self) -> dict:
        return {
            "active": self.active.haystack_id if self.active else None,
            "next_turn": self.next,
            "total_turns": len(self.active.pairs) if self.active else 0,
            "done": bool(self.active) and self.next >= len(self.active.pairs),
            "stats": dict(self.stats),
        }

    # ----- matching -----
    def _matches(self, pair: Pair, request_norm: str) -> bool:
        d = pair.user_norm
        if not d or d not in request_norm:
            return False
        if len(request_norm) - len(d) > self.max_wrap:
            return False
        if len(d) < self.min_contain:
            return request_norm.startswith(d) or request_norm.endswith(d)
        return True

    def decide(self, messages: list[dict]) -> tuple[str, str | None, dict]:
        """Return (decision, assistant_text_or_None, info_for_the_log)."""
        with self._lock:
            info = {"next_turn": self.next, "total_turns": len(self.active.pairs) if self.active else 0}
            if self.active is None:
                self.stats["passthrough_inactive"] += 1
                return PASSTHROUGH, None, {**info, "reason": "no active haystack"}
            text = last_user_text(messages)
            if text is None:
                self.stats["passthrough_no_user_message"] += 1
                return PASSTHROUGH, None, {**info, "reason": "no user message"}
            t = norm(text)
            info["last_user_len"] = len(t)
            info["last_user_head"] = t[:120]
            pairs = self.active.pairs
            if self.next < len(pairs) and self._matches(pairs[self.next], t):
                reply = pairs[self.next].assistant
                self.next += 1
                self.stats["match"] += 1
                return MATCH, reply, {**info, "served_turn": self.next - 1}
            if self.next > 0 and self._matches(pairs[self.next - 1], t):
                self.stats["repeat"] += 1
                return REPEAT, pairs[self.next - 1].assistant, {**info, "served_turn": self.next - 1}
            reason = "haystack exhausted" if self.next >= len(pairs) else "last user message is not the next turn"
            self.stats["passthrough_unmatched"] += 1
            return PASSTHROUGH, None, {**info, "reason": reason}
