"""Load the final (merged) dataset and turn each haystack into an ordered list of (user, assistant) pairs.

The replay endpoint walks that list one pair at a time: the gateway sends the user turn, the endpoint
answers with the dataset's original assistant text.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# llm_endpoint/src/llm_endpoint/dataset.py -> parents[3] is the eval project root
DEFAULT_DATASET = Path(__file__).resolve().parents[3] / "dataset" / "final" / "longmemeval_s_merged.json"


def norm(text: str) -> str:
    """Collapse all whitespace so matching ignores line breaks and spacing."""
    return " ".join(text.split())


@dataclass(frozen=True)
class Pair:
    user: str
    assistant: str
    session_id: str
    user_norm: str


@dataclass
class Haystack:
    haystack_id: str
    host_question_id: str
    pairs: list[Pair]
    questions: list[dict]
    unpaired_user_turns: int = 0      # a user turn with no assistant reply after it (cannot be replayed)
    stray_assistant_turns: int = 0    # an assistant turn with no user turn before it
    sessions: int = 0
    turns: int = 0
    tokens_estimate: int = field(default=0)


def build_pairs(session_id: str, session: list[dict]) -> tuple[list[Pair], int, int]:
    """Pair every user turn with the assistant turn that follows it. `has_answer` flags are dropped.

    An assistant turn that does not directly follow a user turn cannot be replayed (nothing would trigger
    it), so it is skipped and counted as `stray`. In the current final dataset there are 22 of them over
    the 5 haystacks (20 sessions that start with an assistant message, 2 repeated assistant messages);
    all are filler and none carries `has_answer`, so no evidence is lost.
    """
    pairs: list[Pair] = []
    unpaired = stray = 0
    i = 0
    while i < len(session):
        turn = session[i]
        if turn["role"] == "user":
            if i + 1 < len(session) and session[i + 1]["role"] == "assistant":
                text = turn["content"]
                pairs.append(Pair(text, session[i + 1]["content"], session_id, norm(text)))
                i += 2
            else:
                unpaired += 1
                i += 1
        else:
            stray += 1
            i += 1
    return pairs, unpaired, stray


def load_haystacks(path: Path | str = DEFAULT_DATASET) -> dict[str, Haystack]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out: dict[str, Haystack] = {}
    for g in data:
        pairs: list[Pair] = []
        unpaired = stray = turns = 0
        for sid, session in zip(g["haystack_session_ids"], g["haystack_sessions"]):
            p, u, s = build_pairs(sid, session)
            pairs.extend(p)
            unpaired += u
            stray += s
            turns += len(session)
        chars = sum(len(p.user) + len(p.assistant) for p in pairs)
        out[g["haystack_id"]] = Haystack(
            haystack_id=g["haystack_id"],
            host_question_id=g["host_question_id"],
            pairs=pairs,
            questions=g["questions"],
            unpaired_user_turns=unpaired,
            stray_assistant_turns=stray,
            sessions=len(g["haystack_session_ids"]),
            turns=turns,
            tokens_estimate=chars // 4,
        )
    return out


def summarize(haystacks: dict[str, Haystack]) -> list[dict]:
    return [{
        "haystack_id": h.haystack_id, "host_question_id": h.host_question_id, "sessions": h.sessions,
        "turns": h.turns, "pairs": len(h.pairs), "unpaired_user_turns": h.unpaired_user_turns,
        "stray_assistant_turns": h.stray_assistant_turns, "tokens_estimate": h.tokens_estimate,
        "questions": len(h.questions),
    } for h in haystacks.values()]
