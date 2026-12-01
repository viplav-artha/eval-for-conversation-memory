"""Build OpenAI-compatible chat-completion responses (streamed SSE frames and plain JSON)."""
from __future__ import annotations

import json
import time
import uuid

from .replay import message_text


def split_text(text: str, n: int) -> list[str]:
    """Split into pieces of at most n characters without losing or changing any character."""
    return [text[i:i + n] for i in range(0, len(text), n)] or [""]


def usage_estimate(messages: list[dict], reply: str) -> dict:
    prompt = sum(len(message_text(m)) for m in messages) // 4
    completion = len(reply) // 4
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


def sse_events(model: str, text: str, chunk_chars: int, usage: dict | None):
    """Yield the `data: ...` frames of a streamed completion, ending with `data: [DONE]`."""
    cid, created = "chatcmpl-replay-" + uuid.uuid4().hex[:16], int(time.time())

    def frame(delta: dict, finish: str | None = None) -> str:
        obj = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"

    yield frame({"role": "assistant", "content": ""})
    for piece in split_text(text, chunk_chars):
        yield frame({"content": piece})
    yield frame({}, "stop")
    if usage is not None:
        obj = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
               "choices": [], "usage": usage}
        yield "data: " + json.dumps(obj) + "\n\n"
    yield "data: [DONE]\n\n"


def completion_json(model: str, text: str, usage: dict) -> dict:
    return {"id": "chatcmpl-replay-" + uuid.uuid4().hex[:16], "object": "chat.completion",
            "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": usage}
