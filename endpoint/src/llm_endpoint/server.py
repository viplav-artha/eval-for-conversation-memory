"""Fake chat-completions endpoint that replays the assistant side of a LongMemEval haystack.

Run (venv active):
    python -m llm_endpoint.server --upstream http://127.0.0.1:9000 --log-file results/endpoint.jsonl
    python -m llm_endpoint.server --check-dataset          # print what each haystack looks like, then exit

API
    POST /v1/chat/completions   OpenAI-compatible, streaming (SSE) or not.
                                Next haystack turn -> stored assistant text. Anything else -> upstream.
    GET  /v1/models             forwarded to the upstream if there is one, else a one-model list.
    POST /admin/start           {"haystack_id": "H1"}  begin replaying that haystack from turn 0
    POST /admin/stop            stop replaying (everything passes through)
    GET  /admin/state           pointer, totals and counters
    GET  /health
The admin routes can be protected with a token: set the env var named by --admin-token-env and send
the same value in the `X-Admin-Token` header.

The server binds to 127.0.0.1 by default. It speaks plain HTTP and has no TLS.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import passthrough
from .dataset import DEFAULT_DATASET, load_haystacks, summarize
from .replay import MATCH, REPEAT, ReplayState, message_text


# ---------- OpenAI response formats ----------
def split_text(text: str, n: int) -> list[str]:
    """Split into pieces of at most n characters without losing or changing any character."""
    return [text[i:i + n] for i in range(0, len(text), n)] or [""]


def usage_estimate(messages: list[dict], reply: str) -> dict:
    prompt = sum(len(message_text(m)) for m in messages) // 4
    completion = len(reply) // 4
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


def sse_events(model: str, text: str, chunk_chars: int, usage: dict | None):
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


# ---------- HTTP handler ----------
class Config:
    def __init__(self, state: ReplayState, upstream: str | None, upstream_auth: str | None,
                 admin_token: str | None, log_file: Path | None, chunk_chars: int, delay_ms: int, summary: list):
        self.state, self.upstream, self.upstream_auth = state, upstream, upstream_auth
        self.admin_token, self.log_file, self.chunk_chars, self.delay_ms = admin_token, log_file, chunk_chars, delay_ms
        self.summary = summary
        self._log_lock = threading.Lock()

    def log(self, record: dict) -> None:
        record = {"ts": round(time.time(), 3), **record}
        line = json.dumps(record, ensure_ascii=False)
        with self._log_lock:
            if self.log_file:
                with open(self.log_file, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            else:
                print(line, file=sys.stderr, flush=True)


def make_handler(cfg: Config):
    class Handler(BaseHTTPRequestHandler):
        # HTTP/1.0 on purpose: the connection closes after each response, so streamed bodies need no framing.
        server_version = "llm-endpoint-replay/0.1"

        def log_message(self, *args):  # silence the default access log; we write our own
            pass

        # --- helpers ---
        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else b""

        def _json(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _admin_ok(self) -> bool:
            if cfg.admin_token and self.headers.get("X-Admin-Token") != cfg.admin_token:
                self._json(401, {"error": "bad or missing X-Admin-Token"})
                return False
            return True

        def _forward(self, body: bytes | None, reason: str) -> None:
            if not cfg.upstream:
                self._json(502, {"error": f"no upstream configured and request was not a replay turn ({reason})"})
                return
            try:
                resp = passthrough.open_upstream(cfg.upstream, self.command, self.path,
                                                 dict(self.headers.items()), body, cfg.upstream_auth)
            except Exception as e:  # noqa: BLE001 - report any upstream failure to the caller
                self._json(502, {"error": f"upstream request failed: {e}"})
                return
            self.send_response(resp.status)
            for k, v in passthrough.response_headers(resp):
                self.send_header(k, v)
            self.end_headers()
            try:
                while chunk := passthrough.read_chunk(resp):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            finally:
                resp.close()

        # --- routes ---
        def do_GET(self):  # noqa: N802
            path = self.path.split("?")[0]
            if path == "/health":
                return self._json(200, {"ok": True})
            if path == "/admin/state":
                if not self._admin_ok():
                    return
                return self._json(200, {**cfg.state.state(), "haystacks": cfg.summary})
            if path.rstrip("/") == "/v1/models":
                if cfg.upstream:
                    return self._forward(None, "models")
                return self._json(200, {"object": "list", "data": [{"id": "replay", "object": "model"}]})
            self._json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            path = self.path.split("?")[0]
            body = self._body()
            if path == "/admin/start":
                if not self._admin_ok():
                    return
                try:
                    hid = json.loads(body or b"{}").get("haystack_id", "")
                    return self._json(200, cfg.state.start(hid))
                except KeyError:
                    return self._json(404, {"error": f"unknown haystack_id {hid!r}",
                                            "known": list(cfg.state.haystacks)})
            if path == "/admin/stop":
                if not self._admin_ok():
                    return
                return self._json(200, cfg.state.stop())
            if path.endswith("/chat/completions"):
                return self._chat(body)
            self._json(404, {"error": "not found"})

        def _chat(self, body: bytes) -> None:
            try:
                req = json.loads(body)
                messages = req["messages"]
            except (ValueError, KeyError, TypeError):
                return self._forward(body, "unparseable body")  # let the real endpoint complain
            decision, reply, info = cfg.state.decide(messages)
            cfg.log({"decision": decision, "path": self.path, "model": req.get("model"),
                     "stream": bool(req.get("stream")), **info})
            if decision not in (MATCH, REPEAT):
                return self._forward(body, info.get("reason", "unmatched"))
            model = req.get("model") or "replay"
            usage = usage_estimate(messages, reply)
            if req.get("stream"):
                include_usage = bool((req.get("stream_options") or {}).get("include_usage"))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for frame in sse_events(model, reply, cfg.chunk_chars, usage if include_usage else None):
                    self.wfile.write(frame.encode("utf-8"))
                    self.wfile.flush()
                    if cfg.delay_ms:
                        time.sleep(cfg.delay_ms / 1000)
            else:
                self._json(200, completion_json(model, reply, usage))

    return Handler


def build_server(host: str, port: int, cfg: Config) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(cfg))
    srv.daemon_threads = True
    return srv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--upstream", default=None, help="base URL of the real model endpoint for passthrough, "
                                                       "e.g. http://127.0.0.1:9000 (no trailing /v1 needed if the "
                                                       "client already sends /v1/... paths)")
    ap.add_argument("--upstream-auth-env", default=None,
                    help="name of an env var holding the Authorization header value to send upstream")
    ap.add_argument("--admin-token-env", default=None, help="name of an env var holding the admin token")
    ap.add_argument("--log-file", type=Path, default=None, help="append one JSON line per decision (default: stderr)")
    ap.add_argument("--max-wrap", type=int, default=1500)
    ap.add_argument("--min-contain", type=int, default=30)
    ap.add_argument("--chunk-chars", type=int, default=200, help="characters per streamed chunk")
    ap.add_argument("--delay-ms", type=int, default=0, help="pause between streamed chunks")
    ap.add_argument("--check-dataset", action="store_true", help="print a summary of the dataset and exit")
    args = ap.parse_args(argv)

    haystacks = load_haystacks(args.dataset)
    summary = summarize(haystacks)
    if args.check_dataset:
        print(json.dumps(summary, indent=2))
        return 0

    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
    cfg = Config(
        state=ReplayState(haystacks, args.max_wrap, args.min_contain),
        upstream=args.upstream,
        upstream_auth=os.environ.get(args.upstream_auth_env) if args.upstream_auth_env else None,
        admin_token=os.environ.get(args.admin_token_env) if args.admin_token_env else None,
        log_file=args.log_file, chunk_chars=args.chunk_chars, delay_ms=args.delay_ms, summary=summary,
    )
    srv = build_server(args.host, args.port, cfg)
    print(f"llm_endpoint listening on http://{args.host}:{srv.server_address[1]} | "
          f"{len(haystacks)} haystacks | upstream: {args.upstream or 'NONE (unmatched requests get 502)'}",
          file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
