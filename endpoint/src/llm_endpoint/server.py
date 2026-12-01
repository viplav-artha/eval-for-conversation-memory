"""Fake chat-completions endpoint (FastAPI) that replays the assistant side of a LongMemEval haystack.

Run (venv active):
    export LLM_ENDPOINT_API_KEY=$(python -m llm_endpoint.server --gen-key)
    python -m llm_endpoint.server --upstream http://127.0.0.1:9000 --log-file results/endpoint.jsonl
    python -m llm_endpoint.server --check-dataset        # print what each haystack looks like, then exit
    python -m llm_endpoint.server --no-auth              # local testing only: no key required

Routes
    POST /v1/chat/completions   OpenAI-compatible, streaming (SSE) or not.
                                The next haystack turn gets the stored assistant text; anything else goes upstream.
    GET  /v1/models             forwarded to the upstream if there is one, else a one-model list
    POST /admin/start           {"haystack_id": "H1"}  begin replaying that haystack from turn 0
    POST /admin/stop            stop replaying (everything passes through)
    GET  /admin/state           pointer, totals and counters
    GET  /health                open, no key needed
    GET  /docs                  interactive API page (use the "Authorize" button to enter the key)

Authentication: a static API key. Clients send `Authorization: Bearer <key>`. The key is read from the env
var LLM_ENDPOINT_API_KEY. /admin/* can use a separate key from LLM_ENDPOINT_ADMIN_KEY (if set, the normal
key does NOT open the admin routes). The server refuses to start without a key unless --no-auth is given.
The client's key is never forwarded to the upstream; use --upstream-auth-env for the upstream's own key.

The server binds to 127.0.0.1 by default and speaks plain HTTP (no TLS).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from . import passthrough
from .auth import AuthError, generate_key, validate_key_strength, verify
from .dataset import DEFAULT_DATASET, load_haystacks, summarize
from .openai_format import completion_json, sse_events, usage_estimate
from .replay import MATCH, REPEAT, ReplayState

DEFAULT_API_KEY_ENV = "LLM_ENDPOINT_API_KEY"
DEFAULT_ADMIN_KEY_ENV = "LLM_ENDPOINT_ADMIN_KEY"


@dataclass
class Settings:
    state: ReplayState
    upstream: str | None = None
    upstream_auth: str | None = None      # full Authorization header value to send upstream
    api_key: str | None = None            # None = auth disabled
    admin_key: str | None = None          # None = admin routes use api_key
    log_file: Path | None = None
    chunk_chars: int = 200
    delay_ms: int = 0
    summary: list | None = None


class StartRequest(BaseModel):
    haystack_id: str


def error_body(message: str, code: str) -> dict:
    return {"error": {"message": message, "type": "invalid_request_error", "code": code}}


def create_app(s: Settings) -> FastAPI:
    log_lock = threading.Lock()

    def log(record: dict) -> None:
        line = json.dumps({"ts": round(time.time(), 3), **record}, ensure_ascii=False)
        with log_lock:
            if s.log_file:
                with open(s.log_file, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            else:
                print(line, file=sys.stderr, flush=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) if s.upstream else None
        yield
        if app.state.client:
            await app.state.client.aclose()

    app = FastAPI(title="llm_endpoint (LongMemEval replay)", version="0.2.0", lifespan=lifespan)
    bearer = HTTPBearer(auto_error=False, description="Static API key")  # also adds "Authorize" to /docs

    @app.exception_handler(AuthError)
    async def auth_error_handler(_: Request, exc: AuthError) -> JSONResponse:
        return JSONResponse(error_body(exc.message, exc.code), status_code=401,
                            headers={"WWW-Authenticate": "Bearer"})

    def token_of(creds: HTTPAuthorizationCredentials | None) -> str | None:
        return creds.credentials if creds else None

    def require_api_key(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:
        if not verify(token_of(creds), s.api_key):
            raise AuthError("Incorrect or missing API key. Send 'Authorization: Bearer <key>'.")

    def require_admin_key(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:
        if not verify(token_of(creds), s.admin_key or s.api_key):
            raise AuthError("Incorrect or missing admin key.", "invalid_admin_key")

    async def forward(request: Request, body: bytes, reason: str):
        if not s.upstream:
            return JSONResponse(error_body("No upstream configured and the request was not a replay turn "
                                           f"({reason}).", "no_upstream"), status_code=502)
        try:
            return await passthrough.forward(request.app.state.client, s.upstream, request.method,
                                             request.url.path, request.url.query, request.headers, body,
                                             s.upstream_auth)
        except httpx.HTTPError as e:
            return JSONResponse(error_body(f"Upstream request failed: {e}", "upstream_error"), status_code=502)

    # ----- open -----
    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    # ----- model API (needs the API key) -----
    @app.get("/v1/models", dependencies=[Depends(require_api_key)])
    async def models(request: Request):
        if s.upstream:
            return await forward(request, b"", "models")
        return {"object": "list", "data": [{"id": "replay", "object": "model"}]}

    @app.post("/v1/chat/completions", dependencies=[Depends(require_api_key)])
    async def chat(request: Request):
        body = await request.body()
        try:
            req = json.loads(body)
            messages = req["messages"]
            if not isinstance(messages, list):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            return await forward(request, body, "unparseable body")  # let the real endpoint complain
        decision, reply, info = s.state.decide(messages)
        log({"decision": decision, "path": request.url.path, "model": req.get("model"),
             "stream": bool(req.get("stream")), **info})
        if decision not in (MATCH, REPEAT):
            return await forward(request, body, info.get("reason", "unmatched"))

        model = req.get("model") or "replay"
        usage = usage_estimate(messages, reply)
        if not req.get("stream"):
            return completion_json(model, reply, usage)
        include_usage = bool((req.get("stream_options") or {}).get("include_usage"))

        async def frames():
            for frame in sse_events(model, reply, s.chunk_chars, usage if include_usage else None):
                yield frame.encode("utf-8")
                if s.delay_ms:
                    await asyncio.sleep(s.delay_ms / 1000)

        return StreamingResponse(frames(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    # ----- admin (needs the admin key, or the API key if there is no separate admin key) -----
    @app.post("/admin/start", dependencies=[Depends(require_admin_key)])
    def admin_start(body: StartRequest):
        try:
            return s.state.start(body.haystack_id)
        except KeyError:
            return JSONResponse(error_body(f"Unknown haystack_id {body.haystack_id!r}. "
                                           f"Known: {list(s.state.haystacks)}", "unknown_haystack"),
                                status_code=404)

    @app.post("/admin/stop", dependencies=[Depends(require_admin_key)])
    def admin_stop():
        return s.state.stop()

    @app.get("/admin/state", dependencies=[Depends(require_admin_key)])
    def admin_state():
        return {**s.state.state(), "haystacks": s.summary or []}

    return app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--upstream", default=None,
                    help="base URL of the real model endpoint for passthrough, e.g. http://127.0.0.1:9000")
    ap.add_argument("--upstream-auth-env", default=None,
                    help="name of an env var holding the Authorization header value to send upstream")
    ap.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV, help="env var holding the static API key")
    ap.add_argument("--admin-key-env", default=DEFAULT_ADMIN_KEY_ENV, help="env var holding a separate admin key")
    ap.add_argument("--no-auth", action="store_true", help="disable authentication (local testing only)")
    ap.add_argument("--gen-key", action="store_true", help="print a new random API key and exit")
    ap.add_argument("--log-file", type=Path, default=None, help="append one JSON line per decision (default: stderr)")
    ap.add_argument("--max-wrap", type=int, default=1500)
    ap.add_argument("--min-contain", type=int, default=30)
    ap.add_argument("--chunk-chars", type=int, default=200, help="characters per streamed chunk")
    ap.add_argument("--delay-ms", type=int, default=0, help="pause between streamed chunks")
    ap.add_argument("--check-dataset", action="store_true", help="print a summary of the dataset and exit")
    args = ap.parse_args(argv)

    if args.gen_key:
        print(generate_key())
        return 0

    haystacks = load_haystacks(args.dataset)
    summary = summarize(haystacks)
    if args.check_dataset:
        print(json.dumps(summary, indent=2))
        return 0

    api_key = None if args.no_auth else os.environ.get(args.api_key_env)
    admin_key = None if args.no_auth else os.environ.get(args.admin_key_env)
    if not args.no_auth:
        if not api_key:
            print(f"No API key. Set {args.api_key_env} (make one with --gen-key), or use --no-auth for local "
                  f"testing.", file=sys.stderr)
            return 2
        try:
            validate_key_strength(api_key, args.api_key_env)
            if admin_key:
                validate_key_strength(admin_key, args.admin_key_env)
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2

    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
    app = create_app(Settings(
        state=ReplayState(haystacks, args.max_wrap, args.min_contain),
        upstream=args.upstream,
        upstream_auth=os.environ.get(args.upstream_auth_env) if args.upstream_auth_env else None,
        api_key=api_key, admin_key=admin_key, log_file=args.log_file,
        chunk_chars=args.chunk_chars, delay_ms=args.delay_ms, summary=summary,
    ))
    print(f"llm_endpoint on http://{args.host}:{args.port} | {len(haystacks)} haystacks | "
          f"auth: {'OFF' if args.no_auth else ('API key + separate admin key' if admin_key else 'API key')} | "
          f"upstream: {args.upstream or 'NONE (unmatched requests get 502)'}", file=sys.stderr, flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
