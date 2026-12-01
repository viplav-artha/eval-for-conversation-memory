"""Forward a request we do not replay to the real model endpoint and stream its answer back untouched.

The client's own `Authorization` header (the key for THIS server) is never sent upstream. If an upstream
key is configured it is sent instead; otherwise no Authorization header goes upstream at all.
"""
from __future__ import annotations

import httpx
from starlette.background import BackgroundTask
from starlette.responses import StreamingResponse

# headers that must not be copied between the two HTTP hops
HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
              "transfer-encoding", "upgrade", "host", "content-length"}
STRIP_FROM_REQUEST = HOP_BY_HOP | {"authorization"}


def request_headers(incoming, upstream_auth: str | None) -> dict[str, str]:
    out = {k: v for k, v in incoming.items() if k.lower() not in STRIP_FROM_REQUEST}
    if upstream_auth:
        out["Authorization"] = upstream_auth
    return out


def response_headers(headers) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP}


async def forward(client: httpx.AsyncClient, base_url: str, method: str, path: str, query: str,
                  incoming_headers, body: bytes, upstream_auth: str | None) -> StreamingResponse:
    url = base_url.rstrip("/") + path + (("?" + query) if query else "")
    req = client.build_request(method, url, headers=request_headers(incoming_headers, upstream_auth),
                               content=body or None)
    resp = await client.send(req, stream=True)
    # aiter_raw: pass the bytes exactly as received, so Content-Encoding from upstream stays correct
    return StreamingResponse(resp.aiter_raw(), status_code=resp.status_code,
                             headers=response_headers(resp.headers), background=BackgroundTask(resp.aclose))
