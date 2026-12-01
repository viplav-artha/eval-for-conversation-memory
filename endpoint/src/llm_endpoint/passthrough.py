"""Forward a request we do not replay to the real model endpoint, streaming the answer back untouched."""
from __future__ import annotations

import urllib.error
import urllib.request

# headers that must not be copied between the two HTTP hops
HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
              "transfer-encoding", "upgrade", "host", "content-length"}


def open_upstream(base_url: str, method: str, path: str, headers: dict[str, str], body: bytes | None,
                  auth_header: str | None, timeout: float = 600.0):
    """Open the upstream request. HTTP errors (4xx/5xx) are returned as responses, not raised."""
    req = urllib.request.Request(base_url.rstrip("/") + path, data=body, method=method)
    for k, v in headers.items():
        if k.lower() not in HOP_BY_HOP:
            req.add_header(k, v)
    if auth_header:
        req.remove_header("Authorization")
        req.add_header("Authorization", auth_header)
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        return e  # HTTPError is itself a readable response with .status and .headers


def response_headers(resp) -> list[tuple[str, str]]:
    return [(k, v) for k, v in resp.headers.items() if k.lower() not in HOP_BY_HOP]


def read_chunk(resp) -> bytes:
    """Read whatever is available now (keeps SSE streaming live)."""
    if hasattr(resp, "read1"):
        return resp.read1(65536)
    return resp.read(65536)
