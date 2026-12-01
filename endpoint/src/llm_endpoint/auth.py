"""Static API-key authentication.

The server is configured with one secret key (and optionally a separate admin key). A client proves it
knows the key by sending `Authorization: Bearer <key>`, the same header OpenAI-style clients already send.
Keys are compared in constant time. They come from environment variables, never from the command line,
so they do not show up in `ps` or shell history.
"""
from __future__ import annotations

import secrets

MIN_KEY_LEN = 16


class AuthError(Exception):
    """Raised by the auth dependencies; the app turns it into an OpenAI-style 401 response."""

    def __init__(self, message: str, code: str = "invalid_api_key"):
        super().__init__(message)
        self.message, self.code = message, code


def generate_key() -> str:
    return "sk-replay-" + secrets.token_urlsafe(24)


def validate_key_strength(key: str, name: str) -> None:
    if len(key) < MIN_KEY_LEN:
        raise ValueError(f"{name} must be at least {MIN_KEY_LEN} characters "
                         f"(generate one with: python -m llm_endpoint.server --gen-key)")


def verify(presented: str | None, expected: str | None) -> bool:
    """True if auth is off (expected is None) or the presented key equals the expected one."""
    if expected is None:
        return True
    if not presented:
        return False
    return secrets.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))
