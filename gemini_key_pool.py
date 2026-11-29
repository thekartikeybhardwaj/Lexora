"""
gemini_key_pool.py — Thread-safe multi-key rotation for Lexora Gemini API calls.

Reads comma-separated keys from GEMINI_API_KEYS (e.g. from 3-4 separate Google accounts/projects)
with automatic fallback to single GEMINI_API_KEY. When any key hits 429 / RESOURCE_EXHAUSTED,
callers rotate immediately to the next key so embeddings and generation continue without failing.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Callable, TypeVar

from dotenv import load_dotenv
from google import genai

load_dotenv()

logger = logging.getLogger("lexora.gemini_key_pool")

T = TypeVar("T")

_LOCK = threading.Lock()
_CURSOR = 0
_CLIENTS: dict[str, genai.Client] = {}


def get_api_keys() -> list[str]:
    """Return deduplicated non-empty API keys from GEMINI_API_KEYS and/or GEMINI_API_KEY."""
    keys: list[str] = []
    multi = (os.getenv("GEMINI_API_KEYS") or "").strip()
    if multi:
        for part in multi.split(","):
            k = part.strip()
            if k and k not in keys:
                keys.append(k)
    single = (os.getenv("GEMINI_API_KEY") or "").strip()
    if single and single not in keys:
        keys.append(single)
    return keys


def is_quota_or_rate_error(exc: Exception) -> bool:
    code = str(getattr(exc, "code", "") or getattr(exc, "status_code", "") or "")
    if code in ("429", "503"):
        return True
    msg = f"{type(exc).__name__} {exc}".upper()
    return any(t in msg for t in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "OVERLOADED", "QUOTA"))


def _get_client_for_key(api_key: str) -> genai.Client:
    with _LOCK:
        client = _CLIENTS.get(api_key)
        if client is None:
            client = genai.Client(api_key=api_key)
            _CLIENTS[api_key] = client
        return client


def execute_with_key_rotation(fn: Callable[[genai.Client], T], *, label: str = "Gemini") -> T:
    """
    Execute `fn(client)` trying each configured API key in round-robin order on quota/429 errors.
    Raises RuntimeError if no API key is configured, or re-raises the last exception if all keys fail.
    """
    global _CURSOR
    keys = get_api_keys()
    if not keys:
        raise RuntimeError(
            "No Gemini API key configured. Set GEMINI_API_KEY or GEMINI_API_KEYS in .env / cloud env."
        )

    with _LOCK:
        start = _CURSOR % len(keys)

    last_exc: Exception | None = None
    for offset in range(len(keys)):
        idx = (start + offset) % len(keys)
        key = keys[idx]
        client = _get_client_for_key(key)
        try:
            result = fn(client)
            with _LOCK:
                _CURSOR = idx
            return result
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if is_quota_or_rate_error(exc) and offset + 1 < len(keys):
                logger.warning(
                    "%s hit quota/rate limit on key #%d/%d; rotating to key #%d.",
                    label,
                    idx + 1,
                    len(keys),
                    ((idx + 1) % len(keys)) + 1,
                )
                with _LOCK:
                    _CURSOR = (idx + 1) % len(keys)
                continue
            raise

    assert last_exc is not None
    raise last_exc
