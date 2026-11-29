"""
gemini_key_pool.py — Thread-safe multi-key rotation for Lexora Gemini API calls.

Reads keys from GEMINI_API_KEYS (comma-separated) and/or GEMINI_API_KEY.

Rotation rules:
  * 429 / 503 / quota errors      -> rotate to the next key and retry.
  * API_KEY_INVALID / expired /
    PERMISSION_DENIED (bad key)   -> mark that key as bad for a while, rotate to the next key.
  * anything else                 -> raise immediately (not a key problem).

If every configured key is rejected, a clear RuntimeError is raised that names the
last 4 characters of each key, so you can match them against Google AI Studio.
Full keys are never logged.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import Callable, TypeVar

from dotenv import load_dotenv
from google import genai

load_dotenv()

logger = logging.getLogger("lexora.gemini_key_pool")

T = TypeVar("T")

BAD_KEY_COOLDOWN_SECONDS = 600  # a rejected key is skipped for 10 minutes

_LOCK = threading.Lock()
_CURSOR = 0
_CLIENTS: dict[str, genai.Client] = {}
_BAD_KEYS: dict[str, float] = {}  # key -> time.monotonic() when it was rejected
_KEYS_LOGGED = False

# Invisible characters that sneak in when copy-pasting (zero-width space, BOM, etc.)
_INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_SPLIT_RE = re.compile(r"[,;\s]+")


# --------------------------------------------------------------------------- #
# Reading keys
# --------------------------------------------------------------------------- #


def _clean_key(raw: str) -> str:
    """Remove whitespace, newlines, invisible characters and wrapping quotes."""
    key = _INVISIBLE_RE.sub("", raw or "").strip()
    key = key.strip("\"'`")
    return re.sub(r"\s+", "", key)


def _fingerprint(key: str) -> str:
    return f"…{key[-4:]}" if len(key) >= 4 else "…????"


def get_api_keys() -> list[str]:
    """Return deduplicated, cleaned, non-empty keys from GEMINI_API_KEYS and/or GEMINI_API_KEY."""
    keys: list[str] = []
    multi = os.getenv("GEMINI_API_KEYS") or ""
    for part in _SPLIT_RE.split(multi):
        k = _clean_key(part)
        if k and k not in keys:
            keys.append(k)
    single = _clean_key(os.getenv("GEMINI_API_KEY") or "")
    if single and single not in keys:
        keys.append(single)
    return keys


# --------------------------------------------------------------------------- #
# Error classification
# --------------------------------------------------------------------------- #


def is_bad_key_error(exc: Exception) -> bool:
    """True when Google rejected the key itself (invalid, expired, disabled, leaked)."""
    msg = f"{type(exc).__name__} {exc}".upper()
    return any(
        t in msg
        for t in (
            "API_KEY_INVALID",
            "API KEY NOT VALID",
            "API KEY EXPIRED",
            "API_KEY_EXPIRED",
            "PERMISSION_DENIED",
            "CONSUMER_SUSPENDED",
            "API_KEY_SERVICE_BLOCKED",
        )
    )


def is_quota_or_rate_error(exc: Exception) -> bool:
    code = str(getattr(exc, "code", "") or getattr(exc, "status_code", "") or "")
    if code in ("429", "503"):
        return True
    msg = f"{type(exc).__name__} {exc}".upper()
    return any(t in msg for t in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "OVERLOADED", "QUOTA"))


# --------------------------------------------------------------------------- #
# Clients
# --------------------------------------------------------------------------- #


def _get_client_for_key(api_key: str) -> genai.Client:
    with _LOCK:
        client = _CLIENTS.get(api_key)
        if client is None:
            client = genai.Client(api_key=api_key)
            _CLIENTS[api_key] = client
        return client


def _log_keys_once(keys: list[str]) -> None:
    global _KEYS_LOGGED
    with _LOCK:
        if _KEYS_LOGGED:
            return
        _KEYS_LOGGED = True
    logger.info(
        "Gemini keys loaded: %d key(s) ending in %s",
        len(keys),
        ", ".join(_fingerprint(k) for k in keys),
    )


# --------------------------------------------------------------------------- #
# Rotation
# --------------------------------------------------------------------------- #


def execute_with_key_rotation(fn: Callable[[genai.Client], T], *, label: str = "Gemini") -> T:
    """
    Execute `fn(client)`, trying each usable API key in round-robin order.

    Raises RuntimeError if no key is configured or every key was rejected by Google;
    otherwise re-raises the last exception.
    """
    global _CURSOR
    keys = get_api_keys()
    if not keys:
        raise RuntimeError(
            "No Gemini API key configured. Set GEMINI_API_KEY or GEMINI_API_KEYS in .env / cloud env."
        )
    _log_keys_once(keys)

    now = time.monotonic()
    with _LOCK:
        for k, rejected_at in list(_BAD_KEYS.items()):
            if now - rejected_at >= BAD_KEY_COOLDOWN_SECONDS:
                del _BAD_KEYS[k]
        start = _CURSOR % len(keys)
        order = [keys[(start + i) % len(keys)] for i in range(len(keys))]
        usable = [k for k in order if k not in _BAD_KEYS]
        skipped = [k for k in order if k in _BAD_KEYS]

    if not usable:
        raise RuntimeError(
            f"All {len(keys)} configured Gemini API key(s) were rejected by Google "
            f"(keys ending in {', '.join(_fingerprint(k) for k in keys)}). "
            "Create a new key in Google AI Studio and update GEMINI_API_KEY / GEMINI_API_KEYS."
        )
    if skipped:
        logger.warning(
            "%s skipping %d recently rejected key(s): %s",
            label,
            len(skipped),
            ", ".join(_fingerprint(k) for k in skipped),
        )

    last_exc: Exception | None = None
    rejected_now: list[str] = []
    for position, key in enumerate(usable):
        is_last = position + 1 >= len(usable)
        client = _get_client_for_key(key)
        try:
            result = fn(client)
            with _LOCK:
                _CURSOR = keys.index(key)
            return result
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if is_bad_key_error(exc):
                with _LOCK:
                    _BAD_KEYS[key] = time.monotonic()
                rejected_now.append(key)
                logger.error(
                    "%s: Google rejected the API key ending in %s (invalid, expired or disabled).",
                    label,
                    _fingerprint(key),
                )
                if not is_last:
                    continue
            elif is_quota_or_rate_error(exc) and not is_last:
                logger.warning(
                    "%s hit quota/rate limit on key %s; rotating to the next key.",
                    label,
                    _fingerprint(key),
                )
                with _LOCK:
                    _CURSOR = (keys.index(key) + 1) % len(keys)
                continue
            break

    assert last_exc is not None
    if rejected_now and is_bad_key_error(last_exc):
        raise RuntimeError(
            f"Google rejected every Gemini API key that was tried "
            f"(ending in {', '.join(_fingerprint(k) for k in rejected_now)}). "
            "Check GEMINI_API_KEY and GEMINI_API_KEYS on Render: no quotes, no spaces, "
            "and remove any old key. Create a new key in Google AI Studio if needed."
        ) from last_exc
    raise last_exc
