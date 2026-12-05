"""Fail-closed Origin guard for the admin routes.

Pure module — no FastAPI or httpx dependency: importable and testable without
framework dependencies. The decision logic (loopback origin or not) is
here; the FastAPI middleware that applies it is in `jbr_inference/serving/app.py`.

Rule: a request is allowed if and only if its `Origin` header is
present AND matches a loopback origin (`localhost` or `127.0.0.1`, whatever the
port). Any request without Origin or with a non-loopback Origin is
refused with 403 (fail-closed).

CORS consistency: this regex is strictly more restrictive than the `CORSMiddleware`
`allow_origin_regex` — it accepts exactly the same origins as CORS, but
applies BEFORE any I/O (not just to OPTIONS preflight requests).
"""

from __future__ import annotations

import re

# Regex: accepts http://localhost, https://localhost, http://127.0.0.1,
# https://127.0.0.1, with an optional port (:3000, :8000, etc.).
_LOOPBACK_ORIGIN_RE = re.compile(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$")


def is_loopback_origin(origin: str | None) -> bool:
    """Return True if `origin` is a valid loopback origin.

    - `origin is None` → False (fail-closed: a missing Origin is refused).
    - non-loopback origin → False.
    - well-formed loopback origin → True.
    """
    if origin is None:
        return False
    return bool(_LOOPBACK_ORIGIN_RE.match(origin))
