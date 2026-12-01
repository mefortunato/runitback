"""Read a published data file, retrying the transient failures of the hosts that serve it.

GitHub release assets are served from signed, short-lived CDN links that now and then fail on the
first try (HTTP 618 ``jwt:expired``, 5xx, a reset connection). The callers treat a failed read as
"not published yet" and skip the season, so one such blip used to drop a whole season of data.
"""
from __future__ import annotations

import logging
import time
import urllib.error
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")
log = logging.getLogger(__name__)

ATTEMPTS = 4
BACKOFF = 2.0                            # seconds before the 2nd try, doubling after that
PERMANENT = {400, 401, 403, 404, 410}    # not published, or not ours to read: retrying won't help


def _permanent(e: BaseException) -> bool:
    return isinstance(e, urllib.error.HTTPError) and e.code in PERMANENT


def read_remote(read: Callable[[str], T], url: str, attempts: int = ATTEMPTS, backoff: float = BACKOFF,
                sleep: Callable[[float], None] = time.sleep) -> T:
    """``read(url)``, retried with exponential backoff unless the error says the file isn't there."""
    for i in range(attempts):
        try:
            return read(url)
        except Exception as e:  # the caller decides what a final failure means
            if _permanent(e) or i == attempts - 1:
                raise
            wait = backoff * 2 ** i
            log.info("reading %s failed (%s); retrying in %.0fs", url, e, wait)
            sleep(wait)
    raise AssertionError("unreachable")
