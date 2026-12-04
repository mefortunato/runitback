import urllib.error

import pytest

from runitback.core.remote import read_remote


def _http(code, msg):
    return urllib.error.HTTPError("https://example.test/f.parquet", code, msg, {}, None)


def _flaky(errors, value="data"):
    calls = []

    def read(url):
        calls.append(url)
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        return value
    return read, calls


def test_retries_transient_cdn_errors():
    # the 2026-11-30 refresh lost WCBB and NFL data to GitHub's "HTTP 618: jwt:expired"
    read, calls = _flaky([_http(618, "jwt:expired"), ConnectionResetError()])
    waits = []
    assert read_remote(read, "u", sleep=waits.append) == "data"
    assert len(calls) == 3 and waits == [2.0, 4.0]


def test_not_published_fails_at_once():
    read, calls = _flaky([_http(404, "Not Found")])
    with pytest.raises(urllib.error.HTTPError):
        read_remote(read, "u", sleep=lambda s: None)
    assert len(calls) == 1


def test_gives_up_after_the_last_attempt():
    read, calls = _flaky([_http(618, "jwt:expired")] * 10)
    with pytest.raises(urllib.error.HTTPError):
        read_remote(read, "u", attempts=3, sleep=lambda s: None)
    assert len(calls) == 3
