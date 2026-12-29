"""Serve the predictions pages' JSON from one zip file (see docs/predictions.md).

In production $RUNITBACK_PREDICTIONS is a single object in a mounted Cloud Storage bucket. One
object keeps the bucket inside Cloud Storage's free operations: a refresh is one write instead of
one per page file, and a page view costs no bucket request at all, since the archive is held in
memory (compressed, about 45 MB) and only checked for a new version every few minutes.
"""
from __future__ import annotations

import io
import logging
import mimetypes
import threading
import time
import zipfile
from pathlib import Path

from starlette.requests import Request
from starlette.responses import Response

log = logging.getLogger(__name__)


class PredictionsArchive:
    """ASGI app serving the members of the zip at ``path``, reloaded when the file changes.

    ``path`` is looked at no more than once every ``check_seconds``. While it is missing, requests
    get a 404 (the pages say no data was published); if a new version can't be read, the last good
    one stays.
    """

    def __init__(self, path: str | Path, check_seconds: float = 300):
        self.path = Path(path)
        self.check_seconds = check_seconds
        self._lock = threading.Lock()
        self._zip: zipfile.ZipFile | None = None
        self._version: tuple[int, int] | None = None
        self._checked: float | None = None

    def archive(self) -> zipfile.ZipFile | None:
        with self._lock:
            now = time.monotonic()
            if self._checked is None or now - self._checked >= self.check_seconds:
                self._checked = now
                self._reload()
            return self._zip

    def _reload(self) -> None:
        try:
            stat = self.path.stat()
            version = (stat.st_mtime_ns, stat.st_size)
            if version != self._version:
                self._zip = zipfile.ZipFile(io.BytesIO(self.path.read_bytes()))
                self._version = version
                log.info("predictions: loaded %s (%d bytes)", self.path, stat.st_size)
        except (OSError, zipfile.BadZipFile):
            log.warning("predictions: could not read %s", self.path, exc_info=True)

    def response(self, request: Request) -> Response:
        if request.method not in ("GET", "HEAD"):
            return Response("Method Not Allowed", 405)
        archive = self.archive()
        # the path below the mount point
        name = request.scope["path"].removeprefix(request.scope.get("root_path", "")).lstrip("/")
        try:
            if archive is None or not name or name.endswith("/"):
                raise KeyError(name)
            info = archive.getinfo(name)
        except KeyError:
            return Response("Not Found", 404)
        etag = f'"{info.CRC:08x}-{info.file_size:x}"'
        sent = [t.strip().removeprefix("W/") for t in request.headers.get("if-none-match", "").split(",")]
        if etag in sent or "*" in sent:
            return Response(status_code=304, headers={"etag": etag})
        media_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
        return Response(archive.read(info), media_type=media_type, headers={"etag": etag})

    async def __call__(self, scope, receive, send) -> None:
        import anyio

        response = await anyio.to_thread.run_sync(self.response, Request(scope))
        await response(scope, receive, send)
