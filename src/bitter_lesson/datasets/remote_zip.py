"""Stdlib-only HTTP Range remote ZIP reader for selective Zenodo downloads."""

from __future__ import annotations

import io
import time
import urllib.request
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager


class HTTPSeekableFile(io.IOBase):
    """Random-access read-only file backed by HTTP Byte-Range requests."""

    def __init__(self, url: str, user_agent: str = "bitter-lesson-plant-seg/1.0") -> None:
        self.url = url
        self.user_agent = user_agent
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": user_agent})
        with urllib.request.urlopen(req, timeout=25) as resp:
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = max(0, min(self.size, offset))
        elif whence == io.SEEK_CUR:
            self.pos = max(0, min(self.size, self.pos + offset))
        elif whence == io.SEEK_END:
            self.pos = max(0, min(self.size, self.size + offset))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int | None = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        end = self.size - 1 if (n is None or n < 0) else min(self.size - 1, self.pos + n - 1)
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    self.url,
                    headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": self.user_agent},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                self.pos += len(data)
                return data
            except Exception as err:
                last_err = err
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"HTTP Range read failed at {self.pos}-{end} for {self.url}: {last_err}")


@contextmanager
def open_remote_zip(url: str) -> Iterator[zipfile.ZipFile]:
    """Open a remote ZIP archive via HTTP Range requests without downloading the whole archive."""
    fh = HTTPSeekableFile(url)
    try:
        with zipfile.ZipFile(fh, "r") as zf:
            yield zf
    finally:
        fh.close()
