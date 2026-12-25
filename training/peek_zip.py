"""List a remote ZIP without downloading it: python -m training.peek_zip URL [URL ...]"""
import io
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from urllib.request import Request, urlopen


class Remote(io.RawIOBase):
    """Seekable HTTPS file read by ranges, one megabyte at a time."""

    def __init__(self, url, block=1 << 20):
        self.url, self.block, self.pos, self.cache = url, block, 0, {}
        with urlopen(Request(url, method="HEAD"), timeout=60) as reply:
            self.size = int(reply.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def _load(self, index):
        start = index * self.block
        request = Request(self.url, headers={"Range": f"bytes={start}-{min(self.size, start + self.block) - 1}"})
        for wait in (2, 5, 15, 30, 60, None):
            try:
                with urlopen(request, timeout=60) as reply:
                    if reply.status != 206:
                        raise RuntimeError("Server ignores ranges")
                    part = reply.read()
                if len(part) == min(self.size, start + self.block) - start:
                    return part
                raise OSError("Short reply")
            except (OSError, HTTPException):
                if wait is None:
                    raise
                time.sleep(wait)

    def _get(self, index):
        if index not in self.cache:
            part = self._load(index)
            if len(self.cache) >= 8:
                self.cache.pop(next(iter(self.cache)))
            self.cache[index] = part
        return self.cache[index]

    def prefetch(self, spans, workers=3):
        """Load all blocks of the byte spans over a few connections, replacing the cache."""
        wanted = sorted({k for start, end in spans for k in range(start // self.block, min(end, self.size - 1) // self.block + 1)})
        with ThreadPoolExecutor(workers) as pool:
            self.cache = dict(zip(wanted, pool.map(lambda k: self.cache.get(k) or self._load(k), wanted), strict=True))

    def read(self, count=-1):
        end = self.size if count < 0 else min(self.size, self.pos + count)
        parts = []
        while self.pos < end:
            index, shift = divmod(self.pos, self.block)
            part = self._get(index)[shift:shift + end - self.pos]
            parts.append(part)
            self.pos += len(part)
        return b"".join(parts)


if __name__ == "__main__":
    for url in sys.argv[1:]:
        remote = Remote(url)
        with zipfile.ZipFile(remote) as archive:
            files = [i for i in archive.infolist() if not i.is_dir()]
            print(url.rsplit("/", 1)[1], f"{remote.size / 1e6:.0f} MB,", len(files), "files")
            kinds = Counter(("/".join(i.filename.split("/")[:-1]), i.filename.rsplit(".", 1)[-1].lower()) for i in files)
            for (folder, kind), count in sorted(kinds.items())[:40]:
                print(f"  {folder} .{kind} {count}")
            for i in files:
                if "license" in i.filename.lower() or "readme" in i.filename.lower():
                    print("  ---", i.filename, "\n", archive.read(i).decode("utf8", "replace")[:700])
