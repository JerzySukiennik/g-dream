"""Read a remote tar member by member without storing it: an HTTP body that reconnects with a Range request where it broke off, fed to tarfile in stream mode."""

import os
import tarfile
import time

import requests


class HttpStream:
    def __init__(self, url, retries=40):
        self.url, self.retries = url, retries
        self.pos, self.total, self.fails, self.breaks, self.resp = 0, None, 0, 0, None

    def _open(self):
        headers = {"Range": f"bytes={self.pos}-"} if self.pos else {}
        resp = requests.get(self.url, headers=headers, stream=True, timeout=(30, 180))
        if resp.status_code in (401, 403, 404):
            raise FileNotFoundError(f"{self.url}: HTTP {resp.status_code}")
        resp.raise_for_status()
        if self.pos and resp.status_code != 206:
            raise IOError("server ignored the Range request")
        if self.total is None and resp.headers.get("Content-Length"):
            self.total = self.pos + int(resp.headers["Content-Length"])
        self.resp = resp

    def read(self, n=-1):
        if n is None or n < 0:
            n = 1 << 20
        out = bytearray()
        while len(out) < n:
            try:
                if self.resp is None:
                    self._open()
                chunk = self.resp.raw.read(n - len(out))
            except FileNotFoundError:
                raise
            except Exception:
                chunk = None
            if chunk:
                out += chunk
                self.pos += len(chunk)
                self.fails = 0
                continue
            if chunk == b"" and (self.total is None or self.pos >= self.total):
                break
            self.fails += 1
            if self.fails > self.retries:
                raise IOError(f"{self.url}: gave up at byte {self.pos}")
            self.close()
            self.breaks += 1
            if self.breaks <= 20 or self.breaks % 50 == 0:
                print(f"stream break {self.breaks} at byte {self.pos:,}, reconnecting", flush=True)
            time.sleep(min(60, 2 ** min(self.fails, 6)))
        return bytes(out)

    def close(self):
        if self.resp is not None:
            try:
                self.resp.close()
            except Exception:
                pass
            self.resp = None


def tar_members(url):
    stream = HttpStream(url)
    try:
        with tarfile.open(fileobj=stream, mode="r|") as tf:
            for member in tf:
                if member.isfile():
                    yield member.name, tf.extractfile(member).read()
    finally:
        stream.close()


def download(url, path):
    stream = HttpStream(url)
    try:
        with open(path + ".part", "wb") as f:
            while True:
                chunk = stream.read(1 << 22)
                if not chunk:
                    break
                f.write(chunk)
    finally:
        stream.close()
    if stream.total is not None and stream.pos != stream.total:
        raise IOError(f"{url}: got {stream.pos} bytes of {stream.total}")
    os.replace(path + ".part", path)
