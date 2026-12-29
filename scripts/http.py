"""HTTP transport with hard wall-clock deadlines, proxy fallback, disk cache, and parallel Range downloads."""
from __future__ import annotations

import hashlib
import json
import os
import random
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode, urlparse

import requests

CHROME_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
# Hosts whose direct connection from CN dev machine is heavily throttled (~20KB/s);
# when a local proxy exists we use it first. On GitHub Actions local_proxy is None -> direct.
PROXY_FIRST_HOSTS = {
    "api.github.com",
    "github.com",
    "raw.githubusercontent.com",
    "media.githubusercontent.com",
    "objects.githubusercontent.com",
    "codeload.github.com",
    "huggingface.co",
    "hf-mirror.com",
    "iclr.cc",
    "neurips.cc",
    "icml.cc",
    "cvpr.thecvf.com",
    "iccv.thecvf.com",
    "eccv.ecva.net",
}
LOCAL_PROXY_CANDIDATES = ["http://127.0.0.1:7897", "http://127.0.0.1:7890", "http://127.0.0.1:10809"]

_thread_local = threading.local()


def _session() -> requests.Session:
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": CHROME_UA, "Accept-Language": "en-US,en;q=0.9"})
        adapter = requests.adapters.HTTPAdapter(pool_connections=48, pool_maxsize=48, max_retries=0)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _thread_local.session = s
    return s


def _detect_local_proxy() -> Optional[str]:
    explicit = os.environ.get("PAPER_PROXY")
    if explicit is not None:
        return explicit.strip() or None
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return None
    for url in LOCAL_PROXY_CANDIDATES:
        p = urlparse(url)
        try:
            with socket.create_connection((p.hostname or "127.0.0.1", p.port or 7897), timeout=0.25):
                return url
        except OSError:
            continue
    return None


class FetchError(RuntimeError):
    pass


class HttpClient:
    def __init__(self, cache_dir: str | Path = ".cache/http", cache_ttl: float = 86400.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_ttl = cache_ttl
        self.local_proxy = _detect_local_proxy()
        self.stats = {"hits": 0, "fetches": 0, "range_downloads": 0, "errors": 0}
        self._stats_lock = threading.Lock()

    def _proxy_order(self, url: str, prefer: Optional[str] = None) -> list[Optional[str]]:
        host = (urlparse(url).hostname or "").lower()
        direct = None
        p = self.local_proxy
        if prefer == "direct":
            order = [direct, p]
        elif prefer == "proxy":
            order = [p, direct]
        elif host in PROXY_FIRST_HOSTS:
            order = [p, direct]
        else:
            order = [direct, p]
        out: list[Optional[str]] = []
        for item in order:
            if item not in out:
                out.append(item)
        return out or [None]

    @staticmethod
    def _proxies(proxy: Optional[str]):
        return {"http": proxy, "https": proxy} if proxy else None

    def _cache_paths(self, url: str, headers_key: str) -> tuple[Path, Path]:
        h = hashlib.sha256(f"{url}\n{headers_key}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"{h}.bin", self.cache_dir / f"{h}.json"

    def _do_request(
        self,
        url: str,
        req_headers: dict,
        proxy: Optional[str],
        timeout: tuple[float, float],
        deadline: float,
        expected_status: tuple[int, ...],
    ) -> tuple[int, bytes, dict]:
        r = _session().get(
            url, headers=req_headers, timeout=timeout, proxies=self._proxies(proxy), stream=True
        )
        try:
            if r.status_code not in expected_status:
                return r.status_code, b"", {}
            chunks: list[bytes] = []
            t_start = time.monotonic()
            for c in r.iter_content(chunk_size=262144):
                if c:
                    chunks.append(c)
                if time.monotonic() - t_start > deadline:
                    raise FetchError(f"hard deadline {deadline}s exceeded for {url} (got {sum(len(x) for x in chunks)}B)")
            return r.status_code, b"".join(chunks), dict(r.headers)
        finally:
            r.close()

    def get_bytes(
        self,
        url: str,
        *,
        headers: Optional[dict] = None,
        timeout: tuple[float, float] = (8, 30),
        deadline: float = 120.0,
        ttl: Optional[float] = None,
        use_cache: bool = True,
        prefer: Optional[str] = None,
        expected_status: tuple[int, ...] = (200,),
        retries: int = 3,
        params: Optional[dict] = None,
    ) -> bytes:
        req_headers = dict(headers or {})
        if params:
            sep = "&" if "?" in url else "?"
            url = url + sep + urlencode(params, doseq=True)
        headers_key = json.dumps(sorted(req_headers.items()))
        body_path, meta_path = self._cache_paths(url, headers_key)
        eff_ttl = self.cache_ttl if ttl is None else ttl
        if use_cache and eff_ttl > 0 and body_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if time.time() - meta.get("ts", 0) < eff_ttl and meta.get("status") in expected_status:
                    with self._stats_lock:
                        self.stats["hits"] += 1
                    return body_path.read_bytes()
            except Exception:
                pass

        errors: list[str] = []
        order = self._proxy_order(url, prefer=prefer)
        for idx_p, proxy in enumerate(order):
            # More retries on the primary route, fewer on fallback
            proxy_retries = retries if idx_p == 0 else max(1, retries - 1)
            for attempt in range(proxy_retries):
                try:
                    status, data, resp_headers = self._do_request(
                        url, req_headers, proxy, timeout, deadline, expected_status
                    )
                    if status in expected_status:
                        if use_cache and eff_ttl != 0:
                            tmp = body_path.with_suffix(f".{threading.get_ident()}.tmp")
                            tmp.write_bytes(data)
                            os.replace(tmp, body_path)
                            meta_path.write_text(
                                json.dumps({
                                    "url": url, "status": status, "ts": time.time(),
                                    "content_type": resp_headers.get("Content-Type", ""),
                                    "bytes": len(data), "proxy": bool(proxy),
                                }),
                                encoding="utf-8",
                            )
                        with self._stats_lock:
                            self.stats["fetches"] += 1
                        return data
                    errors.append(f"{url} proxy={bool(proxy)} status={status}")
                    if status in (400, 401, 404, 410):
                        break
                except (requests.RequestException, FetchError, OSError) as exc:
                    errors.append(f"{url} proxy={bool(proxy)} att={attempt}: {type(exc).__name__} {str(exc)[:120]}")
                time.sleep(min(5.0, 1.0 * (2 ** attempt)) + random.uniform(0, 0.4))

        with self._stats_lock:
            self.stats["errors"] += 1
        if use_cache and body_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("status") in expected_status:
                    return body_path.read_bytes()
            except Exception:
                pass
        raise FetchError(" | ".join(errors[-6:]))

    def get_text(self, url: str, **kw) -> str:
        data = self.get_bytes(url, **kw)
        return data.decode("utf-8", errors="replace")

    def get_json(self, url: str, **kw):
        return json.loads(self.get_text(url, **kw))

    def github_raw(self, repo: str, path: str, ref: str = "main", **kw) -> bytes:
        kw.setdefault("prefer", "proxy")
        kw.setdefault("ttl", 86400 * 7)
        kw.setdefault("timeout", (10, 40))
        kw.setdefault("deadline", 120)
        kw.setdefault("retries", 3)
        raw_url = f"https://raw.githubusercontent.com/{repo}/{ref}/{path}"
        try:
            data = self.get_bytes(raw_url, **kw)
            if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
                media_url = f"https://media.githubusercontent.com/media/{repo}/{ref}/{path}"
                return self.get_bytes(media_url, **kw)
            return data
        except Exception:
            media_url = f"https://media.githubusercontent.com/media/{repo}/{ref}/{path}"
            try:
                return self.get_bytes(media_url, **kw)
            except Exception:
                url = f"https://api.github.com/repos/{repo}/contents/{path}"
                kw.pop("prefer", None)
                return self.get_bytes(
                    url,
                    headers={"Accept": "application/vnd.github.raw", "X-GitHub-Api-Version": "2022-11-28"},
                    prefer="proxy",
                    **kw,
                )

    def github_lfs_raw(self, repo: str, path: str, ref: str = "main") -> bytes:
        media_url = f"https://media.githubusercontent.com/media/{repo}/{ref}/{path}"
        errors = []
        try:
            return self.get_bytes(media_url, timeout=(12, 40), deadline=180, ttl=86400, prefer="proxy", retries=3)
        except FetchError as e:
            errors.append(str(e))
        for mirror in (
            f"https://hf-mirror.com/datasets/papercopilot/paperlists/resolve/{ref}/{path}",
            f"https://raw.githubusercontent.com/{repo}/{ref}/{path}",
        ):
            try:
                return self.get_bytes(mirror, timeout=(10, 40), deadline=150, ttl=86400, prefer="proxy", retries=2)
            except FetchError as e:
                errors.append(str(e))
        raise FetchError("LFS fetch failed: " + " | ".join(errors))

    def ranged_download(self, url: str, *, chunk_mb: int = 2, workers: int = 12, ttl: float = 43200, deadline_per_chunk: float = 60.0) -> bytes:
        """Parallel Range downloader for large static files with strict status and length checks."""
        total = None
        accepts_ranges = False
        for proxy in self._proxy_order(url):
            try:
                code, body, hdrs = self._do_request(url, {"Range": "bytes=0-1023"}, proxy, (6, 15), 20, (200, 206))
                if code == 206:
                    cr = hdrs.get("Content-Range") or hdrs.get("content-range") or ""
                    if "/" in cr:
                        total = int(cr.rsplit("/", 1)[1])
                        accepts_ranges = True
                break
            except Exception:
                continue

        key_headers = json.dumps(["__assembled_range__"])
        body_path, meta_path = self._cache_paths(url, key_headers)
        if body_path.exists() and meta_path.exists() and ttl > 0:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if time.time() - meta.get("ts", 0) < ttl and (total is None or meta.get("bytes") == total):
                    with self._stats_lock:
                        self.stats["hits"] += 1
                    return body_path.read_bytes()
            except Exception:
                pass

        if not accepts_ranges or not total or total < 4 * 1024 * 1024:
            return self.get_bytes(url, timeout=(10, 40), deadline=240, ttl=ttl, use_cache=True)

        chunk = chunk_mb * 1024 * 1024
        ranges = [(start, min(total - 1, start + chunk - 1)) for start in range(0, total, chunk)]

        def fetch_one(lo: int, hi: int) -> bytes:
            expected = hi - lo + 1
            last_err = ""
            for proxy in self._proxy_order(url):
                for attempt in range(3):
                    try:
                        code, data, _ = self._do_request(
                            url, {"Range": f"bytes={lo}-{hi}"}, proxy, (8, 25), deadline_per_chunk, (206,)
                        )
                        if len(data) == expected:
                            return data
                        last_err = f"len={len(data)} expected={expected}"
                    except Exception as exc:
                        last_err = f"{type(exc).__name__}: {str(exc)[:100]}"
                    time.sleep(0.8 * (attempt + 1))
            raise FetchError(f"Range {lo}-{hi} failed: {last_err}")

        parts: list[bytes | None] = [None] * len(ranges)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fetch_one, lo, hi): i for i, (lo, hi) in enumerate(ranges)}
            for fut in as_completed(futs):
                parts[futs[fut]] = fut.result()

        assembled = b"".join(p for p in parts if p is not None)
        if len(assembled) != total:
            raise FetchError(f"Assembled length mismatch {len(assembled)} != {total} for {url}")
        tmp = body_path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_bytes(assembled)
        os.replace(tmp, body_path)
        meta_path.write_text(json.dumps({"url": url, "ts": time.time(), "bytes": total, "assembled": True}), encoding="utf-8")
        with self._stats_lock:
            self.stats["range_downloads"] += 1
        return assembled
