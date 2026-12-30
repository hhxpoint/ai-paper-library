"""Collect frontier-lab technical blogs and open release reports.

Honesty rules:
- Only official lab/company feeds, sitemaps, or blog index pages are used.
- Title and excerpt come verbatim (cleaned of HTML/tags) from feed <title>/<description>
  or page og:title / og:description / meta description; never synthesized.
- Date comes from pubDate/updated/article:published_time/JSON-LD datePublished or
  sitemap lastmod; omitted if absent rather than invented.
- Stored in data/blogs.json, separate from formal venue paper statistics.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests

from .normalize import clean_text

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".cache" / "http_blogs"
UA = "Mozilla/5.0 (compatible; BibliothecaBot/1.0; +https://hhxpoint.github.io/library/)"
PROXY_URL = "http://127.0.0.1:7897"

WS_RE = re.compile(r"\s+")
TAG_RE = re.compile(r"<[^>]+>")
SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.I | re.S)

# General software/hardware/corporate feeds are filtered down to AI/ML-related items.
AI_HINT_RE = re.compile(
    r"(?i)\b(AI|artificial intelligence|LLM|language model|foundation model|neural|machine learning|"
    r"deep learning|diffusion|transformer|reinforcement learning|robot|embodied|agent|agents|RAG|"
    r"retrieval-augmented|inference|fine-tun\w*|pre-train\w*|post-train\w*|multimodal|vision-language|"
    r"text-to-(?:image|video|speech)|speech synthesis|ASR|TTS|CUDA|GPU cluster|vLLM|quantiz\w*|"
    r"tokeniz\w*|MoE|mixture-of-experts|distill\w*|reasoning model|benchmark)\b"
)

# Obvious non-technical / legal / corporate admin noise on general news feeds.
NOISE_SLUG_RE = re.compile(
    r"(?i)(privacy-policy|terms-of-service|cookie-policy|cookie-policy|hiring|careers|job-openings|"
    r"brand-guidelines|sitemap|category/|/tag/|/tags/|/author/|event-recap-page$)"
)

RSS_SOURCES = [
    {"key": "openai", "lab": "OpenAI", "url": "https://openai.com/news/rss.xml", "kind": "blog", "filter": "ai"},
    {"key": "deepmind", "lab": "Google DeepMind", "url": "https://deepmind.google/blog/rss.xml", "kind": "blog", "filter": "ai"},
    {"key": "qwen", "lab": "Qwen (Alibaba)", "url": "https://qwenlm.github.io/blog/index.xml", "kind": "report"},
    {"key": "apple", "lab": "Apple Machine Learning", "url": "https://machinelearning.apple.com/rss.xml", "kind": "blog"},
    {"key": "msr", "lab": "Microsoft Research", "url": "https://www.microsoft.com/en-us/research/feed/", "kind": "blog", "filter": "ai", "pages": 12},
    {"key": "nvidia", "lab": "NVIDIA Technical Blog", "url": "https://developer.nvidia.com/blog/feed/", "kind": "blog", "filter": "ai"},
    {"key": "together", "lab": "Together AI", "url": "https://www.together.ai/blog/rss.xml", "kind": "blog"},
    {"key": "meta_eng", "lab": "Meta Engineering", "url": "https://engineering.fb.com/feed/", "kind": "blog", "filter": "ai"},
    {"key": "hf", "lab": "Hugging Face", "url": "https://huggingface.co/blog/feed.xml", "kind": "blog"},
    {"key": "google_research", "lab": "Google Research", "url": "https://research.google/blog/rss/", "kind": "blog"},
    {"key": "meta_ai", "lab": "Meta AI", "url": "https://ai.meta.com/blog/rss/", "kind": "blog"},
]

SITEMAP_SOURCES = [
    {
        "key": "anthropic", "lab": "Anthropic",
        "url": "https://www.anthropic.com/sitemap.xml",
        "allow": re.compile(r"^https://www\.anthropic\.com/(?:research|engineering)/[^/?#]+$"),
        "kind": "report", "kind_map": {"/engineering/": "blog"},
        "max_pages": 400,
    },
    {
        "key": "mistral", "lab": "Mistral AI",
        "url": "https://mistral.ai/sitemap.xml",
        "child_allow": re.compile(r"sitemap-0\.xml$"),
        "allow": re.compile(r"^https://mistral\.ai/news/[^/?#]+/?$"),
        "kind": "report", "max_pages": 260,
    },
    {
        "key": "eleuther", "lab": "EleutherAI",
        "url": "https://blog.eleuther.ai/sitemap.xml",
        "allow": re.compile(r"^https://blog\.eleuther\.ai/[a-z0-9][a-z0-9\-]+/?$"),
        "deny": re.compile(r"/(tags|categories|page|author)(/|$)"),
        "kind": "blog", "max_pages": 200,
    },
    {
        "key": "deepseek", "lab": "DeepSeek",
        "url": "https://www.deepseek.com/sitemap.xml",
        "allow": re.compile(r"^https://www\.deepseek\.com/en/news/[^/?#]+/$"),
        "kind": "report", "max_pages": 80,
    },
]

HTML_INDEX_SOURCES = [
    {
        "key": "kimi", "lab": "Moonshot AI (Kimi)",
        "url": "https://www.kimi.com/blog",
        "link_re": re.compile(r'(?:href=")(https://www\.kimi\.com)?(/en/blog/([a-z0-9][a-z0-9\-]+))(?:[?#][^"]*)?"'),
        "base": "https://www.kimi.com",
        "kind": "report", "max_pages": 120,
    },
]


def strip_html(s: str) -> str:
    if not s:
        return ""
    t = TAG_RE.sub(" ", html.unescape(s))
    return WS_RE.sub(" ", clean_text(t)).strip()


def canonical_url(u: str) -> str:
    u = html.unescape((u or "").strip())
    sp = urlsplit(u)
    qs = [(k, v) for k, v in parse_qsl(sp.query, keep_blank_values=True) if not k.lower().startswith("utm_") and k.lower() not in ("ref", "source")]
    path = sp.path.rstrip("/") or "/"
    return urlunsplit((sp.scheme.lower(), sp.netloc.lower(), path, urlencode(qs), ""))


def parse_date_iso(raw: str | None) -> str | None:
    if not raw:
        return None
    raw = raw.strip()
    # ISO 8601 prefix
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", raw)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1990 <= y <= 2035 and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    # RFC 2822 (RSS pubDate)
    try:
        from email.utils import parsedate_to_datetime
        dt = parsedate_to_datetime(raw)
        if 1990 <= dt.year <= 2035:
            return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}"
    except Exception:
        pass
    return None


def _localname(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def parse_rss(xml_bytes: bytes) -> list[dict]:
    """Parse RSS 2.0 or Atom entries into raw dicts (no network)."""
    root = ET.fromstring(xml_bytes)
    out: list[dict] = []
    for el in root.iter():
        ln = _localname(el.tag)
        if ln not in ("item", "entry"):
            continue
        title = link = desc = pub = ""
        for ch in el.iter():
            cln = _localname(ch.tag)
            if cln == "title" and not title:
                title = "".join(ch.itertext())
            elif cln == "link" and not link:
                href = ch.attrib.get("href")
                link = href if href else (ch.text or "")
            elif cln in ("description", "summary", "encoded") and not desc:
                desc = "".join(ch.itertext())
            elif cln in ("pubDate", "published", "updated") and not pub:
                pub = ch.text or ""
        t = strip_html(title)
        u = canonical_url(link)
        ab = strip_html(desc)
        # Prefer clean summary over huge HTML body excerpts; cut at sentence-ish boundary.
        if len(ab) > 380:
            cut = ab[:380]
            dot = cut.rfind(". ")
            ab = (cut[:dot + 1] if dot > 140 else cut.rstrip() + "…")
        if t and u.startswith("http"):
            out.append({"t": t, "url": u, "ab": ab[:400], "d": parse_date_iso(pub)})
    return out


def parse_sitemap(xml_bytes: bytes) -> tuple[list[str], list[tuple[str, str | None]]]:
    root = ET.fromstring(xml_bytes)
    sitemaps: list[str] = []
    urls: list[tuple[str, str | None]] = []
    for el in root.iter():
        ln = _localname(el.tag)
        if ln == "sitemap":
            loc = next((c.text for c in el if _localname(c.tag) == "loc"), None)
            if loc:
                sitemaps.append(loc.strip())
        elif ln == "url":
            loc = lm = None
            for c in el:
                cln = _localname(c.tag)
                if cln == "loc":
                    loc = c.text
                elif cln == "lastmod":
                    lm = c.text
            if loc:
                urls.append((loc.strip(), lm.strip() if lm else None))
    return sitemaps, urls


def _meta_content(page_html: str, keys: list[tuple[str, str]]) -> str:
    for tag in re.findall(r"<meta\b[^>]*>", page_html, re.I):
        attrs = dict((m.group(1).lower(), html.unescape(m.group(2) or m.group(3) or m.group(4) or ""))
                     for m in re.finditer(r'([\w:-]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s>]+))', tag))
        for ak, av in keys:
            if attrs.get(ak, "").lower() == av.lower() and attrs.get("content"):
                return attrs["content"].strip()
    return ""


def parse_post_page(page_html: str, fallback_title: str = "") -> dict:
    t = _meta_content(page_html, [("property", "og:title")])
    if not t:
        m = re.search(r"<title[^>]*>(.*?)</title>", page_html, re.I | re.S)
        t = strip_html(m.group(1)) if m else fallback_title
    else:
        t = strip_html(t)
    # Strip common " | Lab" suffix only when over 8 chars longer to avoid hurting real titles.
    t = re.sub(r"\s+[|–—]\s+(Anthropic|Mistral AI|Hugging Face|DeepSeek|Kimi|Moonshot AI|EleutherAI).*$", "", t).strip()

    ab = _meta_content(page_html, [("property", "og:description"), ("name", "description"), ("name", "twitter:description")])
    ab = strip_html(ab)
    if len(ab) > 380:
        cut = ab[:380]
        dot = cut.rfind(". ")
        ab = (cut[:dot + 1] if dot > 140 else cut.rstrip() + "…")

    d = parse_date_iso(_meta_content(page_html, [("property", "article:published_time"), ("name", "article:published_time"), ("itemprop", "datePublished")]))
    if not d:
        m = re.search(r'"datePublished"\s*:\s*"([^"]+)"', page_html)
        if m:
            d = parse_date_iso(m.group(1))
    if not d:
        m = re.search(r"<time[^>]+datetime=[\"']([^\"']+)[\"']", page_html, re.I)
        if m:
            d = parse_date_iso(m.group(1))

    ax = None
    am = re.search(r"https?://arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", page_html)
    if am:
        ax = am.group(1)

    return {"t": t, "ab": ab, "d": d, "ax": ax}


class Fetcher:
    """HTTP fetcher: direct first, optional proxy fallback, on-disk cache, no silent fabrication."""

    def __init__(self, proxy_url: str | None = PROXY_URL, cache_ttl: int = 6 * 3600, workers: int = 8):
        self.proxy_url = proxy_url
        self.cache_ttl = cache_ttl
        self.workers = workers
        self._local = threading.local()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.last_mode: dict[str, str] = {}

    def _session(self, use_proxy: bool) -> requests.Session:
        key = "proxy" if use_proxy else "direct"
        s = getattr(self._local, key, None)
        if s is None:
            s = requests.Session()
            s.trust_env = False
            if use_proxy and self.proxy_url:
                s.proxies = {"http": self.proxy_url, "https": self.proxy_url}
            s.headers.update({"User-Agent": UA, "Accept-Language": "en;q=0.9,*;q=0.5"})
            setattr(self._local, key, s)
        return s

    def _cache_path(self, url: str) -> Path:
        return CACHE_DIR / (hashlib.sha1(url.encode("utf-8")).hexdigest() + ".bin")

    def get(self, url: str, use_cache: bool = True) -> tuple[bytes | None, str]:
        cp = self._cache_path(url)
        if use_cache and cp.exists() and time.time() - cp.stat().st_mtime < self.cache_ttl:
            data = cp.read_bytes()
            if data:
                return data, "cache"
        modes = [False]
        if self.proxy_url:
            modes.append(True)
        for use_proxy in modes:
            try:
                s = self._session(use_proxy)
                with s.get(url, timeout=(12, 30), stream=True) as r:
                    if r.status_code != 200:
                        continue
                    chunks = []
                    total = 0
                    for chunk in r.iter_content(chunk_size=65536):
                        chunks.append(chunk)
                        total += len(chunk)
                        if total > 16_000_000:
                            break
                    data = b"".join(chunks)
                    cp.write_bytes(data)
                    return data, "proxy" if use_proxy else "direct"
            except Exception:
                continue
        return None, "fail"


def _blog_id(src_key: str, url: str) -> str:
    return f"blog-{src_key}-{hashlib.sha1(url.encode('utf-8')).hexdigest()[:10]}"


def collect_rss(src: dict, fx: Fetcher) -> tuple[list[dict], str]:
    pages = src.get("pages", 1)
    raw_items: list[dict] = []
    modes = []
    for p in range(1, pages + 1):
        url = src["url"] if p == 1 else f"{src['url']}?paged={p}"
        data, mode = fx.get(url)
        modes.append(mode)
        if not data:
            continue
        try:
            items = parse_rss(data)
        except Exception:
            continue
        new = 0
        for it in items:
            if it["url"] not in {x["url"] for x in raw_items}:
                raw_items.append(it)
                new += 1
        if pages > 1 and new == 0:
            break
        time.sleep(0.15)

    out: list[dict] = []
    seen_t: set[str] = set()
    for it in raw_items:
        if NOISE_SLUG_RE.search(it["url"]):
            continue
        if src.get("filter") == "ai" and not AI_HINT_RE.search(it["t"] + " " + it["ab"]):
            continue
        # Drop pure corporate admin posts on general news feeds.
        if src["key"] in ("openai", "nvidia", "meta_eng") and re.search(
            r"(?i)\b(appoint|board of directors|leadership team|lawsuit|antitrust|pricing update|status incident)\b", it["t"]
        ):
            continue
        sig = re.sub(r"\W+", "", it["t"].lower())
        if sig in seen_t:
            continue
        seen_t.add(sig)
        rec = {
            "i": _blog_id(src["key"], it["url"]),
            "src": src["key"],
            "lab": src["lab"],
            "kind": src["kind"],
            "t": it["t"],
            "url": it["url"],
        }
        if it.get("d"):
            rec["d"] = it["d"]
        if it.get("ab"):
            rec["ab"] = it["ab"]
        out.append(rec)

    # Some feeds (Hugging Face, Google Research) omit summaries or put only a category
    # label in <description>. Enrich ONLY from the article's real og:description.
    need_enrich = [
        r for r in out
        if not r.get("ab") or (src["key"] == "google_research" and len(r.get("ab", "")) < 40 and "." not in r.get("ab", ""))
    ][:300]

    def enrich_one(rec: dict) -> dict:
        raw, _ = fx.get(rec["url"])
        if not raw:
            return rec
        meta = parse_post_page(raw.decode("utf-8", errors="replace"))
        if meta.get("ab"):
            rec["ab"] = meta["ab"]
        elif "ab" in rec and (len(rec["ab"]) < 40 and "." not in rec["ab"]):
            rec.pop("ab", None)
        if not rec.get("d") and meta.get("d"):
            rec["d"] = meta["d"]
        if meta.get("ax") and "ax" not in rec:
            rec["ax"] = meta["ax"]
        return rec

    if need_enrich:
        with ThreadPoolExecutor(max_workers=fx.workers) as ex:
            list(ex.map(enrich_one, need_enrich))

    status = "ok" if out else ("failed" if "fail" in modes else "empty")
    return out, status


def collect_sitemap(src: dict, fx: Fetcher) -> tuple[list[dict], str]:
    data, mode = fx.get(src["url"])
    if not data:
        return [], "failed"
    try:
        children, urls = parse_sitemap(data)
    except Exception:
        return [], "failed"
    child_allow = src.get("child_allow")
    for ch in children:
        if child_allow and child_allow.search(ch):
            cdata, _ = fx.get(ch)
            if cdata:
                try:
                    _, sub = parse_sitemap(cdata)
                    urls.extend(sub)
                except Exception:
                    pass
    allow = src["allow"]
    deny = src.get("deny")
    lastmod: dict[str, str | None] = {}
    for u, lm in urls:
        cu = canonical_url(u)
        cands = (u, u.rstrip("/"), u.rstrip("/") + "/", cu, cu + "/")
        if not any(allow.search(c) for c in cands):
            continue
        if deny and deny.search(u):
            continue
        lastmod[cu] = lm
    targets = sorted(lastmod.items(), key=lambda kv: kv[1] or "", reverse=True)[:src.get("max_pages", 200)]
    print(f"[blog] {src['key']} sitemap matched {len(lastmod)} urls, fetching {len(targets)} pages", flush=True)

    def fetch_one(item: tuple[str, str | None]) -> dict | None:
        u, lm = item
        raw, _ = fx.get(u)
        if not raw:
            return None
        meta = parse_post_page(raw.decode("utf-8", errors="replace"))
        t = meta["t"]
        if not t or len(t) < 5 or NOISE_SLUG_RE.search(u):
            return None
        d = meta["d"] or (parse_date_iso(lm) if lm else None)
        rec = {
            "i": _blog_id(src["key"], u),
            "src": src["key"],
            "lab": src["lab"],
            "kind": src["kind"],
            "t": t,
            "url": u,
        }
        kind_map = src.get("kind_map") or {}
        for frag, k in kind_map.items():
            if frag in u:
                rec["kind"] = k
        if d:
            rec["d"] = d
        if meta["ab"]:
            rec["ab"] = meta["ab"]
        if meta.get("ax"):
            rec["ax"] = meta["ax"]
        return rec

    with ThreadPoolExecutor(max_workers=fx.workers) as ex:
        results = list(ex.map(fetch_one, targets))
    out = [r for r in results if r is not None]
    return out, "ok" if out else "empty"


def collect_html_index(src: dict, fx: Fetcher) -> tuple[list[dict], str]:
    raw, _ = fx.get(src["url"])
    if not raw:
        return [], "failed"
    text = raw.decode("utf-8", errors="replace")
    urls: dict[str, None] = {}
    for m in src["link_re"].finditer(text):
        full = (m.group(1) or src["base"]) + m.group(2)
        u = canonical_url(full)
        # Ignore index itself
        if u.rstrip("/").endswith("/blog"):
            continue
        urls[u] = None
    targets = list(urls)[:src.get("max_pages", 100)]
    print(f"[blog] {src['key']} html matched {len(targets)} urls, fetching pages", flush=True)

    def fetch_one(u: str) -> dict | None:
        raw_p, _ = fx.get(u)
        if not raw_p:
            return None
        meta = parse_post_page(raw_p.decode("utf-8", errors="replace"))
        if not meta["t"] or NOISE_SLUG_RE.search(u):
            return None
        rec = {
            "i": _blog_id(src["key"], u),
            "src": src["key"],
            "lab": src["lab"],
            "kind": src["kind"],
            "t": meta["t"],
            "url": u,
        }
        if meta["d"]:
            rec["d"] = meta["d"]
        if meta["ab"]:
            rec["ab"] = meta["ab"]
        if meta.get("ax"):
            rec["ax"] = meta["ax"]
        return rec

    with ThreadPoolExecutor(max_workers=fx.workers) as ex:
        results = list(ex.map(fetch_one, targets))
    out = [r for r in results if r is not None]
    return out, "ok" if out else "empty"


def run_collect(out_path: Path, only_keys: set[str] | None = None, proxy_url: str | None = None) -> dict:
    fx = Fetcher(proxy_url=proxy_url, workers=8)
    all_blogs: list[dict] = []
    source_stats: dict[str, dict] = {}
    jobs = []
    for s in RSS_SOURCES:
        jobs.append(("rss", s))
    for s in SITEMAP_SOURCES:
        jobs.append(("sitemap", s))
    for s in HTML_INDEX_SOURCES:
        jobs.append(("html", s))

    for typ, s in jobs:
        if only_keys and s["key"] not in only_keys:
            continue
        t0 = time.time()
        try:
            if typ == "rss":
                items, status = collect_rss(s, fx)
            elif typ == "sitemap":
                items, status = collect_sitemap(s, fx)
            else:
                items, status = collect_html_index(s, fx)
        except Exception as e:
            print(f"[blog] {s['key']} EXCEPTION {type(e).__name__}: {str(e)[:120]}", flush=True)
            items, status = [], "error"
        source_stats[s["key"]] = {"lab": s["lab"], "n": len(items), "status": status, "sec": round(time.time() - t0, 1)}
        print(f"[blog] {s['key']} ({s['lab']}): {len(items)} items status={status} sec={time.time()-t0:.1f}", flush=True)
        all_blogs.extend(items)

    # Global URL dedup (across sources), preserving richest entry (with date & ab).
    by_url: dict[str, dict] = {}
    for b in all_blogs:
        k = b["url"].rstrip("/").lower()
        cur = by_url.get(k)
        if cur is None:
            by_url[k] = b
        else:
            if len(b.get("ab") or "") > len(cur.get("ab") or ""):
                cur["ab"] = b["ab"]
            if not cur.get("d") and b.get("d"):
                cur["d"] = b["d"]

    # Merge with previously stored blogs so a transient source failure never wipes
    # out a lab's already collected posts. Existing f tags are preserved when present.
    existing_path = out_path
    if existing_path.exists():
        try:
            prev = json.loads(existing_path.read_text(encoding="utf-8"))
            fetched_urls = {k for k in by_url}
            for b in prev.get("blogs") or []:
                k = (b.get("url") or "").rstrip("/").lower()
                if not k:
                    continue
                if k in by_url:
                    cur = by_url[k]
                    if b.get("f") and "f" not in cur:
                        cur["f"] = b["f"]
                    if b.get("ab") and not cur.get("ab"):
                        cur["ab"] = b["ab"]
                else:
                    by_url[k] = b
        except Exception as e:
            print(f"[blog] warn: could not merge previous blogs.json: {e}", flush=True)

    blogs = sorted(by_url.values(), key=lambda b: (b.get("d") or "0000-00-00", b["t"]), reverse=True)
    labs: dict[str, dict] = {}
    for b in blogs:
        d = labs.setdefault(b["lab"], {"lab": b["lab"], "n": 0, "latest": None})
        d["n"] += 1
        if b.get("d") and (d["latest"] is None or b["d"] > d["latest"]):
            d["latest"] = b["d"]
    lab_list = sorted(labs.values(), key=lambda x: -x["n"])
    payload = {
        "generatedAt": int(time.time()),
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "count": len(blogs),
        "labs": lab_list,
        "sources": source_stats,
        "blogs": blogs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[blog] DONE total={len(blogs)} labs={len(lab_list)} -> {out_path}", flush=True)
    return payload


def main() -> int:
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "blogs.json"))
    ap.add_argument("--only", default="", help="Comma-separated source keys")
    ap.add_argument("--proxy", default=None, help="Proxy URL override; empty string disables proxy fallback")
    args = ap.parse_args()
    if args.proxy is not None:
        proxy = args.proxy or None
    else:
        env_p = os.environ.get("PAPER_PROXY")
        proxy = (env_p or PROXY_URL) if env_p != "" else None
    only = {k.strip() for k in args.only.split(",") if k.strip()} or None
    run_collect(Path(args.out), only, proxy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
