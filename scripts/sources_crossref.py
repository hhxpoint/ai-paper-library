"""Crossref sources: AAAI annual cursor crawl and persistent title->DOI cache."""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from .http import HttpClient
from .normalize import clean_text, norm_title, normalize_award_label

CR_API = "https://api.crossref.org/works"
MAILTO = "paper-library@hhxpoint.github.io"


def _cr_authors(item: dict) -> str:
    names = []
    for a in item.get("author") or []:
        given = clean_text(a.get("given") or "")
        family = clean_text(a.get("family") or "")
        full = clean_text(a.get("name") or "") or f"{given} {family}".strip()
        if full:
            names.append(full)
    return "; ".join(names)


def _cr_pdf(item: dict) -> Optional[str]:
    for l in item.get("link") or []:
        if l.get("content-type") == "application/pdf" and l.get("URL"):
            return l["URL"]
    return None


def _jats_clean(ab: Optional[str]) -> Optional[str]:
    if not ab:
        return None
    t = clean_text(ab)
    # Strip Crossref boilerplate copyright/license tail only if huge? Keep honest full abstract.
    return t[:1800] if t else None


def fetch_aaai_year(http: HttpClient, year: int, vol: int, cache_dir: str | Path = "cache/aaai", refresh: bool = False) -> list[dict]:
    """Fetch AAAI main proceedings papers via Crossref prefix 10.1609 cursor pagination (cached per year)."""
    cache_path = Path(cache_dir) / f"{year}.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Historical years are immutable once complete -> reuse cache unless refresh requested
    if cache_path.exists() and not refresh:
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if data.get("year") == year and data.get("complete") and len(data.get("papers", [])) > 0:
                return data["papers"]
        except Exception:
            pass

    pattern = re.compile(rf"^10\.1609/aaai\.v{vol}i\d+\.\d+$")
    cursor = "*"
    seen_doi: set[str] = set()
    out: list[dict] = []
    max_pages = 30
    for page in range(max_pages):
        params = {
            "filter": f"prefix:10.1609,from-pub-date:{year}-01-01,until-pub-date:{year}-12-31",
            "rows": 1000,
            "cursor": cursor,
            "mailto": MAILTO,
            "select": "DOI,title,author,link,abstract",
        }
        obj = None
        last_err = None
        for attempt in range(4):
            try:
                obj = http.get_json(CR_API, params=params, prefer="proxy", timeout=(10, 40), deadline=90, ttl=0, use_cache=False, retries=3)
                break
            except Exception as e:
                last_err = e
                time.sleep(4 * (attempt + 1))
        if obj is None:
            raise last_err or RuntimeError("Crossref cursor page failed")
        msg = obj.get("message", {})
        items = msg.get("items", [])
        if not items:
            break
        for it in items:
            doi = (it.get("DOI") or "").lower()
            if not pattern.match(doi) or doi in seen_doi:
                continue
            seen_doi.add(doi)
            titles = it.get("title") or []
            title = clean_text(titles[0] if titles else "")
            if not title:
                continue
            ojs_id = doi.rsplit(".", 1)[-1]
            page_url = f"https://ojs.aaai.org/index.php/AAAI/article/view/{ojs_id}"
            pdf_url = _cr_pdf(it) or f"https://ojs.aaai.org/index.php/AAAI/article/download/{ojs_id}"
            # Strip trailing trailing dot sometimes added by OJS title field? Keep clean text.
            rec = {
                "t": title,
                "a": _cr_authors(it),
                "ab": _jats_clean(it.get("abstract")),
                "p": "Main",
                "url": page_url,
                "pdf": pdf_url,
                "doi": doi,
            }
            out.append(rec)
        next_cursor = msg.get("next-cursor")
        if not next_cursor or next_cursor == cursor or len(items) < 1000:
            break
        cursor = next_cursor

    payload = {
        "year": year,
        "volume": vol,
        "complete": True,
        "count": len(out),
        "fetchedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "papers": out,
    }
    if out:
        tmp = cache_path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        import os
        os.replace(tmp, cache_path)
    return out


class TitleDOICache:
    """Persistent exact-title DOI lookup cache (git-tracked) so daily runs only query new titles."""

    def __init__(self, cache_path: str | Path = "cache/title_doi.json", http: Optional[HttpClient] = None):
        self.path = Path(cache_path)
        self.http = http or HttpClient()
        self.lock = threading.Lock()
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self.data = {}
        else:
            self.data = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".tmp.{threading.get_ident()}.json")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8")
        import os
        os.replace(tmp, self.path)

    ACM_VENUES = {"kdd", "www", "acmmm", "siggraph"}

    def _lookup_one(self, key: str, title: str, venue_id: str = "") -> tuple[str, Optional[dict], bool]:
        """Return (key, value_or_None, completed). completed=False on transient errors so we never cache fake misses."""
        params = {
            "query.bibliographic": title,
            "rows": 4,
            "mailto": MAILTO,
            "select": "DOI,title,link,type",
        }
        if venue_id in self.ACM_VENUES:
            params["filter"] = "prefix:10.1145"
        for attempt in range(2):
            try:
                obj = self.http.get_json(
                    CR_API,
                    params=params,
                    prefer="proxy",
                    timeout=(6, 18),
                    deadline=35,
                    use_cache=False,
                    ttl=0,
                    retries=2,
                )
                if not isinstance(obj, dict) or "message" not in obj:
                    raise RuntimeError("Crossref non-message response")
                nt = norm_title(title)
                for it in obj.get("message", {}).get("items", []):
                    cand_titles = it.get("title") or []
                    if not cand_titles:
                        continue
                    if norm_title(cand_titles[0]) != nt or not nt:
                        continue
                    doi = (it.get("DOI") or "").lower()
                    if not doi or not doi.startswith("10."):
                        continue
                    return key, {"doi": doi, "pdf": _cr_pdf(it), "title": clean_text(cand_titles[0])}, True
                return key, {}, True
            except Exception:
                time.sleep(3.0 * (attempt + 1))
        return key, None, False

    def fill_missing(self, venue_id: str, year: int, recs: list[dict], workers: int = 4, max_new_per_run: int = 4000) -> dict:
        """Populate missing DOI/pdf/url on recs in-place using exact title matching; return stats."""
        need: dict[str, str] = {}
        hits = 0
        for r in recs:
            if r.get("doi"):
                hits += 1
                continue
            k = f"{venue_id}|{year}|{norm_title(r['t'])}"
            cached = self.data.get(k)
            # Only trust explicit positive hits or verified misses ({'miss': True}); legacy {} entries are re-queried.
            if cached is not None and (cached.get("doi") or cached.get("miss")):
                if cached.get("doi"):
                    self._apply(r, cached)
                    hits += 1
            else:
                need[k] = r["t"]

        found_new = 0
        failed_queries = 0
        todo = list(need.items())[:max_new_per_run]
        if todo:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(self._lookup_one, k, t, venue_id) for k, t in todo]
                for i, fut in enumerate(as_completed(futs), 1):
                    k, val, completed = fut.result()
                    with self.lock:
                        if completed and val is not None:
                            if val.get("doi"):
                                self.data[k] = val
                                found_new += 1
                            else:
                                self.data[k] = {"miss": True}
                        else:
                            failed_queries += 1
                    if i % 200 == 0:
                        self.save()
                        print(f"[doi-cache] {venue_id} {year}: {i}/{len(todo)} queried, +{found_new} found, {failed_queries} transient-failed", flush=True)
            self.save()

        applied = 0
        for r in recs:
            if not r.get("doi"):
                k = f"{venue_id}|{year}|{norm_title(r['t'])}"
                cached = self.data.get(k)
                if cached and cached.get("doi"):
                    self._apply(r, cached)
                    applied += 1
        return {"cached_hits_or_existing": hits, "queried": len(todo), "new_found": found_new, "failed_queries": failed_queries, "total_with_doi": sum(1 for r in recs if r.get("doi")), "total": len(recs)}

    @staticmethod
    def _apply(r: dict, cached: dict) -> None:
        doi = cached.get("doi")
        if doi and not r.get("doi"):
            r["doi"] = doi
        if cached.get("pdf") and not r.get("pdf"):
            # Official ACM PDF endpoint (browser-accessible)
            pdf = cached["pdf"]
            if "dl.acm.org" in pdf:
                r["pdf"] = pdf
            elif not r.get("pdf") and doi:
                r["pdf"] = pdf
        if not r.get("url") and doi:
            r["url"] = f"https://doi.org/{doi}"
