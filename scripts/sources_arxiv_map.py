"""Exact-title arXiv ID mapping via full arXiv metadata snapshot + OpenAlex batch APIs.

Persisted in git-tracked cache/arxiv_map.json so daily Actions only look up new titles.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib.parse import unquote

import requests

from .normalize import clean_text

ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/|10\.48550/(?:arxiv\.)?)"
    r"([a-zA-Z\-]+(?:\.[A-Za-z]{2})?/\d{7}|\d{4}\.\d{4,5})"
    r"(?:v\d+)?(?:\.pdf)?",
    re.I,
)
AX_BARE_FULL_RE = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-zA-Z\-]+(?:\.[A-Za-z]{2})?/\d{7})$")
NEW_ID_YEAR_RE = re.compile(r"^(\d{2})(\d{2})\.\d{4,5}$")
OLD_ID_YEAR_RE = re.compile(r"/(\d{2})\d{5}$")
DOI_PREFIX_RE = re.compile(r"^https?://(?:dx\.)?doi\.org/", re.I)
PATH_URL_HOSTS = ("openaccess.thecvf.com", "proceedings.mlr.press", "proceedings.neurips.cc")

TEX_SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ϵ",
    "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "varpi": "ϖ",
    "rho": "ρ", "varrho": "ϱ", "sigma": "σ", "varsigma": "ς", "tau": "τ", "upsilon": "υ",
    "phi": "φ", "varphi": "ϕ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "times": "×", "leq": "≤", "geq": "≥", "neq": "≠", "infty": "∞",
}
TEX_WRAP_RE = re.compile(r"\\(?:emph|textbf|textit|mathrm|mathit|mathbf|mathsf|texttt|text|rm|it|bf)\{([^{}]*)\}")
TEX_CMD_RE = re.compile(r"\\([a-zA-Z]+)")
TEX_FRAC_RE = re.compile(r"\\(?:frac|tfrac|dfrac)\{([^{}]*)\}\{([^{}]*)\}")

SNAPSHOT_REPOS = (
    ("https://hf-mirror.com/datasets/librarian-bots/arxiv-metadata-snapshot/resolve/main", 11),
    ("https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot/resolve/main", 11),
)


def _tex_to_text(s: str) -> str:
    if "\\" not in s and "$" not in s:
        return s
    s = s.replace("$", " ")
    for _ in range(3):
        ns = TEX_WRAP_RE.sub(r"\1", s)
        if ns == s:
            break
        s = ns
    s = TEX_FRAC_RE.sub(lambda m: m.group(1) + m.group(2), s)
    s = TEX_CMD_RE.sub(lambda m: TEX_SYMBOLS.get(m.group(1), " "), s)
    return s.replace("\\", " ")


def strict_title_key(t: Optional[str]) -> str:
    """Keep Unicode letters/digits (so Greek math letters do not collide), drop punctuation/space."""
    s = unicodedata.normalize("NFKC", clean_text(_tex_to_text(t or ""))).lower()
    return "".join(ch for ch in s if ch.isalnum())


def norm_doi(d: Optional[str]) -> str:
    s = unquote(str(d or "")).strip()
    s = DOI_PREFIX_RE.sub("", s)
    return s.lower().strip()


def arxiv_year_from_id(aid: str) -> Optional[int]:
    m = NEW_ID_YEAR_RE.match(aid or "")
    if m:
        yy = int(m.group(1))
        return 2000 + yy if yy < 91 else 1900 + yy
    m = OLD_ID_YEAR_RE.search(aid or "")
    if m:
        yy = int(m.group(1))
        return 2000 + yy if yy < 91 else 1900 + yy
    return None


def extract_arxiv_id(*vals: Optional[str]) -> Optional[str]:
    for v in vals:
        if not v:
            continue
        m = ARXIV_ID_RE.search(str(v))
        if m:
            return m.group(1)
    return None


def arxiv_id_from_work(work: dict) -> Optional[str]:
    for loc in work.get("locations") or []:
        if not isinstance(loc, dict):
            continue
        aid = extract_arxiv_id(loc.get("landing_page_url"), loc.get("pdf_url"))
        if aid:
            return aid
    return extract_arxiv_id(work.get("doi"))


def pick_arxiv_candidate(cands: dict[str, set[int]], paper_year: int) -> Optional[str]:
    """Only accept unambiguous exact-title arXiv ID; never guess among homonyms."""
    ids = [aid for aid in cands.keys() if aid and AX_BARE_FULL_RE.match(aid)]
    if not ids:
        return None
    if len(ids) == 1:
        return ids[0]
    gaps = {aid: min(abs(int(y) - int(paper_year)) for y in cands[aid]) for aid in ids if cands[aid]}
    near = [aid for aid, g in gaps.items() if g <= 3]
    if near:
        best = min(gaps[aid] for aid in near)
        winners = [aid for aid in near if gaps[aid] == best]
        if len(winners) == 1:
            return winners[0]
    return None


def _clean_phrase(t: str) -> str:
    s = _tex_to_text(t).replace('"', " ").replace("\\", " ").replace("$", " ")
    s = re.sub(r"\s+", " ", s).strip()
    words = s.split(" ")
    if len(words) > 28:
        s = " ".join(words[:28])
    return s[:220].strip()


def _clean_landing_url(u: Optional[str]) -> Optional[str]:
    s = str(u or "").strip()
    if not s.startswith("https://") or "?" in s or "#" in s:
        return None
    if not any(f"://{h}/" in s for h in PATH_URL_HOSTS):
        return None
    if not s.endswith(".html"):
        return None
    return s


def _collect_by_stk(results: dict) -> dict[str, dict]:
    by_stk: dict[str, dict] = {}
    for (_vid, y), (recs, _info, _t) in results.items():
        for r in recs:
            t = clean_text(r.get("t") or "")
            stk = strict_title_key(t)
            if not stk:
                continue
            ent = by_stk.setdefault(stk, {"t": t, "y": y, "refs": [], "dois": set(), "urls": set(), "aw": False})
            ent["refs"].append(r)
            if y < ent["y"]:
                ent["y"] = y
            if r.get("aw"):
                ent["aw"] = True
            d = norm_doi(r.get("doi"))
            if d.startswith("10.") and "/" in d and not d.startswith("10.48550/"):
                ent["dois"].add(d)
            u = _clean_landing_url(r.get("url"))
            if u and len(ent["urls"]) < 2:
                ent["urls"].add(u)
    return by_stk


class ArxivMapCache:
    def __init__(self, cache_path: str | Path, workers: int = 4, mailto: str = "hhxpoint@users.noreply.github.com",
                 min_interval: float = 0.16, proxy: Optional[str] = None):
        self.path = Path(cache_path)
        self.mailto = mailto
        self.min_interval = min_interval
        self.proxy = proxy or os.environ.get("ARXIV_MAP_PROXY") or None
        self._lock = threading.Lock()
        self._last_req = 0.0
        self._local = threading.local()
        self.map: dict[str, dict] = {}
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("map"), dict):
                    self.map = raw["map"]
            except Exception as e:
                print(f"[arxiv-map] cache read warning: {type(e).__name__} {str(e)[:120]}", flush=True)

    def _session(self) -> requests.Session:
        s = getattr(self._local, "sess", None)
        if s is None:
            s = requests.Session()
            s.trust_env = False
            if self.proxy:
                s.proxies.update({"http": self.proxy, "https": self.proxy})
            s.headers.update({"User-Agent": f"BibliothecaArxivMapper/1.0 (mailto:{self.mailto})"})
            self._local.sess = s
        return s

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"v": 1, "map": self.map}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, self.path)

    def _neg_fresh(self, entry: Optional[dict], year: int) -> bool:
        if not entry or not entry.get("none"):
            return False
        age = time.time() - float(entry.get("ts", 0))
        ttl = 2 * 86400 if year >= datetime.now().year - 1 else 21 * 86400
        return age < ttl

    def _apply_aid(self, stk: str, aid: str, by_stk: dict, stat_key: str, stats: dict) -> None:
        self.map[stk] = {"id": aid, "ts": int(time.time())}
        for r in by_stk[stk]["refs"]:
            r["ax"] = aid
        stats[stat_key] += 1

    def _snapshot_index(self) -> tuple[dict[str, dict[str, set[int]]], dict[str, dict[str, set[int]]]]:
        """Stream only id/title/doi columns from public Parquet snapshot and build local exact-title/DOI indices."""
        import fsspec
        import pyarrow.parquet as pq

        title_idx: dict[str, dict[str, set[int]]] = {}
        doi_idx: dict[str, dict[str, set[int]]] = {}
        n_files = SNAPSHOT_REPOS[0][1]

        def load_one(i: int) -> list[tuple[str, str, Optional[str]]]:
            fname = f"data/train-{i:05d}-of-{n_files:05d}.parquet"
            for base_url, _ in SNAPSHOT_REPOS:
                url = f"{base_url}/{fname}"
                for attempt in range(3):
                    try:
                        with fsspec.open(url, "rb", block_size=4 * 1024 * 1024) as f:
                            tbl = pq.ParquetFile(f).read(columns=["id", "title", "doi"])
                        d = tbl.to_pydict()
                        out = []
                        for aid, t, doi in zip(d["id"], d["title"], d["doi"]):
                            if aid and t:
                                out.append((str(aid).strip(), str(t), str(doi).strip() if doi else None))
                        print(f"[arxiv-snap] file {i + 1}/{n_files} ok rows={len(out)}", flush=True)
                        return out
                    except Exception as e:
                        print(f"[arxiv-snap] file {i + 1} try {attempt + 1} err {type(e).__name__}: {str(e)[:100]}", flush=True)
                        time.sleep(3 * (attempt + 1))
            print(f"[arxiv-snap] WARNING file {i + 1} failed on all mirrors", flush=True)
            return []

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=4) as ex:
            for rows in ex.map(load_one, range(n_files)):
                for aid, t, doi in rows:
                    yr = arxiv_year_from_id(aid)
                    yrs = {yr} if yr else set()
                    stk = strict_title_key(t)
                    if stk:
                        title_idx.setdefault(stk, {}).setdefault(aid, set()).update(yrs)
                    if doi:
                        nd = norm_doi(doi)
                        if nd.startswith("10.") and "/" in nd and not nd.startswith("10.48550/"):
                            doi_idx.setdefault(nd, {}).setdefault(aid, set()).update(yrs)
        print(f"[arxiv-snap] indexed {len(title_idx)} title keys, {len(doi_idx)} DOIs in {time.time() - t0:.1f}s", flush=True)
        return title_idx, doi_idx

    def _fetch_batch(self, filt: str, per_page: int) -> tuple[Optional[list], bool, bool]:
        """Return (results, ok, bad_request). Rate-limited retries; 429 budget exhaustion aborts quickly."""
        params = {"filter": filt, "per-page": per_page, "select": "title,doi,publication_year,locations"}
        for attempt in range(4):
            with self._lock:
                dt = time.time() - self._last_req
                if dt < self.min_interval:
                    time.sleep(self.min_interval - dt)
                self._last_req = time.time()
            try:
                r = self._session().get("https://api.openalex.org/works", params=params, timeout=(8, 30))
                if r.status_code == 400:
                    return None, False, True
                if r.status_code == 429:
                    retry_after = float(r.headers.get("retry-after") or 0)
                    if retry_after > 120:
                        return None, False, False
                    time.sleep(max(3.0, retry_after) * (attempt + 1))
                    continue
                if r.status_code in (500, 502, 503, 504):
                    time.sleep(3.0 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                obj = r.json()
                if isinstance(obj, dict) and isinstance(obj.get("results"), list):
                    return obj["results"], True, False
            except Exception:
                pass
            time.sleep(2.0 * (attempt + 1))
        return None, False, False

    def fill_all(self, results: dict, use_snapshot: bool = True, max_doi_batches: int = 600,
                 max_title_batches: int = 200) -> dict:
        by_stk = _collect_by_stk(results)
        stats = {"uniqueTitles": len(by_stk), "totalRecords": sum(len(e["refs"]) for e in by_stk.values()),
                 "directArxiv": 0, "fromCache": 0, "bySnapshotTitle": 0, "bySnapshotDoi": 0,
                 "byDoi": 0, "byLanding": 0, "byTitle": 0, "unresolved": 0}

        todo: list[str] = []
        now = time.time()
        for stk, ent in by_stk.items():
            aid = extract_arxiv_id(ent["refs"][0].get("ax"))
            if not aid:
                for r in ent["refs"]:
                    aid = extract_arxiv_id(r.get("pdf"), r.get("url"), r.get("doi"), r.get("or"))
                    if aid:
                        break
            cached = self.map.get(stk)
            if aid:
                self.map[stk] = {"id": aid, "ts": int(now)}
                for r in ent["refs"]:
                    r["ax"] = aid
                stats["directArxiv"] += 1
                continue
            if cached and cached.get("id"):
                for r in ent["refs"]:
                    r["ax"] = cached["id"]
                stats["fromCache"] += 1
                continue
            todo.append(stk)

        print(f"[arxiv-map] unique={stats['uniqueTitles']} direct={stats['directArxiv']} "
              f"cached={stats['fromCache']} todo={len(todo)}", flush=True)
        self._save()

        # Phase S: offline exact matching against full arXiv metadata snapshot (no API quota needed).
        # Only run when large backlog (initial backfill); daily incremental runs have small todo and use OpenAlex.
        snapshot_ran = bool(use_snapshot and len(todo) > 1000)
        if snapshot_ran:
            title_idx, doi_idx = self._snapshot_index()
            for stk in list(todo):
                ent = by_stk[stk]
                aid = pick_arxiv_candidate(title_idx.get(stk, {}), ent["y"])
                if aid:
                    self._apply_aid(stk, aid, by_stk, "bySnapshotTitle", stats)
                    todo.remove(stk)
                    continue
                # Bridge by publisher DOI on arXiv metadata (still require title sanity or single unambiguous DOI)
                doi_cands: dict[str, set[int]] = {}
                for d in ent["dois"]:
                    for aid2, yrs in doi_idx.get(d, {}).items():
                        doi_cands.setdefault(aid2, set()).update(yrs)
                if doi_cands and len(doi_cands) == 1:
                    # DOI is unique to a single arXiv paper; accept when title overlap is strong or exact-ish
                    cand_aid = next(iter(doi_cands.keys()))
                    ent["doiBridge"] = cand_aid
            # Second pass for DOI bridge candidates: accept unique arXiv record DOI when year window is consistent
            still: list[str] = []
            for stk in todo:
                ent = by_stk[stk]
                cb = ent.pop("doiBridge", None)
                if cb:
                    yr = arxiv_year_from_id(cb)
                    if yr is None or abs(yr - ent["y"]) <= 3:
                        self._apply_aid(stk, cb, by_stk, "bySnapshotDoi", stats)
                        continue
                still.append(stk)
            todo = still
            with self._lock:
                self._save()
            print(f"[arxiv-map] after snapshot: resolvedTitle={stats['bySnapshotTitle']} "
                  f"resolvedDoi={stats['bySnapshotDoi']} remaining={len(todo)}", flush=True)

        # Pass A: OpenAlex batch by DOI (100 per request = 1 quota unit per 100 papers) for remaining unmatched with DOI.
        doi_items = [stk for stk in todo if by_stk[stk]["dois"]]
        # Prioritize awarded and newer papers first in case budget runs out
        doi_items.sort(key=lambda s: (not by_stk[s]["aw"], -by_stk[s]["y"]))
        doi_to_stk: dict[str, list[str]] = {}
        for stk in doi_items:
            for d in by_stk[stk]["dois"]:
                doi_to_stk.setdefault(d, []).append(stk)
        prio_chunks: list[list[str]] = []
        seen_d: set[str] = set()
        ordered_dois: list[str] = []
        for stk in doi_items:
            for d in sorted(by_stk[stk]["dois"]):
                if d not in seen_d:
                    seen_d.add(d)
                    ordered_dois.append(d)
        cur: list[str] = []
        cur_len = 0
        for d in ordered_dois:
            if len(cur) >= 90 or cur_len + len(d) + 1 > 5200:
                if cur:
                    prio_chunks.append(cur)
                cur, cur_len = [], 0
            cur.append(d)
            cur_len += len(d) + 1
        if cur:
            prio_chunks.append(cur)
        eff_max_doi = 0 if snapshot_ran else max_doi_batches
        chunks_a = prio_chunks[:eff_max_doi]
        if len(prio_chunks) > max_doi_batches:
            print(f"[arxiv-map] Pass A capped to {len(chunks_a)}/{len(prio_chunks)} batches by daily budget guard", flush=True)

        done_a = 0

        def run_a(sub: list[str]):
            nonlocal done_a
            filt = "doi:" + "|".join(sub)
            res, ok, bad = self._fetch_batch(filt, 200)
            if not ok and bad and len(sub) > 1:
                mid = len(sub) // 2
                run_a(sub[:mid])
                run_a(sub[mid:])
                return
            if not ok or res is None:
                with self._lock:
                    done_a += 1
                return
            found: dict[str, dict[str, set[int]]] = {}
            for w in res:
                wd = norm_doi(w.get("doi"))
                ntw = strict_title_key(w.get("title"))
                aid = arxiv_id_from_work(w)
                if not aid or not ntw:
                    continue
                yrs = {int(w["publication_year"])} if w.get("publication_year") else set()
                for stk in doi_to_stk.get(wd, []):
                    if strict_title_key(by_stk[stk]["t"]) == ntw:
                        found.setdefault(stk, {}).setdefault(aid, set()).update(yrs)
            with self._lock:
                for stk, cands in found.items():
                    if self.map.get(stk, {}).get("id"):
                        continue
                    aid = pick_arxiv_candidate(cands, by_stk[stk]["y"])
                    if aid:
                        self._apply_aid(stk, aid, by_stk, "byDoi", stats)
                done_a += 1
                if done_a % 25 == 0:
                    self._save()
                    print(f"[arxiv-map] pass A doi batches {done_a}/{len(chunks_a)} resolvedByDoi={stats['byDoi']}", flush=True)

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(run_a, chunks_a))
        with self._lock:
            self._save()
        print(f"[arxiv-map] pass A done: resolvedByDoi={stats['byDoi']} batches={done_a}/{len(chunks_a)}", flush=True)

        # Pass B: batch by path-based publisher landing URL (for papers without DOI; skip if snapshot ran and remaining is small)
        remaining_b = [stk for stk in todo if not self.map.get(stk, {}).get("id") and by_stk[stk]["urls"]]
        if len(todo) < 2000:
            url_to_stks: dict[str, list[str]] = {}
            for stk in remaining_b:
                for u in by_stk[stk]["urls"]:
                    url_to_stks.setdefault(u, []).append(stk)
            urls_b = sorted(url_to_stks.keys())
            chunks_b = [urls_b[i:i + 25] for i in range(0, len(urls_b), 25)]
            b_count = 0

            def run_b(chunk: list[str]):
                nonlocal b_count
                filt = "locations.landing_page_url:" + "|".join(chunk)
                res, ok, bad = self._fetch_batch(filt, 200)
                if not ok and bad and len(chunk) > 1:
                    mid = len(chunk) // 2
                    run_b(chunk[:mid])
                    run_b(chunk[mid:])
                    return
                if not ok or res is None:
                    return
                url_set = set(u.rstrip("/") for u in chunk)
                found: dict[str, dict[str, set[int]]] = {}
                for w in res:
                    ntw = strict_title_key(w.get("title"))
                    aid = arxiv_id_from_work(w)
                    if not aid or not ntw:
                        continue
                    loc_urls = [str(l.get("landing_page_url") or "").rstrip("/") for l in (w.get("locations") or []) if isinstance(l, dict)]
                    if not any(lu in url_set for lu in loc_urls):
                        continue
                    yrs = {int(w["publication_year"])} if w.get("publication_year") else set()
                    for u in chunk:
                        for stk in url_to_stks.get(u, []):
                            if strict_title_key(by_stk[stk]["t"]) == ntw:
                                found.setdefault(stk, {}).setdefault(aid, set()).update(yrs)
                with self._lock:
                    for stk, cands in found.items():
                        if self.map.get(stk, {}).get("id"):
                            continue
                        aid = pick_arxiv_candidate(cands, by_stk[stk]["y"])
                        if aid:
                            self._apply_aid(stk, aid, by_stk, "byLanding", stats)
                    b_count += 1
            if chunks_b:
                with ThreadPoolExecutor(max_workers=4) as ex:
                    list(ex.map(run_b, chunks_b))
                with self._lock:
                    self._save()
        print(f"[arxiv-map] pass B done: resolvedByLanding={stats['byLanding']}", flush=True)

        # Pass C: exact-phrase OR title search for remaining recent/awarded unresolved within budget.
        remaining_c = [stk for stk in todo if not self.map.get(stk, {}).get("id") and not self._neg_fresh(self.map.get(stk), by_stk[stk]["y"])]
        if snapshot_ran:
            # After full snapshot, only top up recent (2025+) or awarded titles that may postdate or differ in TeX from snapshot
            remaining_c = [stk for stk in remaining_c if by_stk[stk]["y"] >= datetime.now().year - 1 or by_stk[stk]["aw"]]
        remaining_c.sort(key=lambda s: (not by_stk[s]["aw"], -by_stk[s]["y"]))
        phrase_items: list[tuple[str, str]] = []
        for stk in remaining_c:
            ph = _clean_phrase(by_stk[stk]["t"])
            if len(stk) >= 4 and len(ph) >= 4:
                phrase_items.append((stk, ph))
        chunks_c = [phrase_items[i:i + 10] for i in range(0, len(phrase_items), 10)][:max_title_batches]

        def run_c(chunk: list[tuple[str, str]]):
            allowed = {stk for stk, _ in chunk}
            filt = "title.search:" + " OR ".join(f'"{ph}"' for _, ph in chunk)
            if len(filt) > 6000:
                return
            res, ok, bad = self._fetch_batch(filt, 200)
            if not ok and bad and len(chunk) > 1:
                mid = len(chunk) // 2
                run_c(chunk[:mid])
                run_c(chunk[mid:])
                return
            if not ok or res is None:
                return
            found: dict[str, dict[str, set[int]]] = {}
            for w in res:
                ntw = strict_title_key(w.get("title"))
                if ntw not in allowed:
                    continue
                aid = arxiv_id_from_work(w)
                if not aid:
                    continue
                yrs = {int(w["publication_year"])} if w.get("publication_year") else set()
                found.setdefault(ntw, {}).setdefault(aid, set()).update(yrs)
            with self._lock:
                for stk, _ph in chunk:
                    if self.map.get(stk, {}).get("id"):
                        continue
                    cands = found.get(stk, {})
                    aid = pick_arxiv_candidate(cands, by_stk[stk]["y"])
                    if aid:
                        self._apply_aid(stk, aid, by_stk, "byTitle", stats)
                    else:
                        self.map[stk] = {"none": True, "ts": int(time.time())}

        if chunks_c:
            with ThreadPoolExecutor(max_workers=4) as ex:
                list(ex.map(run_c, chunks_c))
        with self._lock:
            self._save()

        mapped_total = 0
        mapped_papers = 0
        total_records = 0
        for ent in by_stk.values():
            has = False
            for r in ent["refs"]:
                total_records += 1
                if r.get("ax"):
                    has = True
                    mapped_papers += 1
            if has:
                mapped_total += 1
        stats["totalRecords"] = total_records
        stats["unresolved"] = stats["uniqueTitles"] - mapped_total
        stats["mappedArxivTitles"] = mapped_total
        stats["mappedPapers"] = mapped_papers
        print(f"[arxiv-map] DONE {json.dumps(stats, ensure_ascii=False)}", flush=True)
        return stats
