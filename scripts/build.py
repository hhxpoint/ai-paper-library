"""Build all library shards, sidecars, manifest, featured awards, and BibTeX exports.

Usage:
  python -m scripts.build [--venues neurips,iclr] [--years 2024,2025] [--jobs 5]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from .http import HttpClient
from .normalize import (
    better_pres,
    clean_text,
    dedup_keep_order,
    extract_or_id,
    make_record_id,
    norm_title,
    pres_rank,
    to_bibtex,
)
from .sources_crossref import TitleDOICache, fetch_aaai_year
from .sources_proceedings import (
    fetch_anthology_tree,
    fetch_anthology_year,
    fetch_cvf_openaccess,
    fetch_ecva_all,
    fetch_ijcai_year,
    fetch_neurips_proceedings,
    fetch_pmlr_icml,
)
from .sources_kdd import fetch_kdd_official_year
from .sources_paperlists import fetch_pc_supplement
from .sources_virtual import (
    fetch_virtual_json,
    merge_virtual_dedup,
    virtual_item_to_rec,
)
from .sources_awards import collect_awards_for_year, fetch_jeff_huang
from .sources_arxiv_map import ArxivMapCache, extract_arxiv_id

AX_BARE_RE = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-zA-Z\-]+(?:\.[A-Za-z]{2})?/\d{7})$")
OR_ID_PARAM_RE = re.compile(r"[?&]id=([^&#]+)")


def clean_or_url(u: str | None) -> str | None:
    """Drop synthetic schedule slugs mistaken for OpenReview forum IDs (e.g. id=2025-Oral--...)."""
    if not u or "openreview.net/" not in u:
        return u
    m = OR_ID_PARAM_RE.search(u)
    if m:
        oid = m.group(1)
        if oid.startswith(tuple(f"{y}-" for y in range(2015, 2035))) or len(oid) > 32:
            return None
    return u


def pdf_priority(url: str | None) -> int:
    if not url:
        return 0
    u = url.lower()
    if "openreview.net/pdf" in u:
        return 1
    if any(k in u for k in (
        "openaccess.thecvf.com", "proceedings.neurips.cc", "-paper.pdf", "proceedings.mlr.press",
        "raw.githubusercontent.com/mlresearch", "aclanthology.org", "ecva.net", "dl.acm.org/doi/pdf",
        "ojs.aaai.org", "ijcai.org", "media.eventhosts.cc", "papers.nips.cc",
    )):
        return 3
    if u.endswith(".pdf") or "/pdf/" in u or "pdf?" in u:
        return 2
    return 1


def _clean_pr(pr):
    if not pr:
        return None
    s = clean_text(pr)
    if not s or s.lower().startswith("accept"):
        return None
    return s if len(s) <= 60 else None


def merge_record_fields(target: dict, src: dict, *, merge_pres: bool = True, prefer_src_authors: bool = False) -> None:
    # Abstract, affiliations, project, area only fill when missing
    for f in ("ab", "aff", "prj"):
        if not target.get(f) and src.get(f):
            target[f] = src[f]
    if src.get("area") and (not target.get("area") or prefer_src_authors):
        target["area"] = src["area"]

    # Authors: prefer non-empty, richer source when baseline has none
    if src.get("a"):
        if not target.get("a") or prefer_src_authors:
            target["a"] = src["a"]
        elif target["a"].count(";") < 1 and src["a"].count(";") >= 2:
            target["a"] = src["a"]

    # PDF priority: official proceedings PDF > ACM PDF > OpenReview PDF
    sp = pdf_priority(src.get("pdf"))
    tp = pdf_priority(target.get("pdf"))
    if src.get("pdf") and sp > tp:
        target["pdf"] = src["pdf"]

    # URL (landing page): avoid bare /virtual/ schedule page when official/forum URL available
    s_url = src.get("url")
    if s_url:
        if not target.get("url") or ("/virtual/" in str(target.get("url")) and "/virtual/" not in s_url and "openreview.net" not in s_url):
            # Don't overwrite official proceedings landing with OpenReview forum unless target has no url
            target_url = str(target.get("url") or "")
            if not target_url or "/virtual/" in target_url:
                target["url"] = s_url
        if "openreview.net/forum" in s_url:
            target["or"] = target.get("or") or s_url
    if src.get("or") and not target.get("or"):
        target["or"] = src["or"]
    if src.get("doi") and not target.get("doi"):
        target["doi"] = src["doi"]

    if merge_pres and src.get("p"):
        target["p"] = better_pres(target.get("p", "Main"), src["p"])
        if not target.get("pr") and src.get("pr"):
            target["pr"] = src["pr"]


def _build_index(records: list[dict]) -> tuple[dict[str, dict], dict[str, dict]]:
    by_nt: dict[str, dict] = {}
    by_or: dict[str, dict] = {}
    for r in records:
        nt = norm_title(r.get("t"))
        if nt and nt not in by_nt:
            by_nt[nt] = r
        oid = r.get("_or_id") or extract_or_id(r.get("or"), r.get("url"), r.get("pdf"))
        if oid and oid not in by_or:
            by_or[oid] = r
    return by_nt, by_or


def merge_supplement(base: list[dict], sup: list[dict], *, allow_add: bool = False, merge_pres: bool = True, prefer_src_authors: bool = False, extra_fields: bool = False) -> list[dict]:
    by_nt, by_or = _build_index(base)
    for s in sup:
        if extra_fields and s.get("p"):
            # Carry non-standard fields like ab/aff into target
            pass
        oid = extract_or_id(s.get("or"), s.get("url"), s.get("pdf"))
        nt = norm_title(s.get("t"))
        target = (by_or.get(oid) if oid else None) or (by_nt.get(nt) if nt else None)
        if target is None:
            if allow_add and nt:
                nr = dict(s)
                base.append(nr)
                by_nt[nt] = nr
                if oid:
                    by_or[oid] = nr
            continue
        merge_record_fields(target, s, merge_pres=merge_pres, prefer_src_authors=prefer_src_authors)
    return base


def apply_awards_to_records(records: list[dict], awards_by_title: dict[str, list[str]], meta: dict) -> None:
    by_nt, by_or = _build_index(records)
    highlight_titles = meta.get("highlight_titles") or set()
    for nt in highlight_titles:
        r = by_nt.get(nt)
        if r:
            r["p"] = better_pres(r.get("p", "Poster"), "Highlight")

    for k, labels in awards_by_title.items():
        r = by_nt.get(k)
        if not r:
            continue
        cur = list(r.get("aw") or [])
        for lbl in labels:
            if lbl not in cur:
                cur.append(lbl)
        r["aw"] = cur

    for oid, labels in (meta.get("or_awards") or {}).items():
        r = by_or.get(oid)
        if r:
            cur = list(r.get("aw") or [])
            for lbl in labels:
                if lbl not in cur:
                    cur.append(lbl)
            r["aw"] = cur

    url_awards = meta.get("url_awards") or {}
    if url_awards:
        base_awards: dict[str, list[str]] = {}
        for k, lbls in url_awards.items():
            base_awards.setdefault(os.path.basename(k).lower(), []).extend(lbls)
        for r in records:
            matched: list[str] = []
            for u in (r.get("pdf"), r.get("url")):
                if not u:
                    continue
                for lbl in url_awards.get(u, []):
                    if lbl not in matched:
                        matched.append(lbl)
                for lbl in base_awards.get(os.path.basename(u).lower(), []):
                    if lbl not in matched:
                        matched.append(lbl)
            if matched:
                cur = list(r.get("aw") or [])
                for lbl in matched:
                    if lbl not in cur:
                        cur.append(lbl)
                r["aw"] = cur


def dedup_records(records: list[dict]) -> list[dict]:
    out: list[dict] = []
    by_nt: dict[str, dict] = {}
    for r in records:
        nt = norm_title(r.get("t"))
        if not nt:
            continue
        existing = by_nt.get(nt)
        if existing is not None:
            merge_record_fields(existing, r, merge_pres=True)
            continue
        by_nt[nt] = r
        out.append(r)
    return out


class Builder:
    def __init__(self, root: Path, jobs: int = 5):
        self.root = root
        self.cfg = json.loads((root / "config" / "venues.json").read_text(encoding="utf-8"))
        self.venues = {v["id"]: v for v in self.cfg["venues"]}
        self.http = HttpClient(cache_dir=root / ".cache" / "http", cache_ttl=86400.0)
        self.jobs = jobs
        self.jh_map = {}
        self.tree_paths = None
        self._ecva_cache = None

    def get_ecva(self, years: list[int]):
        if self._ecva_cache is None:
            self._ecva_cache = fetch_ecva_all(self.http, [2018, 2020, 2022, 2024])
        return self._ecva_cache

    def build_venue_year(self, vcfg: dict, year: int) -> tuple[list[dict], dict]:
        vid = vcfg["id"]
        info: dict = {"v": vid, "y": year, "sources": [], "notes": []}

        # Preload JH map once lazily outside (thread-safe dict assignment)
        sup_pc = lambda dir_name, merge_pres=True, allow_add=False: self._pc_sup(vid, dir_name, year, info, merge_pres, allow_add)

        if vid == "neurips":
            try:
                base = fetch_neurips_proceedings(self.http, year)
                info["sources"].append("neurips_proceedings")
            except Exception as e:
                base = []
                info["notes"].append(f"proceedings fallback: {str(e)[:80]}")
            if not base:
                # 2026 or unpublished proceedings -> official virtual accepted schedule
                vc = vcfg.get("virtual") or {"host": "https://neurips.cc", "prefix": "neurips"}
                items = fetch_virtual_json(self.http, vc["host"], vc["prefix"], year)
                vrecs = [r for x in items if (r := virtual_item_to_rec(x, vid, year)) is not None]
                base = merge_virtual_dedup(vrecs)
                info["sources"].append("neurips_virtual_main")
            else:
                vc = vcfg.get("virtual") or {"host": "https://neurips.cc", "prefix": "neurips"}
                if year in (vc.get("years") or []):
                    items = fetch_virtual_json(self.http, vc["host"], vc["prefix"], year)
                    vrecs = [r for x in items if (r := virtual_item_to_rec(x, vid, year)) is not None]
                    vrecs = merge_virtual_dedup(vrecs)
                    merge_supplement(base, vrecs, allow_add=False, merge_pres=True, prefer_src_authors=True)
                    info["sources"].append("neurips_virtual_tags")
            if year <= 2019:
                merge_supplement(base, fetch_pc_supplement(self.http, "nips", vid, year), allow_add=False, merge_pres=True)
                info["sources"].append("paperlists_meta")

        elif vid == "icml":
            vol = (vcfg.get("pmlrVolumes") or {}).get(str(year))
            if not vol:
                raise RuntimeError(f"Missing PMLR volume for ICML {year}")
            base = fetch_pmlr_icml(self.http, year, vol)
            info["sources"].append(f"pmlr:{vol}")
            vc = vcfg.get("virtual")
            if vc and year in vc["years"]:
                items = fetch_virtual_json(self.http, vc["host"], vc["prefix"], year)
                vrecs = [r for x in items if (r := virtual_item_to_rec(x, vid, year)) is not None]
                vrecs = merge_virtual_dedup(vrecs)
                merge_supplement(base, vrecs, allow_add=False, merge_pres=True, prefer_src_authors=True)
                info["sources"].append("icml_virtual_tags")
            if year <= 2019:
                merge_supplement(base, fetch_pc_supplement(self.http, "icml", vid, year), allow_add=False, merge_pres=False)
                info["sources"].append("paperlists_meta")

        elif vid == "iclr":
            pl_dir = vcfg["paperlists"]["dir"]
            base = fetch_pc_supplement(self.http, pl_dir, vid, year)
            info["sources"].append("paperlists_main_accepted")
            vc = vcfg.get("virtual")
            if vc and year in vc["years"]:
                items = fetch_virtual_json(self.http, vc["host"], vc["prefix"], year)
                vrecs = [r for x in items if (r := virtual_item_to_rec(x, vid, year)) is not None]
                vrecs = merge_virtual_dedup(vrecs)
                merge_supplement(base, vrecs, allow_add=True, merge_pres=True, prefer_src_authors=False)
                info["sources"].append("iclr_virtual_cross")

        elif vid in ("cvpr", "iccv"):
            base = fetch_cvf_openaccess(self.http, vcfg["cvf"]["conf"], year)
            info["sources"].append("cvf_openaccess")
            vc = vcfg.get("virtual")
            if vc and year in vc["years"]:
                items = fetch_virtual_json(self.http, vc["host"], vc["prefix"], year)
                vrecs = [r for x in items if (r := virtual_item_to_rec(x, vid, year)) is not None]
                vrecs = merge_virtual_dedup(vrecs)
                merge_supplement(base, vrecs, allow_add=False, merge_pres=True)
                info["sources"].append(f"{vid}_virtual_tags")
            pl = vcfg.get("paperlists")
            if pl and year in (pl.get("years") or []):
                merge_supplement(base, fetch_pc_supplement(self.http, pl["dir"], vid, year), allow_add=False, merge_pres=True)
                info["sources"].append(f"{vid}_pc_highlight_abs")

        elif vid == "eccv":
            if year in (vcfg.get("ecvaYears") or []):
                base = self.get_ecva([year]).get(year, [])
                info["sources"].append("ecva_proceedings")
                vc = vcfg.get("virtual")
                if vc and year in vc["years"]:
                    items = fetch_virtual_json(self.http, vc["host"], vc["prefix"], year)
                    vrecs = [r for x in items if (r := virtual_item_to_rec(x, vid, year)) is not None]
                    vrecs = merge_virtual_dedup(vrecs)
                    merge_supplement(base, vrecs, allow_add=False, merge_pres=True)
                    info["sources"].append("eccv_virtual_tags")
            else:
                vc = vcfg["virtual"]
                items = fetch_virtual_json(self.http, vc["host"], vc["prefix"], year, required=True)
                vrecs = [r for x in items if (r := virtual_item_to_rec(x, vid, year)) is not None]
                base = merge_virtual_dedup(vrecs)
                for r in base:
                    r.setdefault("p", "Poster")
                info["sources"].append("eccv_virtual_accept")

        elif vid in ("acl", "emnlp", "naacl"):
            if self.tree_paths is None:
                self.tree_paths = fetch_anthology_tree(self.http)
            base = fetch_anthology_year(self.http, vcfg["anthology"]["filePrefix"], year, tree_paths=self.tree_paths)
            info["sources"].append("acl_anthology_xml")

        elif vid == "aaai":
            vol = vcfg["aaaiCrossref"]["volByYear"][str(year)]
            is_current_or_recent = year >= datetime.now().year - 1
            base = fetch_aaai_year(self.http, year, int(vol), cache_dir=self.root / "cache" / "aaai", refresh=is_current_or_recent)
            info["sources"].append("crossref_aaai")

        elif vid == "ijcai":
            base = fetch_ijcai_year(self.http, year)
            info["sources"].append("ijcai_official_proceedings")
            if year <= 2024:
                merge_supplement(base, fetch_pc_supplement(self.http, "ijcai", vid, year), allow_add=False, merge_pres=False)
                info["sources"].append("paperlists_abstracts")

        elif vid == "kdd":
            if year >= 2025:
                base = fetch_kdd_official_year(self.http, year)
                info["sources"].append("kdd_official_pages")
            else:
                base = fetch_pc_supplement(self.http, "kdd", vid, year)
                info["sources"].append("paperlists_kdd")

        elif vid in ("www", "acmmm", "siggraph"):
            pl = vcfg["paperlists"]
            base = fetch_pc_supplement(self.http, pl["dir"], vid, year)
            info["sources"].append(f"paperlists_{vid}")

        else:
            raise RuntimeError(f"Unknown venue {vid}")

        # Deduplicate by normalized title and clean awards from XML baseline
        base = dedup_records(base)

        # Merge external awards (joined only onto existing baseline titles/IDs/URLs)
        try:
            aw_by_title, aw_meta = collect_awards_for_year(self.http, vcfg, year, self.jh_map)
            apply_awards_to_records(base, aw_by_title, aw_meta)
            info["award_sources"] = aw_meta_counts(aw_by_title, aw_meta)
        except Exception as e:
            info["notes"].append(f"award merge warning: {str(e)[:100]}")

        return base, info

    def _pc_sup(self, vid: str, dir_name: str, year: int, info: dict, merge_pres: bool, allow_add: bool):
        rows = fetch_pc_supplement(self.http, dir_name, vid, year)
        info["sources"].append(f"paperlists:{dir_name}{year}")
        return rows


def aw_meta_counts(aw_by_title: dict[str, list[str]], aw_meta: dict) -> dict:
    clean_titles = [k for k in aw_by_title.keys() if not k.startswith("__")]
    return {"unique_award_titles": len(clean_titles), "highlight_titles": len(aw_meta.get("highlight_titles") or set())}


def format_shard_record(r: dict, vid: str, year: int) -> tuple[dict, dict | None]:
    title = clean_text(r.get("t"))
    authors = clean_text(r.get("a") or "")
    p = r.get("p") or "Main"
    out = {"t": title, "p": p}
    if authors:
        out["a"] = authors[:1500]
    pr = _clean_pr(r.get("pr"))
    if pr and pr.lower() not in (p.lower(), "poster"):
        out["pr"] = pr
    tr = r.get("tr")
    if tr and str(tr).lower() not in ("main", "main track", "none"):
        out["tr"] = str(tr)[:80]
    area = r.get("area")
    if area and vid in ("ijcai", "acmmm", "neurips", "kdd"):
        out["area"] = str(area)[:70]
    aw = r.get("aw")
    if aw:
        out["aw"] = list(dedup_keep_order(aw))[:6]
    pdf = clean_or_url(r.get("pdf"))
    if pdf and str(pdf).startswith("http"):
        out["pdf"] = pdf
    url = clean_or_url(r.get("url")) or pdf
    if url and str(url).startswith("http"):
        out["url"] = url
    elif pdf:
        out["url"] = pdf
    doi = r.get("doi")
    if doi:
        out["doi"] = str(doi).strip()
    prj = r.get("prj")
    if prj and str(prj).startswith("http"):
        out["prj"] = prj
    or_id = extract_or_id(url, pdf)
    if or_id and (or_id.startswith(tuple(f"{y}-" for y in range(2015, 2035))) or len(or_id) > 32):
        or_id = None
    or_url = clean_or_url(r.get("or")) or (f"https://openreview.net/forum?id={or_id}" if or_id else None)
    if or_url and or_url != out.get("url"):
        out["or"] = or_url
    ax = str(r.get("ax") or "").strip() or (extract_arxiv_id(doi, pdf, url) or "")
    if ax and AX_BARE_RE.match(ax):
        out["ax"] = ax

    out["i"] = make_record_id(vid, year, title)
    side = {}
    if r.get("ab"):
        side["ab"] = str(r["ab"])[:1800]
    if r.get("aff"):
        side["aff"] = str(r["aff"])[:200]
    return out, (side or None)


def write_json_atomic(path: Path, obj, compact: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading_id()}.tmp")
    txt = json.dumps(obj, ensure_ascii=False, separators=(",", ":") if compact else None, indent=None if compact else 2)
    tmp.write_text(txt, encoding="utf-8")
    os.replace(tmp, path)


def threading_id() -> int:
    import threading
    return threading.get_ident()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venues", default="")
    ap.add_argument("--years", default="")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--skip-doi-fill", action="store_true")
    ap.add_argument("--skip-arxiv", action="store_true")
    args = ap.parse_args(argv)

    t_start = time.time()
    root = Path(__file__).resolve().parent.parent
    builder = Builder(root, jobs=args.jobs)
    out_dir = root / "data"

    print("[build] loading Jeff Huang best-paper compilation...", flush=True)
    try:
        builder.jh_map = fetch_jeff_huang(builder.http)
        print(f"[build] JH years loaded: {len(builder.jh_map)}", flush=True)
    except Exception as e:
        print(f"[build] WARNING Jeff Huang unavailable: {e}", flush=True)
        builder.jh_map = {}

    # Preload anth tree once sequentially
    try:
        builder.tree_paths = fetch_anthology_tree(builder.http)
    except Exception as e:
        print(f"[build] WARNING anthology tree unavailable: {e}", flush=True)

    venue_filter = set(args.venues.split(",")) if args.venues else None
    year_filter = set(int(y) for y in args.years.split(",")) if args.years else None

    tasks = []
    for vcfg in builder.cfg["venues"]:
        vid = vcfg["id"]
        if venue_filter and vid not in venue_filter:
            continue
        for y in vcfg["years"]:
            if year_filter and y not in year_filter:
                continue
            if "anthology" in vcfg and builder.tree_paths:
                xml_rel = f"data/xml/{y}.{vcfg['anthology']['filePrefix']}.xml"
                if xml_rel not in builder.tree_paths:
                    print(f"[skip] {vid} {y}: {xml_rel} not published in anthology yet", flush=True)
                    continue
            tasks.append((vcfg, y))

    results: dict[tuple[str, int], tuple[list[dict], dict, float]] = {}
    failed: list[dict] = []
    print(f"[build] running {len(tasks)} venue-year tasks with {args.jobs} workers", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(builder.build_venue_year, vc, y): (vc["id"], y) for vc, y in tasks}
        for fut in as_completed(futs):
            key = futs[fut]
            try:
                recs, info = fut.result()
                info["elapsedSec"] = round(time.time() - (info.get("_t0") or 0), 1) if info.get("_t0") else None
                results[key] = (recs, info, 0.0)
                n_aw = sum(1 for r in recs if r.get("aw"))
                n_pdf = sum(1 for r in recs if r.get("pdf"))
                print(f"[ok] {key[0]} {key[1]}: n={len(recs)} pdf={n_pdf} awards={n_aw} src={info['sources']}", flush=True)
            except Exception as e:
                vid, y = key
                print(f"[FAIL] {vid} {y}: {type(e).__name__} {str(e)[:200]}", flush=True)
                failed.append({"v": vid, "y": y, "error": f"{type(e).__name__}: {str(e)[:200]}"})

    # Phase 2: Crossref exact-title DOI cache fill (one venue-year at a time to respect Crossref rate limits)
    doi_stats: dict[str, dict] = {}
    doi_cache = TitleDOICache(cache_path=root / "cache" / "title_doi.json", http=builder.http)
    for (vid, y), (recs, _info, _t) in sorted(results.items()):
        if vid not in ("kdd", "www", "acmmm", "siggraph"):
            continue
        need_cnt = sum(1 for r in recs if not r.get("doi"))
        if need_cnt == 0:
            continue
        max_new = 0 if args.skip_doi_fill else 4500
        if max_new == 0:
            print(f"[doi] cache-only apply {vid} {y}: {need_cnt} missing DOI", flush=True)
        else:
            print(f"[doi] filling {vid} {y}: {need_cnt} missing DOI out of {len(recs)}", flush=True)
        doi_stats[f"{vid}-{y}"] = doi_cache.fill_missing(vid, y, recs, workers=4, max_new_per_run=max_new)
    # ACM Digital Library venues: canonical official PDF URL from verified 10.1145 DOI when missing
    for (vid, y), (recs, _info, _t) in results.items():
        if vid not in ("kdd", "www", "acmmm", "siggraph"):
            continue
        for r in recs:
            d = (r.get("doi") or "").strip()
            if d.lower().startswith("https://doi.org/"):
                d = d[len("https://doi.org/"):]
            r["doi"] = d or None
            if not r.get("pdf") and d.startswith("10.1145/"):
                r["pdf"] = f"https://dl.acm.org/doi/pdf/{d}"

    # Phase 2.6: exact-title arXiv mapping via OpenAlex (direct connection, persistent git cache)
    ax_stats: dict = {}
    if not getattr(args, "skip_arxiv", False):
        print("[build] phase 2.6: arXiv mapping via OpenAlex...", flush=True)
        ax_proxy = os.environ.get("ARXIV_MAP_PROXY") or os.environ.get("PAPER_PROXY") or None
        ax_mapper = ArxivMapCache(root / "cache" / "arxiv_map.json", workers=4, proxy=ax_proxy)
        ax_stats = ax_mapper.fill_all(results)
        print(f"[build] arXiv mapping stats: {json.dumps(ax_stats, ensure_ascii=False)}", flush=True)

    return _finish_build(builder, out_dir, tasks, results, failed, args, t_start, doi_stats, ax_stats)


def _finish_build(builder: Builder, out_dir: Path, tasks, results, failed, args, t_start: float,
                  doi_stats: dict | None = None, ax_stats: dict | None = None) -> int:
    venues_summary: dict[str, dict] = {}
    shards_manifest: list[dict] = []
    _manifest_file = out_dir / "manifest.json"
    _prev_failed = []
    if _manifest_file.exists():
        try:
            _prev_failed = json.loads(_manifest_file.read_text(encoding="utf-8")).get("failedShards", []) or []
        except Exception:
            _prev_failed = []
    _task_keys = {(vc["id"], y) for vc, y in tasks}
    _task_vids = {vc["id"] for vc, y in tasks}
    _kept_prev_fail = []
    for _f in _prev_failed:
        if _f.get("y") is None:
            if _f.get("v") not in _task_vids:
                _kept_prev_fail.append(_f)
        elif (_f.get("v"), _f.get("y")) not in _task_keys:
            _kept_prev_fail.append(_f)
    failed_shards = _kept_prev_fail + [f for f in failed if f not in _kept_prev_fail]
    stale_count = 0

    # Group tasks by venue for ordered processing
    by_venue: dict[str, list[int]] = {}
    for vc, y in tasks:
        by_venue.setdefault(vc["id"], []).append(y)

    # Load any existing manifest for preserving non-targeted venues on partial runs
    manifest_path = out_dir / "manifest.json"
    prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    partial_run = bool(args.venues or args.years)

    # Build all shard objects for target venue-years first (validate before overwriting)
    prepared: dict[tuple[str, int], dict] = {}
    venue_shards_status: dict[tuple[str, int], str] = {}

    for vc in builder.cfg["venues"]:
        vid = vc["id"]
        years_to_do = sorted(by_venue.get(vid, []))
        for y in years_to_do:
            shard_path = out_dir / "shards" / vid / f"{y}.json"
            abs_path = out_dir / "shards" / vid / f"{y}.abs.json"
            existing = json.loads(shard_path.read_text(encoding="utf-8")) if shard_path.exists() else None
            if (vid, y) not in results:
                # Fetch failed for this (v,y)
                if existing:
                    prepared[(vid, y)] = {"main": existing, "abs": json.loads(abs_path.read_text(encoding="utf-8")) if abs_path.exists() else {}}
                    venue_shards_status[(vid, y)] = "stale_cache"
                    stale_count += 1
                else:
                    failed_shards.append({"v": vid, "y": y, "error": "fetch failed and no previous shard"})
                continue
            recs, info, _ = results[(vid, y)]
            fmt = []
            side_map = {}
            used_ids: set[str] = set()
            for r in recs:
                m, s = format_shard_record(r, vid, y)
                if m["i"] in used_ids:
                    m["i"] = make_record_id(vid, y, m["t"], suffix=m.get("url", "") + m.get("doi", ""))
                if m["i"] in used_ids:
                    m["i"] = f"{m['i']}{len(used_ids)%1000:03d}"
                used_ids.add(m["i"])
                fmt.append(m)
                if s:
                    side_map[m["i"]] = s
            # Stable sort: awards first, then Oral/Spotlight, then title
            def sort_key(m):
                aw_score = 1 if m.get("aw") else 0
                return (-aw_score, -pres_rank(m.get("p", "Main")), m["t"].lower())
            fmt.sort(key=sort_key)

            n = len(fmt)
            has_link = sum(1 for m in fmt if m.get("pdf") or m.get("url") or m.get("ax"))
            min_req = int(vc.get("minYearCount") or 50)
            prev_n = existing.get("n", 0) if existing else 0
            drop_bad = existing and n < 0.72 * prev_n and y < datetime.now().year
            too_small = n < min_req
            no_links = has_link < 0.85 * max(n, 1)

            if too_small or drop_bad or no_links or n == 0:
                reason = f"guard rejected n={n} (min={min_req}, prev={prev_n}, links={has_link})"
                print(f"[guard] {vid} {y}: {reason}", flush=True)
                if existing:
                    prepared[(vid, y)] = {"main": existing, "abs": json.loads(abs_path.read_text(encoding="utf-8")) if abs_path.exists() else {}}
                    venue_shards_status[(vid, y)] = "stale_cache"
                    failed_shards.append({"v": vid, "y": y, "error": reason, "keptPrevious": True})
                    stale_count += 1
                else:
                    failed_shards.append({"v": vid, "y": y, "error": reason, "keptPrevious": False})
                continue

            main_obj = {"v": vid, "y": y, "n": n, "papers": fmt}
            write_json_atomic(shard_path, main_obj, compact=True)
            write_json_atomic(abs_path, side_map, compact=True)
            prepared[(vid, y)] = {"main": main_obj, "abs": side_map}
            venue_shards_status[(vid, y)] = "ok"
            shards_manifest.append({"v": vid, "y": y, "n": n, "absN": len(side_map), "path": f"data/shards/{vid}/{y}.json", "absPath": f"data/shards/{vid}/{y}.abs.json", "status": "ok"})

    # Aggregate stats from ALL shards present on disk (including non-targeted venues from previous builds)
    all_venue_stats: dict[str, dict] = {}
    exports_dir = out_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    featured: list[dict] = []

    for vc in builder.cfg["venues"]:
        vid = vc["id"]
        vdir = out_dir / "shards" / vid
        if not vdir.exists():
            continue
        year_objs = []
        vstat = {"id": vid, "abbr": vc["abbr"], "ccf": vc["ccf"], "full": vc["full"], "count": 0, "mainCount": 0,
                 "pdfCount": 0, "arxivCount": 0, "awardCount": 0, "bestOutstandingCount": 0, "oralCount": 0, "spotlightCount": 0,
                 "highlightCount": 0, "years": {}, "status": "ok"}
        bib_all: list[str] = []
        csv_buf = io.StringIO()
        csv_w = csv.writer(csv_buf)
        csv_w.writerow(["id", "title", "authors", "venue", "year", "presentation", "track", "awards", "pdf", "url", "doi"])
        for fp in sorted(vdir.glob("*.json")):
            if fp.name.endswith(".abs.json"):
                continue
            yy = int(fp.stem)
            obj = json.loads(fp.read_text(encoding="utf-8"))
            papers = obj["papers"]
            if not papers:
                continue
            n = len(papers)
            main_n = sum(1 for m in papers if not m.get("tr"))
            pdf_n = sum(1 for m in papers if m.get("pdf"))
            ax_n = sum(1 for m in papers if m.get("ax"))
            aw_n = sum(1 for m in papers if m.get("aw"))
            best_out = sum(1 for m in papers if any(_is_best_out(lbl) for lbl in m.get("aw", [])))
            oral_n = sum(1 for m in papers if m.get("p") == "Oral")
            spot_n = sum(1 for m in papers if m.get("p") == "Spotlight")
            hl_n = sum(1 for m in papers if m.get("p") == "Highlight")
            st = venue_shards_status.get((vid, yy), "ok")
            vstat["years"][str(yy)] = {"n": n, "mainN": main_n, "pdfN": pdf_n, "arxivN": ax_n, "awardN": aw_n, "status": st}
            vstat["count"] += n
            vstat["mainCount"] += main_n
            vstat["pdfCount"] += pdf_n
            vstat["arxivCount"] += ax_n
            vstat["awardCount"] += aw_n
            vstat["bestOutstandingCount"] += best_out
            vstat["oralCount"] += oral_n
            vstat["spotlightCount"] += spot_n
            vstat["highlightCount"] += hl_n
            year_objs.append(yy)
            for m in papers:
                row = dict(m)
                row["v"] = vid
                row["y"] = yy
                bib_all.append(to_bibtex(row, vc))
                csv_w.writerow([m.get("i"), m.get("t"), m.get("a", ""), vc["abbr"], yy, m.get("p", ""), m.get("tr", ""), "; ".join(m.get("aw", [])), m.get("pdf", ""), m.get("url", ""), m.get("doi", "")])
            # Featured Best/Outstanding from this venue-year (up to 3 per venue-year)
            cnt_f = 0
            for m in papers:
                if m.get("aw") and any(_is_best_out(lbl) for lbl in m["aw"]) and cnt_f < 3:
                    featured.append({
                        "i": m["i"], "t": m["t"], "a": m.get("a", ""), "v": vid, "abbr": vc["abbr"], "y": yy,
                        "p": m.get("p", "Main"), "aw": m["aw"], "pdf": m.get("pdf"), "ax": m.get("ax"), "url": m.get("url"),
                        "tr": m.get("tr"),
                    })
                    cnt_f += 1

        if year_objs and vstat["count"] > 0:
            vstat["yearRange"] = [min(year_objs), max(year_objs)]
            vstat["pdfRate"] = round(vstat["pdfCount"] / vstat["count"], 4)
            vstat["arxivRate"] = round(vstat.get("arxivCount", 0) / vstat["count"], 4)
            st_list = [vstat["years"][str(y)]["status"] for y in year_objs]
            vstat["status"] = "ok" if all(s == "ok" for s in st_list) else ("partial" if "stale_cache" in st_list and len(set(st_list)) > 1 else "stale_cache")
            # Only write venue bib/csv when we built a full venue run or file doesn't exist yet (avoid partial overwrite)
            if not partial_run or not (exports_dir / f"{vid}.bib").exists():
                (exports_dir / f"{vid}.bib").write_text("\n\n".join(bib_all) + "\n", encoding="utf-8")
                (exports_dir / f"{vid}.csv").write_text(csv_buf.getvalue(), encoding="utf-8")
            all_venue_stats[vid] = vstat

    # Merge featured with previous if partial run
    featured_sorted = featured
    if partial_run and prev_manifest and (out_dir / "featured.json").exists():
        prev_feat = json.loads((out_dir / "featured.json").read_text(encoding="utf-8")).get("papers", [])
        combined: dict[str, dict] = {}
        for p in featured + prev_feat:
            combined[p["i"]] = p
        featured_sorted = sorted(combined.values(), key=lambda p: (-p["y"], p["abbr"], p["t"]))
    write_json_atomic(out_dir / "featured.json", {"n": len(featured_sorted), "papers": featured_sorted}, compact=True)

    total = sum(v["count"] for v in all_venue_stats.values())
    main_total = sum(v["mainCount"] for v in all_venue_stats.values())
    pdf_total = sum(v["pdfCount"] for v in all_venue_stats.values())
    aw_total = sum(v["awardCount"] for v in all_venue_stats.values())
    best_out_total = sum(v.get("bestOutstandingCount", 0) for v in all_venue_stats.values())
    oral_total = sum(v["oralCount"] for v in all_venue_stats.values())
    spot_total = sum(v["spotlightCount"] for v in all_venue_stats.values())
    hl_total = sum(v["highlightCount"] for v in all_venue_stats.values())
    all_years = [y for v in all_venue_stats.values() for y in v.get("years", {}).keys()]

    # Preserve previous venues in manifest when partial run
    venues_out = dict(prev_manifest.get("venues", {})) if partial_run else {}
    venues_out.update(all_venue_stats)
    venues_out = {v["id"]: venues_out[v["id"]] for v in builder.cfg["venues"] if v["id"] in venues_out}

    total = sum(v["count"] for v in venues_out.values())
    main_total = sum(v["mainCount"] for v in venues_out.values())
    pdf_total = sum(v["pdfCount"] for v in venues_out.values())
    aw_total = sum(v["awardCount"] for v in venues_out.values())
    best_out_total = sum(v.get("bestOutstandingCount", 0) for v in venues_out.values())
    oral_total = sum(v["oralCount"] for v in venues_out.values())
    spot_total = sum(v["spotlightCount"] for v in venues_out.values())
    hl_total = sum(v["highlightCount"] for v in venues_out.values())
    all_years_int = [int(yy) for v in venues_out.values() for yy in v["years"].keys()]

    if not partial_run:
        for vc in builder.cfg["venues"]:
            mt = vc.get("minTotal")
            vs = venues_out.get(vc["id"])
            if mt and vs and vs["count"] < int(mt):
                failed_shards.append({"v": vc["id"], "error": f"venue total {vs['count']} < minTotal {mt}"})

    manifest = {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ccfEdition": builder.cfg["ccfEdition"],
        "stats": {
            "totalPapers": total,
            "mainPapers": main_total,
            "venueCount": len(venues_out),
            "yearMin": min(all_years_int) if all_years_int else None,
            "yearMax": max(all_years_int) if all_years_int else None,
            "awardPapers": aw_total,
            "bestOutstandingPapers": best_out_total,
            "oralPapers": oral_total,
            "spotlightPapers": spot_total,
            "highlightPapers": hl_total,
            "pdfCount": pdf_total,
            "pdfRate": round(pdf_total / total, 4) if total else 0,
            "arxivCount": sum(v.get("arxivCount", 0) for v in venues_out.values()),
            "arxivRate": round(sum(v.get("arxivCount", 0) for v in venues_out.values()) / total, 4) if total else 0,
            "shardCount": sum(len(v["years"]) for v in venues_out.values()),
        },
        "venues": venues_out,
        "failedShards": failed_shards,
        "buildInfo": {
            "elapsedSec": round(time.time() - t_start, 1),
            "githubRunId": os.environ.get("GITHUB_RUN_ID"),
            "githubSha": os.environ.get("GITHUB_SHA"),
            "partialRun": partial_run,
            "httpStats": builder.http.stats,
            "doiStats": doi_stats or {},
            "arxivStats": ax_stats or {},
        },
    }
    write_json_atomic(manifest_path, manifest, compact=False)
    try:
        from .enrichment import apply_enrichment_to_outputs
        apply_enrichment_to_outputs(out_dir, root=Path(__file__).resolve().parents[1])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as _enrich_err:
        print(f"[build] warn: enrichment step skipped due to error: {_enrich_err}", flush=True)
    print(json.dumps(manifest["stats"], ensure_ascii=False, indent=2), flush=True)
    print(f"[build] failedShards={len(failed_shards)} elapsed={manifest['buildInfo']['elapsedSec']}s", flush=True)
    if failed_shards:
        print("[build] FAILED shard list:", json.dumps(failed_shards, ensure_ascii=False)[:1500], flush=True)
        return 2
    return 0


def _is_best_out(label: str) -> bool:
    l = label.lower()
    if "runner" in l or "honorable" in l or "honourable" in l or "candidate" in l:
        return False
    return "best paper" in l or "outstanding" in l


if __name__ == "__main__":
    sys.exit(main())
