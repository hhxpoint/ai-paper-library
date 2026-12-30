"""Fetch OpenAlex cited_by_count for library papers via DOI OR-batches.

Designed to run in GitHub Actions matrix jobs: each runner has its own outbound IP
and daily OpenAlex free credit budget. Writes per-part work dictionaries so parts
never conflict on merge. Never fabricates citation numbers: only HTTP 200 results
are persisted.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SHARDS = ROOT / "data" / "shards"
PARTS_DIR = ROOT / "cache" / "citation_parts"
API = "https://api.openalex.org/works"
UA = "BibliothecaCitations/1.0 (+https://github.com/hhxpoint/ai-paper-library)"

AX_URL_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/([a-z\-]+/\d{7}|\d{4}\.\d{4,5})", re.I)
AX_DOI_RE = re.compile(r"^10\.48550/arxiv\.(.+)$", re.I)


def bare_doi(d: str) -> str:
    d = (d or "").strip().lower()
    for p in ("https://doi.org/", "http://doi.org/", "doi:"):
        if d.startswith(p):
            d = d[len(p):]
    return d.strip()


def load_shard_refs(shards_dir: Path = SHARDS) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Return doi -> paper ids and bare arxiv id -> paper ids."""
    by_doi: dict[str, set[str]] = {}
    by_ax: dict[str, set[str]] = {}
    for fp in sorted(shards_dir.glob("*/*.json")):
        if fp.name.endswith(".abs.json"):
            continue
        obj = json.loads(fp.read_text(encoding="utf-8"))
        for p in obj.get("papers", []):
            pid = p.get("i")
            if not pid:
                continue
            d = bare_doi(p.get("doi") or "")
            if d and d.startswith("10.") and AX_DOI_RE.match(d) is None:
                by_doi.setdefault(d, set()).add(pid)
            ax = (p.get("ax") or "").strip().lower()
            if ax:
                by_ax.setdefault(ax, set()).add(pid)
    return by_doi, by_ax


def extract_work_info(w: dict) -> tuple[set[str], set[str]]:
    dois: set[str] = set()
    axs: set[str] = set()
    wd = bare_doi(w.get("doi") or "")
    if wd:
        m = AX_DOI_RE.match(wd)
        if m:
            axs.add(m.group(1).lower())
        else:
            dois.add(wd)
    for loc in w.get("locations") or []:
        for k in ("landing_page_url", "pdf_url"):
            u = loc.get(k) or ""
            if "arxiv.org/" in u:
                m = AX_URL_RE.search(u)
                if m:
                    axs.add(m.group(1).lower())
    return dois, axs


def build_query_dois(by_doi: dict[str, set[str]], by_ax: dict[str, set[str]]) -> list[str]:
    q = set(by_doi.keys())
    for ax in by_ax:
        q.add(f"10.48550/arxiv.{ax}")
    return sorted(q)


def fetch_batch(session: requests.Session, batch: list[str], max_tries: int = 5) -> tuple[list[dict] | None, dict]:
    flt = "doi:" + "|".join(batch)
    params = {
        "filter": flt,
        "per-page": str(max(100, len(batch))),
        "select": "id,doi,cited_by_count,publication_year,locations",
    }
    last_headers: dict = {}
    for att in range(max_tries):
        try:
            r = session.get(API, params=params, timeout=60)
            for hk, hv in r.headers.items():
                if hk.lower().startswith("x-ratelimit") or hk.lower() == "retry-after":
                    last_headers[hk.lower()] = hv
            if r.status_code == 200:
                data = r.json()
                return data.get("results") or [], last_headers
            body = r.text[:300]
            print(f"  HTTP {r.status_code} att={att} body={body!r} headers={last_headers}", flush=True)
            if r.status_code == 429:
                low = body.lower()
                # Daily budget exhausted -> no point retrying on this runner.
                if "budget" in low or "insufficient" in low:
                    return None, {**last_headers, "fatal_budget": "1"}
                ra = r.headers.get("Retry-After")
                wait = float(ra) if ra and ra.replace(".", "").isdigit() else min(120, 15 * (2 ** att))
                time.sleep(min(wait, 150))
                continue
            if r.status_code in (500, 502, 503, 504):
                time.sleep(5 * (att + 1))
                continue
            # 400 bad filter etc: do not retry endlessly
            return None, {**last_headers, "http_error": str(r.status_code)}
        except requests.RequestException as e:
            print(f"  req err att={att}: {type(e).__name__} {str(e)[:120]}", flush=True)
            time.sleep(5 * (att + 1))
    return None, {**last_headers, "http_error": "retries_exhausted"}


def run_part(
    part: int,
    parts: int,
    batch_size: int = 80,
    max_credits: int = 850,
    out_dir: Path = PARTS_DIR,
    shards_dir: Path = SHARDS,
) -> int:
    by_doi, by_ax = load_shard_refs(shards_dir)
    all_q = build_query_dois(by_doi, by_ax)
    # Interleave so every part gets a balanced mix of venues/years.
    my_q = all_q[part::parts]
    batches = [my_q[i:i + batch_size] for i in range(0, len(my_q), batch_size)]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"part-{part}.json"

    works: dict[str, dict] = {}
    done_batches: list[int] = []
    if out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        works.update(old.get("works") or {})
        # Batch indices depend on (parts, batch_size); keep fetched works but only
        # reuse the resume cursor when the partitioning matches.
        if old.get("parts") == parts and old.get("batchSize") == batch_size:
            done_batches = list(old.get("doneBatches") or [])
    done_set = set(done_batches)

    session = requests.Session()
    session.trust_env = False  # GitHub runner direct egress
    session.headers.update({"User-Agent": UA, "Accept": "application/json"})

    credits_used = 0
    consecutive_fail = 0
    stop_reason = "completed"
    t0 = time.time()
    for idx, batch in enumerate(batches):
        if idx in done_set:
            continue
        if credits_used >= max_credits:
            stop_reason = f"max_credits={max_credits} reached"
            break
        res, hdrs = fetch_batch(session, batch)
        credits_used += 1
        rem = hdrs.get("x-ratelimit-remaining")
        if hdrs.get("fatal_budget"):
            stop_reason = f"daily budget exhausted at batch {idx}: {hdrs}"
            print(stop_reason, flush=True)
            break
        if res is None:
            consecutive_fail += 1
            print(f"[part {part}] batch {idx} FAILED ({hdrs.get('http_error', 'err')}) consec={consecutive_fail}", flush=True)
            if consecutive_fail >= 8:
                stop_reason = f"too many consecutive failures ({consecutive_fail}) at batch {idx}"
                break
            continue
        consecutive_fail = 0
        for w in res:
            wid = w.get("id") or ""
            dois, axs = extract_work_info(w)
            c = int(w.get("cited_by_count") or 0)
            entry = works.get(wid)
            if entry is None or c >= entry.get("c", 0):
                prev_ax = set(entry.get("ax") or []) if entry else set()
                prev_d = set(entry.get("d") or []) if entry else set()
                entry = {
                    "c": c,
                    "d": sorted(prev_d | dois),
                    "ax": sorted(prev_ax | axs),
                }
                works[wid] = entry
            else:
                entry["d"] = sorted(set(entry.get("d") or []) | dois)
                entry["ax"] = sorted(set(entry.get("ax") or []) | axs)
        done_batches.append(idx)
        done_set.add(idx)
        if len(done_batches) % 50 == 0 or idx == len(batches) - 1:
            out_path.write_text(
                json.dumps({"part": part, "parts": parts, "batchSize": batch_size, "updatedAt": int(time.time()), "doneBatches": sorted(done_batches), "works": works}),
                encoding="utf-8",
            )
        if (len(done_batches)) % 50 == 0:
            el = time.time() - t0
            print(
                f"[part {part}] done={len(done_batches)}/{len(batches)} works={len(works)} "
                f"credits={credits_used} rem={rem} elapsed={el:.0f}s",
                flush=True,
            )
        # Gentle pacing so shared OpenAlex infrastructure is not hammered.
        time.sleep(0.35)

    out_path.write_text(
        json.dumps({
            "part": part,
            "parts": parts,
            "batchSize": batch_size,
            "updatedAt": int(time.time()),
            "stopReason": stop_reason,
            "creditsUsedThisRun": credits_used,
            "doneBatches": sorted(done_batches),
            "works": works,
        }),
        encoding="utf-8",
    )
    print(f"[part {part}] FINISHED reason={stop_reason} works={len(works)} creditsThisRun={credits_used} elapsed={time.time()-t0:.0f}s", flush=True)
    return 0


def merge_parts(parts_dir: Path = PARTS_DIR, shards_dir: Path = SHARDS, out_path: Path | None = None) -> dict:
    by_doi, by_ax = load_shard_refs(shards_dir)
    merged_works: dict[str, dict] = {}
    part_files = sorted(parts_dir.glob("part-*.json"))
    for pf in part_files:
        obj = json.loads(pf.read_text(encoding="utf-8"))
        for wid, entry in (obj.get("works") or {}).items():
            cur = merged_works.get(wid)
            if cur is None:
                merged_works[wid] = {"c": entry["c"], "d": set(entry.get("d") or []), "ax": set(entry.get("ax") or [])}
            else:
                cur["c"] = max(cur["c"], int(entry["c"]))
                cur["d"] |= set(entry.get("d") or [])
                cur["ax"] |= set(entry.get("ax") or [])

    # DOI match takes precedence (official version of record); fall back to arXiv work.
    citations: dict[str, dict] = {}
    for wid, entry in merged_works.items():
        c = int(entry["c"])
        for d in entry["d"]:
            for pid in by_doi.get(d, ()):
                if pid not in citations:
                    citations[pid] = {"c": c, "s": "doi"}
        for ax in entry["ax"]:
            for pid in by_ax.get(ax, ()):
                if pid not in citations:
                    citations[pid] = {"c": c, "s": "ax"}

    out_path = out_path or (parts_dir.parent / "citations.json")
    payload = {
        "source": "OpenAlex cited_by_count (DOI version-of-record preferred; arXiv work fallback)",
        "updatedAt": max((json.loads(pf.read_text(encoding="utf-8")).get("updatedAt", 0) for pf in part_files), default=int(time.time())),
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "count": len(citations),
        "partFiles": len(part_files),
        "papers": citations,
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"merged {len(part_files)} parts -> {len(citations)} papers with citations -> {out_path}", flush=True)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=None)
    ap.add_argument("--parts", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=80)
    ap.add_argument("--max-credits", type=int, default=850)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge_parts()
        return 0
    part = args.part if args.part is not None else 0
    return run_part(part, args.parts, args.batch_size, args.max_credits)


if __name__ == "__main__":
    sys.exit(main())
