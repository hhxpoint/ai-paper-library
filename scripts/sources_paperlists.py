"""PaperCopilot community paperlists: strict acceptance filtering and supplementary fields."""
from __future__ import annotations

import json
import re
from typing import Optional

from .http import HttpClient
from .normalize import (
    clean_text,
    extract_or_id,
    norm_title,
    or_links,
    split_authors,
)

PC_REPO = "PaperCopilot/paperlists"
LFS_PATHS = {"iclr/iclr2025.json", "iclr/iclr2026.json", "iclr/iclr2027.json", "nips/nips2026.json"}

# Strictly accepted statuses in PaperCopilot (never include Reject / Withdraw / Desk Reject / Workshop / Journal)
ACCEPTED_PC_STATUS = {
    "Poster", "Oral", "Spotlight", "Highlight", "Talk", "Top-25%", "Top-5%",
    "Technical Paper", "TOG Paper",
}
REJECT_SUBSTR = ("reject", "withdraw", "desk", "workshop", "journal", "blog track")


PC_TRACK_LABELS = {
    "applied data science": "Applied Data Science",
    "ads": "Applied Data Science",
    "datasets and benchmarks": "Datasets & Benchmarks",
    "datasets & benchmarks": "Datasets & Benchmarks",
}


def pc_is_accepted(status: Optional[str], track: Optional[str] = None, venue_id: str = "") -> bool:
    s = clean_text(status)
    tr = clean_text(track)
    low_tr = tr.lower()
    if venue_id == "kdd":
        if low_tr not in ("main", "main track", "applied data science", "ads", "research"):
            return False
        return not any(bad in s.lower() for bad in REJECT_SUBSTR)
    if venue_id == "siggraph":
        # Archival full papers only; Poster rows repeat the same poster across multiple poster sessions.
        return s in ("Technical Paper", "TOG Paper") and not any(bad in low_tr for bad in REJECT_SUBSTR)
    if tr and low_tr not in ("main", "main track"):
        return False
    low = s.lower()
    if any(bad in low for bad in REJECT_SUBSTR):
        return False
    if s in ACCEPTED_PC_STATUS:
        return True
    if low in ("award candidate", "best paper", "outstanding paper"):
        return True
    return False


def pc_pres(status: Optional[str]) -> tuple[str, Optional[str]]:
    s = clean_text(status)
    low = s.lower()
    if low == "oral" or low == "talk":
        return ("Oral", "Talk" if low == "talk" else None)
    if low == "spotlight":
        return "Spotlight", None
    if low == "top-5%":
        return "Spotlight", "Notable Top 5%"
    if low == "top-25%":
        return "Poster", "Notable Top 25%"
    if low == "highlight":
        return "Highlight", None
    if low == "poster":
        return "Poster", None
    return "Main", None


def load_pc_file(http: HttpClient, path: str) -> list[dict]:
    if path in LFS_PATHS:
        raw = http.github_lfs_raw(PC_REPO, path, ref="main")
    else:
        raw = http.github_raw(PC_REPO, path, ref="main")
    return json.loads(raw.decode("utf-8"))


def pc_record_from_row(row: dict, venue_id: str, year: int) -> Optional[dict]:
    title = clean_text(row.get("title"))
    if not title:
        return None
    status = row.get("status")
    track = row.get("track")
    if not pc_is_accepted(status, track, venue_id):
        return None

    authors_raw = row.get("author") or ""
    sep = ";"
    if venue_id == "siggraph" and ";" not in authors_raw:
        sep = ","
    authors = split_authors(authors_raw, sep=sep)

    pres, pres_raw = pc_pres(status)
    if venue_id == "siggraph":
        pres = "Main"
        pres_raw = clean_text(status) if status else None
    tr = PC_TRACK_LABELS.get(clean_text(track).lower()) if track else None

    pdf = clean_text(row.get("pdf")) or None
    url_paper = clean_text(row.get("url_paper")) or None
    site = clean_text(row.get("site")) or clean_text(row.get("openreview")) or url_paper or None
    or_id = extract_or_id(site)
    if not or_id and venue_id in ("iclr", "www", "acmmm"):
        rid = str(row.get("id") or "").strip()
        if re.fullmatch(r"[A-Za-z0-9_-]{8,12}", rid) and not rid.isdigit():
            or_id = rid
    if or_id:
        forum, or_pdf = or_links(or_id)
        site = forum
        if not pdf and venue_id in ("iclr", "www"):
            pdf = or_pdf
    elif site and not site.startswith("http"):
        site = None

    url = site or pdf
    doi = clean_text(row.get("doi")) or None
    if doi and doi.startswith("https://doi.org/"):
        doi = doi[len("https://doi.org/"):]
    if not doi and row.get("bibtex"):
        m = re.search(r"doi\s*=\s*[\{\"]([^}\"]+)[\}\"]", str(row["bibtex"]), re.I)
        if m:
            doi = m.group(1).strip()

    rec = {
        "t": title,
        "a": "; ".join(authors),
        "ab": clean_text(row.get("abstract")) or None,
        "p": pres,
        "pr": pres_raw,
        "tr": tr,
        "area": clean_text(row.get("primary_area"))[:80] if row.get("primary_area") else None,
        "url": url,
        "pdf": pdf,
        "or": site if or_id else None,
        "doi": doi,
        "prj": clean_text(row.get("project")) or clean_text(row.get("github")) or None,
        "aff": None,
    }
    # If DOI known and pdf missing, give official landing page by DOI
    if rec["doi"] and not rec["url"]:
        rec["url"] = f"https://doi.org/{rec['doi']}"
    if rec["prj"] and rec["prj"] == rec["url"]:
        pass
    return {k: v for k, v in rec.items() if v not in (None, "")}


def fetch_pc_supplement(http: HttpClient, dir_name: str, venue_id: str, year: int) -> list[dict]:
    path = f"{dir_name}/{dir_name}{year}.json"
    try:
        rows = load_pc_file(http, path)
    except Exception as e:
        print(f"[pc] skip {path}: {type(e).__name__} {str(e)[:120]}", flush=True)
        return []
    out: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        rec = pc_record_from_row(row, venue_id, year)
        if rec is None:
            continue
        key = norm_title(rec["t"])
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out
