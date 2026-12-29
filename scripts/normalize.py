"""Title/author/presentation/award normalization and BibTeX generation."""
from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from typing import Iterable, Optional

_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9:-]*(?:\s[^>]*)?>")
_WS_RE = re.compile(r"\s+")
_OR_ID_RE = re.compile(r"openreview\.net/(?:forum|pdf)\?id=([A-Za-z0-9_-]+)")

PRES_ORDER = {
    "Oral": 6,
    "Spotlight": 5,
    "Highlight": 4,
    "Long": 4,
    "Poster": 3,
    "Short": 3,
    "Main": 2,
    "Findings": 1,
    "Demo": 1,
}


def clean_text(s: Optional[str]) -> str:
    if not s:
        return ""
    t = _TAG_RE.sub(" ", s)
    t = html.unescape(t)
    t = t.replace("\xa0", " ")
    return _WS_RE.sub(" ", t).strip()


def norm_title(t: Optional[str]) -> str:
    t = clean_text(t)
    nfkd = unicodedata.normalize("NFKD", t)
    ascii_str = nfkd.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "", ascii_str.lower())


def split_authors(s: Optional[str], sep: str = ";") -> list[str]:
    if not s:
        return []
    parts = s.split(sep) if sep in s else re.split(r"\s+(?:and|&)\s+", s)
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        name = clean_text(p).strip(" ,;")
        if not name or len(name) < 2:
            continue
        key = name.lower()
        if key not in seen:
            seen.add(key)
            out.append(name)
    return out


def dedup_keep_order(items: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for x in items:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def extract_or_id(*urls: Optional[str]) -> Optional[str]:
    for u in urls:
        if not u:
            continue
        m = _OR_ID_RE.search(u)
        if m:
            return m.group(1)
    return None


def or_links(or_id: str) -> tuple[str, str]:
    return (f"https://openreview.net/forum?id={or_id}", f"https://openreview.net/pdf?id={or_id}")


def pres_rank(p: str) -> int:
    return PRES_ORDER.get(p, 2)


def better_pres(a: str, b: str) -> str:
    """Return higher-tier presentation label between a and b."""
    if b in ("Findings", "Demo") and a != b:
        return a if pres_rank(a) > pres_rank(b) else b
    return a if pres_rank(a) >= pres_rank(b) else b


def pres_from_virtual(item: dict) -> tuple[str, Optional[str]]:
    d = str(item.get("decision") or "").lower()
    et = str(item.get("event_type") or item.get("eventtype") or "").lower()
    sess = str(item.get("session") or "").lower()
    raw_decision = clean_text(str(item.get("decision") or ""))
    if "notable-top-5%" in d or "notable top 5%" in d or "top-5%" in d or "top 5%" in d:
        return "Spotlight", "Notable Top 5%"
    if "notable-top-25%" in d or "notable top 25%" in d or "top-25%" in d or "top 25%" in d:
        return "Poster", "Notable Top 25%"
    blob = f"{d} | {et}"
    if "oral" in blob:
        return "Oral", raw_decision if raw_decision.lower().startswith("accept") and raw_decision.lower() not in ("accept (oral)",) else None
    if "spotlight" in blob:
        return "Spotlight", None
    if "highlight" in blob:
        return "Highlight", None
    if "poster" in blob:
        return "Poster", None
    if "oral" in sess or "spotlight" in sess:
        return ("Oral" if "oral" in sess else "Spotlight"), None
    if "poster" in sess:
        return "Poster", None
    return "Main", None


AWARD_CANON = {
    "best paper award": "Best Paper",
    "best paper awards": "Best Paper",
    "best papers": "Best Paper",
    "best paper": "Best Paper",
    "best student paper award": "Best Student Paper",
    "best student paper": "Best Student Paper",
    "best student paper awards": "Best Student Paper",
    "outstanding paper award": "Outstanding Paper",
    "outstanding paper awards": "Outstanding Paper",
    "outstanding papers": "Outstanding Paper",
    "outstanding paper": "Outstanding Paper",
    "honorable mention": "Honorable Mention",
    "honourable mention": "Honorable Mention",
    "honorable mentions": "Honorable Mention",
    "best paper honorable mention": "Honorable Mention",
    "best paper honourable mention": "Honorable Mention",
    "best paper runner-up": "Best Paper Runner-up",
    "best paper runner up": "Best Paper Runner-up",
    "best paper runner-up award": "Best Paper Runner-up",
    "best paper runner-up awards": "Best Paper Runner-up",
    "best paper runner-ups": "Best Paper Runner-up",
    "test of time": "Test of Time",
    "test of time award": "Test of Time",
    "test-of-time": "Test of Time",
    "highlight": "Highlight",
    "highlights": "Highlight",
}


def normalize_award_label(raw: Optional[str]) -> Optional[str]:
    s = clean_text(raw)
    if not s or len(s) > 120:
        return None
    low = s.lower().strip(" .:")
    if low in AWARD_CANON:
        return AWARD_CANON[low]
    if low in ("best paper awards", "best papers"):
        return "Best Paper"
    if low in ("best student paper awards",):
        return "Best Student Paper"
    if "test of time" in low:
        return "Test of Time"
    if "runner" in low and "best paper" in low:
        return "Best Paper Runner-up"
    if "honorable mention" in low or "honourable mention" in low:
        if "student" in low and ("best" in low or "paper" in low):
            return "Best Student Paper Honorable Mention"
        return "Honorable Mention"
    if "award candidate" in low or "best paper candidate" in low:
        return "Award Candidate"
    if low.startswith("best paper"):
        return "Best Paper" if low == "best papers" or low == "best paper" else s
    if low.startswith("outstanding paper"):
        return "Outstanding Paper" if low in ("outstanding papers",) else s
    return s


def make_record_id(venue: str, year: int, title: str, suffix: str = "") -> str:
    key = f"{venue}|{year}|{norm_title(title)}|{suffix}"
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    return f"{venue}-{year}-{h}"


def _bib_escape(s: str) -> str:
    s = s.replace("\\", " ")
    s = s.replace("%", "\\%").replace("&", "\\&").replace("#", "\\#").replace("_", "\\_")
    s = s.replace("{", "").replace("}", "")
    return _WS_RE.sub(" ", s).strip()


def bibtex_key(paper: dict, venue_abbr: str) -> str:
    authors = [a.strip() for a in (paper.get("a") or "").split(";") if a.strip()]
    last = "anon"
    if authors:
        last_tok = re.sub(r"[^A-Za-z]", "", authors[0].split()[-1]) if authors[0].split() else ""
        last = last_tok.lower() or "anon"
    first_word = "paper"
    for w in re.findall(r"[A-Za-z]+", paper.get("t", "")):
        if w.lower() not in ("a", "an", "the", "on", "of", "for", "in", "and", "to", "with", "via"):
            first_word = w.lower()
            break
    return f"{last}{paper.get('y', '')}{first_word}"


def to_bibtex(paper: dict, venue_meta: dict) -> str:
    key = bibtex_key(paper, venue_meta.get("abbr", paper.get("v", "")))
    title = _bib_escape(paper.get("t", ""))
    authors = [a.strip() for a in (paper.get("a") or "").split(";") if a.strip()]
    lines = [f"@inproceedings{{{key},"]
    lines.append(f"  title = {{{{{title}}}}},")
    if authors:
        au = " and ".join(_bib_escape(a) for a in authors)
        lines.append(f"  author = {{{au}}},")
    booktitle = venue_meta.get("booktitle", venue_meta.get("full", paper.get("v", "")))
    lines.append(f"  booktitle = {{{_bib_escape(booktitle)}}},")
    lines.append(f"  year = {{{paper.get('y')}}},")
    if paper.get("doi"):
        lines.append(f"  doi = {{{paper['doi']}}},")
    url = paper.get("url") or paper.get("pdf")
    if url:
        lines.append(f"  url = {{{url}}},")
    lines.append("}")
    return "\n".join(lines)
