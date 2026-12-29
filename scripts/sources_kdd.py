"""KDD official website track pages (2025+) and award pages."""
from __future__ import annotations

import json
import re
from urllib.parse import urljoin

from lxml import html as LH

from .http import HttpClient
from .normalize import clean_text, norm_title

KDD25_TRACK_PAGES = [
    ("research-track-papers-2/", None),
    ("applied-data-science-ads-track-papers-2/", "Applied Data Science"),
    ("datasets-and-benchmarks-track-papers-2/", "Datasets & Benchmarks"),
]



KDD_CYCLE_TRACK_MAP = {
    "rtp": None,
    "research": None,
    "research track": None,
    "ads": "Applied Data Science",
    "applied data science": "Applied Data Science",
    "dtb": "Datasets & Benchmarks",
    "datasets and benchmarks": "Datasets & Benchmarks",
    "datasets & benchmarks": "Datasets & Benchmarks",
    "ais": "AI for Sciences",
    "ai for sciences": "AI for Sciences",
    "ai4sciences": "AI for Sciences",
    "bsi": "Blue Sky Ideas",
    "blue sky ideas": "Blue Sky Ideas",
}


def _extract_js_array(src: str, start: int) -> list | None:
    """Decode a JS array literal containing string values with raw newlines."""
    out: list[str] = []
    in_str = False
    esc = False
    for ch in src[start:]:
        if in_str:
            if esc:
                out.append(ch)
                esc = False
            elif ch == "\\":
                out.append(ch)
                esc = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                continue
            else:
                out.append(ch)
        else:
            out.append(ch)
            if ch == '"':
                in_str = True
    cleaned = "".join(out).lstrip()
    try:
        arr, _ = json.JSONDecoder().raw_decode(cleaned)
        return arr if isinstance(arr, list) else None
    except Exception:
        return None


def parse_kdd_cycle_widget(html_text: str) -> list[dict]:
    """Parse embedded const cycle1Papers / cycle2Papers arrays on kdd<year>.kdd.org/papers/."""
    out: list[dict] = []
    seen_doi: set[str] = set()
    seen_title: set[str] = set()
    for m in re.finditer(r"(?:const|let|var)\s+cycle\d+Papers\s*=\s*", html_text):
        arr = _extract_js_array(html_text, m.end())
        if not arr:
            continue
        for it in arr:
            if not isinstance(it, dict):
                continue
            title = clean_text(it.get("title") or "")
            url = clean_text(it.get("url") or "") or ""
            dm = re.search(r"(10\.1145/\d+\.\d+)", url, re.I)
            doi = dm.group(1).lower() if dm else ""
            if not title:
                continue
            if doi:
                if doi in seen_doi:
                    continue
                seen_doi.add(doi)
            else:
                nt = norm_title(title)
                if not nt or nt in seen_title:
                    continue
                seen_title.add(nt)
            tcode = clean_text(it.get("track") or "").lower()
            tr = KDD_CYCLE_TRACK_MAP.get(tcode, tcode or None)
            authors = ""
            raw_au = clean_text(it.get("authors") or "")
            if raw_au:
                names = []
                for part in raw_au.split(";"):
                    nm = re.sub(r"\s*\([^)]*\)\s*$", "", part).strip()
                    if nm:
                        names.append(nm)
                authors = "; ".join(names)
            rec = {
                "t": title,
                "a": authors,
                "p": "Main",
                "tr": tr,
                "url": f"https://doi.org/{doi}" if doi else (url or None),
                "doi": doi or None,
            }
            if doi.startswith("10.1145/"):
                rec["pdf"] = f"https://dl.acm.org/doi/pdf/{doi}"
            out.append({k: v for k, v in rec.items() if v})
    return out


def fetch_kdd_official_year(http: HttpClient, year: int) -> list[dict]:
    home = f"https://kdd{year}.kdd.org/"
    out: list[dict] = []
    seen: set[str] = set()

    def parse_track_html(html_text: str, track_label: str | None) -> int:
        doc = LH.fromstring(html_text)
        added = 0
        for tr in doc.xpath("//tr"):
            tds = tr.xpath("./td")
            if len(tds) != 1:
                continue
            td = tds[0]
            strongs = td.xpath(".//strong")
            txt = td.text_content()
            m = re.search(r"10\.1145/\d+\.\d+", txt)
            if not m or not strongs:
                continue
            title = clean_text(strongs[0].text_content())
            if not title or len(title) < 4:
                continue
            doi = m.group(0).lower()
            key = doi
            if key in seen:
                continue
            seen.add(key)
            authors = ""
            # Next sibling <tr> holds 'Author (Aff); ...' row in KDD 2025 pages
            nxt = tr.getnext()
            if nxt is not None and nxt.tag == "tr" and not re.search(r"10\.1145/\d+\.\d+", nxt.text_content()):
                raw_au = clean_text(nxt.text_content())
                names = []
                for part in raw_au.split(";"):
                    nm = re.sub(r"\s*\([^)]*\)\s*$", "", part).strip()
                    if nm:
                        names.append(nm)
                authors = "; ".join(names)
            out.append({k: v for k, v in {
                "t": title,
                "a": authors,
                "p": "Main",
                "tr": track_label,
                "url": f"https://doi.org/{doi}",
                "pdf": f"https://dl.acm.org/doi/pdf/{doi}",
                "doi": doi,
            }.items() if v})
            added += 1
        return added

    if year >= 2026:
        papers_url = urljoin(home, "papers/")
        try:
            html_text = http.get_text(papers_url, ttl=86400, timeout=(8, 30), deadline=60)
            cycle_recs = parse_kdd_cycle_widget(html_text)
            for r in cycle_recs:
                d = r.get("doi")
                if d and d in seen:
                    continue
                if d:
                    seen.add(d)
                out.append(r)
            if out:
                print(f"[kdd] {year} cycle widget from {papers_url}: {len(out)} papers", flush=True)
                return out
        except Exception as e:
            print(f"[kdd] {year} cycle widget error: {str(e)[:100]}", flush=True)

    if year >= 2025:
        for rel, tr_label in KDD25_TRACK_PAGES:
            candidates = [urljoin(home, rel)]
            # Handle sites linking with /kdd2025/ prefix
            alt = urljoin(home, f"kdd{year}/{rel}")
            candidates.append(alt)
            ok = False
            for u in candidates:
                try:
                    html_text = http.get_text(u, ttl=86400 * 7, timeout=(8, 30), deadline=60)
                    if "10.1145" not in html_text:
                        continue
                    n = parse_track_html(html_text, tr_label)
                    if n > 0:
                        print(f"[kdd] {year} {tr_label or 'Research'} from {u}: {n} papers", flush=True)
                        ok = True
                        break
                except Exception as e:
                    print(f"[kdd] {year} {u} error: {str(e)[:100]}", flush=True)
            if not ok:
                print(f"[kdd] WARNING {year} {rel} could not be fetched", flush=True)
    return out
