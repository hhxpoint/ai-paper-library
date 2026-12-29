"""Award extraction from official pages and Jeff Huang's best-paper compilation.

All awards are ONLY joined onto an existing formally accepted baseline by exact normalized
title / official URL / OpenReview ID. Never creates a new library entry by itself.
"""
from __future__ import annotations

import re
from typing import Optional

from lxml import html as LH

from .http import HttpClient
from .normalize import clean_text, extract_or_id, norm_title, normalize_award_label
from .sources_virtual import fetch_iclr_blog_awards, parse_awards_detail

JH_VENUE_MAP = {
    "AAAI": "aaai",
    "ACL": "acl",
    "CVPR": "cvpr",
    "ICCV": "iccv",
    "ICML": "icml",
    "IJCAI": "ijcai",
    "KDD": "kdd",
    "NeurIPS": "neurips",
    "SIGGRAPH": "siggraph",
    "WWW": "www",
}


def fetch_jeff_huang(http: HttpClient) -> dict[int, dict[str, list[str]]]:
    html_text = http.get_text("https://jeffhuang.com/best_paper_awards/", ttl=86400 * 3, timeout=(10, 40), deadline=90, prefer="direct")
    return parse_jeff_huang(html_text)


def parse_jeff_huang(html_text: str) -> dict[int, dict[str, list[str]]]:
    doc = LH.fromstring(html_text.encode("utf-8") if isinstance(html_text, str) else html_text)
    result: dict[int, dict[str, list[str]]] = {}
    for table in doc.xpath("//table[@id]"):
        tid = table.get("id") or ""
        if not tid.isdigit() or len(tid) != 4:
            continue
        year = int(tid)
        if year < 2017:
            continue
        ymap: dict[str, list[str]] = {}
        cur_venue: Optional[str] = None
        for tr in table.xpath(".//tr"):
            ths = tr.xpath("./th[contains(@class,'category-name')]")
            if ths:
                th_txt = clean_text(ths[0].text_content())
                first_tok = th_txt.split(" ")[0] if th_txt else ""
                cur_venue = JH_VENUE_MAP.get(first_tok)
            if cur_venue is None:
                continue
            tds = [td for td in tr.xpath("./td") if "authors" not in (td.get("class") or "")]
            if not tds:
                continue
            title = clean_text(tds[0].text_content())
            if len(title) < 4 or title.startswith("http"):
                continue
            ymap.setdefault(cur_venue, []).append(title)
        result[year] = ymap
    return result


CVPR_BEST_URLS = {
    2023: ["https://cvpr.thecvf.com/Conferences/2023/Awards"],
    2024: ["https://cvpr.thecvf.com/Conferences/2024/News/Awards"],
    2025: ["https://cvpr.thecvf.com/Conferences/2025/News/Awards_Press"],
    2026: ["https://cvpr.thecvf.com/Conferences/2026/News/Best_Papers"],
}

_CVPR_LABEL_KINDS = (
    (re.compile(r"best\s+student\s+paper\s+honou?rable\s+mentions?$", re.I), "Best Student Paper Honorable Mention"),
    (re.compile(r"best\s+paper\s+honou?rable\s+mentions?$", re.I), "Honorable Mention"),
    (re.compile(r"honou?rable\s+mentions?$", re.I), "Honorable Mention"),
    (re.compile(r"best\s+student\s+papers?$", re.I), "Best Student Paper"),
    (re.compile(r"best\s+papers?$", re.I), "Best Paper"),
)


def _cvpr_label_from_text(txt: str) -> Optional[str]:
    t = re.sub(r"^CVPR\s+\d{4}\s*", "", txt.strip(), flags=re.I)
    t = t.rstrip(":").strip()
    for pat, lbl in _CVPR_LABEL_KINDS:
        if pat.fullmatch(t):
            return lbl
    return None


def parse_cvpr_best_news(html_text: str, year: int, virtual_id_to_title: Optional[dict[int, str]] = None) -> list[dict]:
    """Return [{'title': ..., 'pdf_url': ..., 'label': ...}] from official CVPR award news pages."""
    doc = LH.fromstring(html_text)
    body_roots = doc.xpath('//div[contains(@class,"main_content")]|//article|//div[contains(@class,"field--name-body")]')
    root = body_roots[0] if body_roots else doc

    virtual_id_to_title = virtual_id_to_title or {}
    out: list[dict] = []
    seen: set = set()
    cur_label: Optional[str] = None

    nodes = root.xpath(".//h2|.//h3|.//h4|.//h5|.//p|.//li|.//strong")
    for el in nodes:
        if el.tag == "strong" and el.getparent() is not None and el.getparent().tag in ("p", "li", "h2", "h3", "h4", "h5", "strong"):
            continue
        if el.xpath('ancestor::nav|ancestor::ul[contains(@class,"nav")]|ancestor::div[contains(@class,"nav")]'):
            continue
        if el.tag == "p" and el.xpath(".//p|.//li"):
            continue
        txt = clean_text(el.text_content())
        if len(txt) < 3 or txt.startswith("Select Year:"):
            continue
        low = txt.lower()

        if low.startswith(("longuet-higgins", "young researcher", "thomas huang", "award committee", "2024 recipient", "2025 recipient", "2026 recipient", "tcpami")) or re.match(r"^20\d\d\s+recipient\s*:", low):
            cur_label = None
            continue
        if el.tag == "li" and ("longuet-higgins" in low or "young researcher award" in low or "thomas huang" in low):
            cur_label = None
            continue

        # Pure label heading or standalone label paragraph
        lbl_only = _cvpr_label_from_text(txt)
        if lbl_only and len(txt) <= 70 and ":" not in txt and not low.startswith("best paper awards winners"):
            cur_label = lbl_only
            continue

        if el.tag in ("h2", "h3", "h4", "h5"):
            if any(k in low for k in ("demo", "tcpami", "contact us", "art", "committee", "longuet", "test of time", "about", "award selection")):
                cur_label = None
                continue
            m_head = re.match(r"^(?:CVPR\s+\d{4}\s+)?(Best Student Paper Honorable Mention|Best Paper Honorable Mention|Honorable Mention|Best Student Paper|Best Paper)\s*:\s*(.+)$", txt, re.I)
            if m_head:
                cur_label = normalize_award_label(m_head.group(1)) or m_head.group(1)
            else:
                cur_label = None
                continue

        block_label = cur_label
        if low.startswith("honorable mention (student)") or low.startswith("honourable mention (student)"):
            block_label = "Best Student Paper Honorable Mention"
        inline_prefix = re.match(r"^(?:CVPR\s+\d{4}\s*:?\s*)?(Best Student Paper Honorable Mention|Best Paper Honorable Mention|Honorable Mention|Best Student Paper|Best Paper)\s*:?\s+(.*)$", txt, re.I)
        if inline_prefix and (":" in txt[:50] or re.fullmatch(r"(?:CVPR\s+\d{4}\s+)?(?:Best Student Paper Honorable Mention|Best Paper Honorable Mention|Honorable Mention|Best Student Paper|Best Paper)", inline_prefix.group(0)[:len(txt)] or "", re.I)):
            block_label = normalize_award_label(inline_prefix.group(1)) or inline_prefix.group(1)
        if re.match(r"^(?:honou?rable\s+mentions?\b|there\s+also\s+were\b[^.]{0,60}honou?rable\s+mentions?)", low):
            block_label = "Honorable Mention"
        if low.startswith("about "):
            cur_label = None
            continue

        if block_label is None:
            continue

        found_links = 0
        link_titles: list[str] = []
        for a in el.xpath(".//a[@href]"):
            ah = a.get("href") or ""
            at = clean_text(a.text_content())
            if "openaccess.thecvf.com" in ah and (ah.endswith("_paper.pdf") or ah.endswith("_paper.html")):
                if "/2014/" in ah or "content_cvpr_2014" in ah:
                    continue
                key = ("url", ah)
                if key not in seen:
                    seen.add(key)
                    out.append({"title": "", "pdf_url": ah if ah.endswith(".pdf") else ah.replace(".html", ".pdf"), "page_url": ah if ah.endswith(".html") else ah.replace(".pdf", ".html"), "label": block_label})
                found_links += 1
                if at and len(at) >= 6 and at.lower() not in ("pdf", "paper", "here", "link"):
                    link_titles.append(at)
            m = re.search(r"/virtual/(\d+)/(?:poster|oral)/(\d+)", ah)
            if m:
                vid = int(m.group(2))
                t = virtual_id_to_title.get(vid)
                if not t and at and len(at) >= 6 and at.lower() not in ("pdf", "paper", "here", "link"):
                    t = re.sub(r"^(?:CVPR\s+\d{4}\s+)?(?:Best Student Paper Honorable Mention|Best Student Paper|Best Paper Honorable Mention|Best Paper|Honorable Mention)\s*:\s*", "", at, flags=re.I).strip()
                if t:
                    link_titles.append(t)
                found_links += 1

        if not found_links:
            if not link_titles:
                quoted = [q for q in re.findall(r"“([^”]{6,200})”", txt) if ";" not in q]
                if not quoted:
                    quoted = [q for q in re.findall(r'"([^"]{6,200})"', txt) if ";" not in q]
                for c in quoted:
                    key = ("t", norm_title(c))
                    if key and key not in seen:
                        seen.add(key)
                        link_titles.append(c)
            if not link_titles and el.tag in ("li", "strong", "p") and len(txt) <= 400:
                m_au = re.split(r",?\s*Authors\s*:\s*", txt, maxsplit=1, flags=re.I)
                if len(m_au) == 2 and 8 <= len(m_au[0].strip()) <= 200 and el.tag in ("li", "strong"):
                    link_titles.append(m_au[0].strip("“”\" ."))
                elif el.tag in ("li", "strong") and not el.xpath(".//a[@href]") and len(txt) <= 220:
                    low_txt = txt.lower()
                    if not low_txt.startswith(("authors:", "(", "in addition to")) and not txt.endswith(":") and "committee" not in low_txt:
                        clean_t = re.sub(r"^(?:CVPR\s+\d{4}\s+)?(?:Best Student Paper Honorable Mention|Best Paper Honorable Mention|Honorable Mention \(Student\)|Honorable Mention|Best Student Paper|Best Paper)\s*:\s*", "", txt.strip(), flags=re.I).strip("“”\" .")
                        if len(clean_t) >= 6:
                            link_titles.append(clean_t)

        for c in link_titles:
            nt_c = norm_title(c)
            if len(nt_c) < 8 or re.fullmatch(r"id\d+", nt_c):
                continue
            if ("t", nt_c) in seen:
                continue
            seen.add(("t", nt_c))
            out.append({"title": c, "label": block_label})
    return out


def fetch_cvpr_best_awards(http: HttpClient, year: int, virtual_items: list[dict]) -> list[dict]:
    id_map = {int(x["id"]): clean_text(x.get("name")) for x in virtual_items if isinstance(x.get("id"), int)}
    out: list[dict] = []
    for url in CVPR_BEST_URLS.get(year, []):
        try:
            html_text = http.get_text(url, ttl=86400 * 7, timeout=(8, 30), deadline=60)
            parsed = parse_cvpr_best_news(html_text, year, id_map)
            out.extend(parsed)
            print(f"[cvpr-best] {year} {url}: {len(parsed)} candidates", flush=True)
        except Exception as e:
            print(f"[cvpr-best] {year} {url} failed: {str(e)[:120]}", flush=True)
    return out


def collect_awards_for_year(http: HttpClient, venue_cfg: dict, year: int, jh_map: dict[int, dict[str, list[str]]]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Return (awards_by_norm_title, pres_highlight_titles_set or labels_by_or_id).

    Simpler contract: returns (awards_by_title: dict[str, list[str]], meta: dict) where meta may carry
    'highlight_titles': set(norm_title), 'or_awards': dict[or_id, list[str]].
    """
    vid = venue_cfg["id"]
    awards_by_title: dict[str, list[str]] = {}
    highlight_titles: set[str] = set()
    or_awards: dict[str, list[str]] = {}
    url_awards: dict[str, list[str]] = {}
    meta = {"awards_detail_labels": 0, "blog_awards": 0, "jh_titles": 0, "cvpr_best": 0}

    def add_title(title: str, label: str):
        nt = norm_title(title)
        if not nt:
            return
        if label == "Highlight":
            highlight_titles.add(nt)
            return
        bucket = awards_by_title.setdefault(nt, [])
        if label not in bucket:
            bucket.append(label)

    # 1) Official virtual awards_detail
    aw_url_tpl = venue_cfg.get("awardsUrl")
    if aw_url_tpl and vid in ("neurips", "icml", "iclr", "cvpr", "iccv", "eccv"):
        # Awards detail pages are valuable for NeurIPS/ICML/ICLR/CVPR-Highlight; ECCV sparse
        url = aw_url_tpl.format(year=year)
        base_host = f"{url.split('/virtual/')[0]}"
        try:
            html_text = http.get_text(url, ttl=86400 * 3, timeout=(8, 35), deadline=75)
            entries = parse_awards_detail(html_text, base_host)
            meta["awards_detail_labels"] = len(entries)
            for e in entries:
                raw_lbl = e["label"]
                # CVPR/ICCV awards_detail is Highlight list
                if vid in ("cvpr", "iccv") and ("highlight" in raw_lbl.lower() or raw_lbl.lower() in ("paper", "highlight paper")):
                    add_title(e["title"], "Highlight")
                    continue
                lbl = normalize_award_label(raw_lbl)
                if lbl and not (vid == "neurips" and "creative ai" in raw_lbl.lower()):
                    # Skip Test of Time papers whose title is from another year -> matching baseline filters automatically
                    add_title(e["title"], lbl)
        except Exception as e:
            print(f"[awards] awards_detail {vid} {year} failed: {str(e)[:100]}", flush=True)

    # 2) ICLR official blog announcements (Outstanding / HM)
    if vid == "iclr":
        try:
            blog = fetch_iclr_blog_awards(http, year)
            meta["blog_awards"] = len(blog)
            for b in blog:
                lbl = normalize_award_label(b["label"]) or b["label"]
                for oid in b.get("or_ids", []):
                    bucket = or_awards.setdefault(oid, [])
                    if lbl not in bucket:
                        bucket.append(lbl)
                if b.get("title"):
                    add_title(b["title"], lbl)
        except Exception as e:
            print(f"[awards] iclr blog {year} failed: {str(e)[:100]}", flush=True)

    # 3) Jeff Huang best paper list -> only joined to baseline by exact title
    jh_titles = (jh_map.get(year, {}) or {}).get(vid, [])
    meta["jh_titles"] = len(jh_titles)
    for t in jh_titles:
        add_title(t, "Best Paper")

    # 4) CVPR official Best news pages
    if vid == "cvpr":
        from .sources_virtual import fetch_virtual_json
        vc = venue_cfg.get("virtual") or {}
        vitems = fetch_virtual_json(http, vc.get("host", "https://cvpr.thecvf.com"), vc.get("prefix", "cvpr"), year) if vc else []
        best_entries = fetch_cvpr_best_awards(http, year, vitems)
        meta["cvpr_best"] = len(best_entries)
        for b in best_entries:
            lbl = normalize_award_label(b["label"]) or b["label"]
            if b.get("title"):
                add_title(b["title"], lbl)
            if b.get("pdf_url") or b.get("page_url"):
                for u in (b.get("pdf_url"), b.get("page_url")):
                    if u:
                        bucket = url_awards.setdefault(u, [])
                        if lbl not in bucket:
                            bucket.append(lbl)

    meta_out = {"highlight_titles": highlight_titles, "or_awards": or_awards, "url_awards": url_awards}
    return awards_by_title, meta_out
