"""Official proceedings baselines: NeurIPS, PMLR, CVF OpenAccess, ECVA, IJCAI, ACL Anthology."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Optional
from urllib.parse import urljoin

from lxml import html as LH

from .http import FetchError, HttpClient
from .normalize import clean_text, extract_or_id, norm_title, normalize_award_label, or_links, split_authors

_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>)\]]+")


def _bare_doi(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    m = _DOI_RE.search(raw)
    if not m:
        return None
    d = m.group(0).rstrip(".;,)")
    return d


def _cls(cls_name: str) -> str:
    return f"contains(concat(' ', normalize-space(@class), ' '), ' {cls_name} ')"


# ---------------------------------------------------------------- NeurIPS

def fetch_neurips_proceedings(http: HttpClient, year: int) -> list[dict]:
    base_url = f"https://proceedings.neurips.cc/paper_files/paper/{year}"
    root_html = http.get_text(base_url, ttl=86400 * 30, timeout=(10, 40), deadline=180, prefer="direct")
    doc = LH.fromstring(root_html)

    pages = [base_url]
    for a in doc.xpath("//a[@href]"):
        href = a.get("href") or ""
        if re.search(r"main-conference", href, re.I):
            full = urljoin(base_url + "/", href)
            if full not in pages:
                pages.append(full)

    out: list[dict] = []
    seen: set[str] = set()
    abs_re = re.compile(r"-Abstract(?:-Conference)?\.html$")
    for page_url in pages:
        page_html = http.get_text(page_url, ttl=86400 * 30, timeout=(10, 40), deadline=180, prefer="direct")
        pdoc = LH.fromstring(page_html)
        for a in pdoc.xpath("//a[@href]"):
            href = a.get("href") or ""
            if not abs_re.search(href):
                continue
            title = clean_text(a.text_content())
            if not title or len(title) < 4:
                continue
            nt = norm_title(title)
            if nt in seen:
                continue
            seen.add(nt)
            abs_url = urljoin(page_url, href)
            pdf_url = abs_url[:-len(".html")].replace("-Abstract", "-Paper") + ".pdf"
            out.append({
                "t": title,
                "p": "Main",
                "url": abs_url,
                "pdf": pdf_url,
            })
    return out


# ---------------------------------------------------------------- PMLR / ICML

def discover_icml_volumes(http: HttpClient) -> dict[int, str]:
    root_html = http.get_text("https://proceedings.mlr.press/", ttl=86400 * 7, timeout=(10, 30))
    doc = LH.fromstring(root_html)
    found: dict[int, str] = {}
    for a in doc.xpath("//a[@href]"):
        href = (a.get("href") or "").strip()
        if not re.fullmatch(r"\.?/?v\d+/?", href):
            continue
        vol = re.search(r"v(\d+)", href).group(0)
        parent_txt = clean_text(a.getparent().text_content()) if a.getparent() is not None else clean_text(a.text_content())
        m = re.search(r"^Volume\s+\d+\s+(?:Proceedings of ICML\s+(\d{4})|ICML\s+(\d{4})\s+Proceedings)\s*$", parent_txt)
        if m:
            year = int(m.group(1) or m.group(2))
            found[year] = vol
    return found


def fetch_pmlr_icml(http: HttpClient, year: int, vol: str) -> list[dict]:
    url = f"https://proceedings.mlr.press/{vol}/"
    html_text = http.get_text(url, ttl=86400 * 30, timeout=(10, 40), deadline=200)
    doc = LH.fromstring(html_text)
    out: list[dict] = []
    seen: set[str] = set()
    for div in doc.xpath(f"//div[{_cls('paper')}]"):
        title_els = div.xpath("./p[contains(@class,'title')]")
        if not title_els:
            continue
        title = clean_text(title_els[0].text_content())
        if not title:
            continue
        nt = norm_title(title)
        if nt in seen:
            continue
        seen.add(nt)
        auth_els = div.xpath(".//span[contains(@class,'authors')]")
        authors = []
        if auth_els:
            raw_a = auth_els[0].text_content().replace("\xa0", " ")
            authors = [clean_text(x) for x in raw_a.split(",") if clean_text(x)]
        abs_url = pdf_url = or_url = None
        for a in div.xpath(".//a[@href]"):
            txt = clean_text(a.text_content()).lower()
            href = a.get("href") or ""
            if txt == "abs" and not abs_url:
                abs_url = urljoin(url, href)
            elif "pdf" in txt and not pdf_url:
                pdf_url = urljoin(url, href)
            elif "openreview" in txt and href.startswith("http"):
                or_url = href
        or_id = extract_or_id(or_url)
        if or_id:
            forum, _ = or_links(or_id)
            or_url = forum
        out.append({k: v for k, v in {
            "t": title,
            "a": "; ".join(authors),
            "p": "Poster",
            "url": abs_url or url,
            "pdf": pdf_url,
            "or": or_url,
        }.items() if v})
    return out


# ---------------------------------------------------------------- CVF OpenAccess

def _cvf_legacy_day_candidates(conf: str, year: int, html_text: str) -> list[str]:
    import datetime as _dt
    found: list[str] = []
    for m in re.findall(r"(?:day=)(\d{4}-\d{2}-\d{2})", html_text):
        if m not in found:
            found.append(m)
    explicit = {
        ("CVPR", 2018): ("2018-06-19", "2018-06-21"),
        ("CVPR", 2019): ("2019-06-16", "2019-06-20"),
        ("CVPR", 2020): ("2020-06-14", "2020-06-19"),
        ("ICCV", 2019): ("2019-10-27", "2019-11-02"),
    }
    pair = explicit.get((conf.upper(), year))
    if pair is None and year < 2021:
        pair = (f"{year}-06-14", f"{year}-06-23") if conf.upper() == "CVPR" else (f"{year}-10-25", f"{year}-11-03")
    if pair is None:
        pair = (f"{year}-06-14", f"{year}-06-23") if conf.upper() == "CVPR" else (f"{year}-10-25", f"{year}-11-03")
    if pair:
        d0 = _dt.date.fromisoformat(pair[0])
        d1 = _dt.date.fromisoformat(pair[1])
        cur = d0
        while cur <= d1:
            s = cur.isoformat()
            if s not in found:
                found.append(s)
            cur += _dt.timedelta(days=1)
    return found


def fetch_cvf_openaccess(http: HttpClient, conf: str, year: int) -> list[dict]:
    page_url = f"https://openaccess.thecvf.com/{conf}{year}?day=all"
    html_text = http.get_text(
        page_url, ttl=86400 * 14, timeout=(10, 60), deadline=220, retries=3
    )
    out = _parse_cvf_html(html_text)
    if out:
        return out
    # Legacy CVF OpenAccess pages reject day=all with MySQL Error 1525; iterate conference days instead
    out = []
    seen: set[str] = set()
    for day in _cvf_legacy_day_candidates(conf, year, html_text):
        day_url = f"https://openaccess.thecvf.com/{conf}{year}?day={day}"
        try:
            d_html = http.get_text(day_url, ttl=86400 * 30, timeout=(8, 40), deadline=120, retries=3)
        except Exception as e:
            print(f"[cvf] {conf} {year} day {day} failed: {str(e)[:90]}", flush=True)
            continue
        for r in _parse_cvf_html(d_html):
            nt = norm_title(r["t"])
            if nt and nt not in seen:
                seen.add(nt)
                out.append(r)
    return out


def _parse_cvf_html(html_text: str) -> list[dict]:
    doc = LH.fromstring(html_text)
    dts = doc.xpath(f"//dt[{_cls('ptitle')}]")
    out: list[dict] = []
    seen: set[str] = set()
    for dt in dts:
        anchors = dt.xpath(".//a[@href]")
        if not anchors:
            continue
        a0 = anchors[0]
        title = clean_text(a0.text_content())
        href = a0.get("href") or ""
        if not title or "supp" in href.lower():
            continue
        nt = norm_title(title)
        if nt in seen:
            continue
        seen.add(nt)
        page_link = urljoin("https://openaccess.thecvf.com/", href)
        pdf_url = None
        doi = None
        authors: list[str] = []
        sib = dt.getnext()
        steps = 0
        while sib is not None and sib.tag != "dt" and steps < 5:
            if sib.tag == "dd":
                txt = clean_text(sib.text_content())
                links = sib.xpath(".//a[@href]")
                is_links_dd = any((a.get("href") or "").endswith(".pdf") for a in links)
                if not is_links_dd and not authors and len(txt) > 3:
                    a_names = [clean_text(a.text_content()) for a in sib.xpath(".//a") if a.text_content() and a.text_content().strip()]
                    if a_names:
                        authors = [x.rstrip(" *").strip() for x in a_names if x.rstrip(" *").strip()]
                    else:
                        authors = [clean_text(x).rstrip("*").strip() for x in re.split(r",| and ", txt) if clean_text(x).strip(" *")]
                for a in links:
                    ah = a.get("href") or ""
                    at = clean_text(a.text_content()).lower()
                    if ah.endswith(".pdf") and "supplemental" not in ah and "supp" not in at and not pdf_url:
                        pdf_url = urljoin("https://openaccess.thecvf.com/", ah)
                    d = _bare_doi(ah)
                    if d and doi is None:
                        doi = d
            sib = sib.getnext()
            steps += 1
        out.append({k: v for k, v in {
            "t": title,
            "a": "; ".join(authors),
            "p": "Poster",
            "url": page_link,
            "pdf": pdf_url,
            "doi": doi,
        }.items() if v})
    return out


# ---------------------------------------------------------------- ECVA

def fetch_ecva_all(http: HttpClient, years: list[int]) -> dict[int, list[dict]]:
    html_text = http.get_text("https://www.ecva.net/papers.php", ttl=86400 * 14, timeout=(10, 60), deadline=200)
    doc = LH.fromstring(html_text)
    result: dict[int, list[dict]] = {y: [] for y in years}
    seen: dict[int, set[str]] = {y: set() for y in years}
    for dt in doc.xpath(f"//dt[{_cls('ptitle')}]"):
        anchors = dt.xpath(".//a[@href]")
        if not anchors:
            continue
        title = clean_text(anchors[0].text_content())
        html_href = anchors[0].get("href") or ""
        if not title:
            continue
        pdf_url = doi = None
        authors: list[str] = []
        year = None
        m_html = re.search(r"eccv_(\d{4})", html_href)
        if m_html:
            year = int(m_html.group(1))
        sib = dt.getnext()
        steps = 0
        while sib is not None and sib.tag != "dt" and steps < 4:
            if sib.tag == "dd":
                txt = clean_text(sib.text_content())
                links = sib.xpath(".//a[@href]")
                has_pdf = any(ah.get("href", "").endswith(".pdf") and "supp" not in ah.get("href", "") for ah in links)
                if not authors and not has_pdf and len(txt) > 3:
                    raw_a = re.sub(r"\*", "", txt)
                    authors = [clean_text(x) for x in re.split(r",| and ", raw_a) if clean_text(x)]
                for a in links:
                    ah = a.get("href") or ""
                    at = clean_text(a.text_content()).lower()
                    if ah.endswith(".pdf") and "supp" not in ah and "supplementary" not in at and not pdf_url:
                        pdf_url = urljoin("https://www.ecva.net/", ah)
                        mm = re.search(r"eccv_(\d{4})", ah)
                        if mm:
                            year = int(mm.group(1))
                    if "doi" in at or "doi.org" in ah or "link.springer.com/chapter/" in ah:
                        d = _bare_doi(ah)
                        if d:
                            doi = d
            sib = sib.getnext()
            steps += 1
        if year not in result or not title:
            continue
        nt = norm_title(title)
        if nt in seen[year]:
            continue
        seen[year].add(nt)
        page_link = urljoin("https://www.ecva.net/", html_href)
        result[year].append({k: v for k, v in {
            "t": title,
            "a": "; ".join(authors),
            "p": "Poster",
            "url": page_link,
            "pdf": pdf_url,
            "doi": doi,
        }.items() if v})
    return result


# ---------------------------------------------------------------- IJCAI

def fetch_ijcai_year(http: HttpClient, year: int) -> list[dict]:
    page_url = f"https://www.ijcai.org/proceedings/{year}/"
    html_text = http.get_text(page_url, ttl=86400 * 14, timeout=(10, 40), deadline=180)
    doc = LH.fromstring(html_text)
    out: list[dict] = []
    seen: set[str] = set()
    for sec in doc.xpath(f"//section[{_cls('section')}]"):
        # Only top-level track sections; Main Track nests subject-area sections inside itself
        if sec.xpath(f"ancestor::section[{_cls('section')}]"):
            continue
        h_els = sec.xpath("./h2|./h3|./div/h2|./div/h3")
        if not h_els:
            h_els = sec.xpath(".//h2|.//h3")[:1]
        sec_title = clean_text(h_els[0].text_content()) if h_els else ""
        if not sec_title:
            continue
        # Exclude invited reprints / non-archival tracks; keep special research tracks labelled via tr
        if any(bad in sec_title.lower() for bad in ("sister", "workshop", "tutorial", "journal", "doctoral consortium", "early career", "keynote")):
            continue
        is_main = sec_title.strip().lower() == "main track"
        lis = sec.xpath(f".//li[{_cls('paper_wrapper')}]")
        for li in lis:
            t_els = li.xpath(".//a[contains(@class,'title')]")
            if not t_els:
                continue
            title = clean_text(t_els[0].text_content())
            if not title:
                continue
            nt = norm_title(title)
            if nt in seen:
                continue
            seen.add(nt)
            url = urljoin(page_url, t_els[0].get("href") or "")
            authors = [clean_text(a.text_content()) for a in li.xpath(f".//div[{_cls('authors')}]//a") if clean_text(a.text_content())]
            doi = None
            for a in li.xpath(".//a[contains(@href,'doi.org')]"):
                doi = _bare_doi(a.get("href"))
            if not doi:
                doi = _bare_doi(li.text_content())
            pdf_url = None
            for a in li.xpath(".//a[@href]"):
                ah = a.get("href") or ""
                if ah.endswith(".pdf"):
                    pdf_url = urljoin(page_url, ah)
                    break
            area = None
            prev_h = li.xpath("preceding::h3[contains(@class,'volume-subsection')][1]")
            if prev_h:
                area = clean_text(prev_h[0].text_content())[:100]
            out.append({k: v for k, v in {
                "t": title,
                "a": "; ".join(authors),
                "p": "Main",
                "tr": None if is_main else sec_title[:80],
                "area": area,
                "url": url,
                "pdf": pdf_url,
                "doi": doi,
            }.items() if v})
    return out


# ---------------------------------------------------------------- ACL Anthology XML

_VID_MAP_MAIN = {
    "long": ("Long", None),
    "short": ("Short", None),
    "main": ("Main", None),
    "industry": ("Main", "Industry Track"),
}
_VID_SKIP = {"srw", "tutorials", "tutorial", "frontmatter"}


def _el_text(el) -> str:
    return clean_text("".join(el.itertext())) if el is not None else ""


def parse_anthology_xml(raw: bytes, conf_prefix: str, year: int, findings_filter: bool = False) -> list[dict]:
    root = ET.fromstring(raw)
    coll_id = root.get("id") or f"{year}.{conf_prefix}"
    out: list[dict] = []
    for vol in root.findall("volume"):
        vid = (vol.get("id") or "").lower()
        if vid in _VID_SKIP:
            continue
        bt = _el_text(vol.find("meta/booktitle"))
        if findings_filter:
            # In YYYY.findings.xml, match volumes belonging to this specific venue (avoid naacl matching 'acl')
            vol_l = vid.lower()
            bt_l = bt.lower()
            pat = rf"(?<![a-z]){re.escape(conf_prefix.lower())}(?![a-z])"
            if not (re.search(pat, vol_l) or re.search(pat, bt_l)):
                continue
            pres, tr = "Findings", "Findings"
        else:
            if "findings" in vid:
                pres, tr = "Findings", "Findings"
            elif vid in _VID_MAP_MAIN:
                pres, tr = _VID_MAP_MAIN[vid]
            elif vid in ("demo", "demos") or "demonstration" in bt.lower():
                pres, tr = "Demo", "Demo Track"
            elif "srw" in vid or "student research" in bt.lower() or "tutorial" in bt.lower():
                continue
            elif vid in ("long", "short"):
                pres, tr = _VID_MAP_MAIN[vid]
            else:
                # Other named tracks (theme, clinical, etc.) labelled honestly as special tracks
                if any(k in bt.lower() for k in ("workshop", "tutorial", "student research")):
                    continue
                pres, tr = "Main", (vid.replace("-", " ").title() if vid else "Special Track")
        for p in vol.findall("paper"):
            if p.get("type") == "frontmatter":
                continue
            pid = p.get("id")
            title = _el_text(p.find("title"))
            if not title or pid is None:
                continue
            aid = f"{coll_id}-{vid}-{pid}" if coll_id[:4].isdigit() else f"{coll_id}-{pid}"
            authors = []
            for au in p.findall("author"):
                parts = []
                for tag in ("first", "middle", "last"):
                    v = au.findtext(tag)
                    if v and v.strip():
                        parts.append(v.strip())
                name = clean_text(" ".join(parts))
                if name:
                    authors.append(name)
            ab = _el_text(p.find("abstract"))
            doi = p.findtext("doi") or f"10.18653/v1/{aid}"
            awards = []
            for aw in p.findall("award"):
                lbl = normalize_award_label(aw.get("name") or aw.text)
                if lbl and lbl not in awards:
                    awards.append(lbl)
            out.append({k: v for k, v in {
                "t": title,
                "a": "; ".join(authors),
                "ab": ab,
                "p": pres,
                "tr": tr,
                "aw": awards,
                "url": f"https://aclanthology.org/{aid}/",
                "pdf": f"https://aclanthology.org/{aid}.pdf",
                "doi": doi,
            }.items() if v})
    return out


def fetch_anthology_year(http: HttpClient, conf_prefix: str, year: int, tree_paths: Optional[set[str]] = None) -> list[dict]:
    base_path = f"data/xml/{year}.{conf_prefix}.xml"
    if tree_paths is not None and base_path not in tree_paths:
        raise RuntimeError(f"Anthology XML not in tree: {base_path}")
    raw = http.github_raw("acl-org/acl-anthology", base_path, ref="master")
    out = parse_anthology_xml(raw, conf_prefix, year, findings_filter=False)
    # Findings live in a separate YYYY.findings.xml file in ACL Anthology
    f_path = f"data/xml/{year}.findings.xml"
    if tree_paths is None or f_path in tree_paths:
        try:
            fraw = http.github_raw("acl-org/acl-anthology", f_path, ref="master")
            out.extend(parse_anthology_xml(fraw, conf_prefix, year, findings_filter=True))
        except Exception as e:
            print(f"[acl] findings optional {f_path} skipped: {str(e)[:100]}", flush=True)
    # Deduplicate by anthology URL/aid (trailing pid can collide only if same aid)
    seen: set[str] = set()
    uniq: list[dict] = []
    for r in out:
        key = r["url"]
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    return uniq


def fetch_anthology_tree(http: HttpClient) -> set[str]:
    obj = http.get_json("https://api.github.com/repos/acl-org/acl-anthology/git/trees/master?recursive=1", ttl=86400)
    return {x["path"] for x in obj.get("tree", []) if x.get("path", "").startswith("data/xml/") and x["path"].endswith(".xml")}
