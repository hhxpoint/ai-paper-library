"""Official miniconf virtual schedule JSON and awards_detail parser."""
from __future__ import annotations

import json
import re
from typing import Optional

from lxml import html as LH

from .http import HttpClient
from .normalize import (
    clean_text,
    extract_or_id,
    norm_title,
    normalize_award_label,
    or_links,
    pres_from_virtual,
    pres_rank,
    split_authors,
)


def fetch_virtual_json(http: HttpClient, host: str, prefix: str, year: int, required: bool = False) -> list[dict]:
    url = f"{host}/static/virtual/data/{prefix}-{year}-orals-posters.json"
    try:
        raw = http.ranged_download(url, chunk_mb=4, workers=12, ttl=43200)
        obj = json.loads(raw.decode("utf-8"))
        return obj.get("results", []) if isinstance(obj, dict) else []
    except Exception as e:
        if required:
            raise
        print(f"[virtual] unavailable {url}: {type(e).__name__} {str(e)[:100]}", flush=True)
        return []


def virtual_item_to_rec(item: dict, venue_id: str, year: int) -> Optional[dict]:
    title = clean_text(item.get("name"))
    if not title:
        return None
    et = str(item.get("event_type") or item.get("eventtype") or "").lower()
    dec = str(item.get("decision") or "").strip()
    # Exclude non-main items from virtual schedule by default
    if any(bad in et for bad in ("workshop", "blog", "journal", "tutorial", "keynote", "panel", "demo", "expo", "finding", "creative ai", "position")):
        return None
    if venue_id in ("iclr", "neurips", "icml", "eccv") and dec:
        dl = dec.lower()
        if dl.startswith(("reject", "withdraw", "desk", "accept: reject")):
            return None
        if venue_id == "eccv" and not (dl.startswith("accept") or "spotlight" in et or "oral" in et):
            return None
        if venue_id in ("iclr", "neurips") and not (dl.startswith("accept") or dl.startswith("poster") or dl.startswith("oral") or dl.startswith("spotlight")):
            # NeurIPS 2020/ICML 2021 decisions can be None or bare labels
            if "oral" not in dl and "spotlight" not in dl and "poster" not in dl and dec != "Accept":
                return None
    elif venue_id in ("iccv", "cvpr"):
        # CVPR 2025 has decision None with event_type Poster/Oral; ICCV 2025 has decision 'poster'/'oral'
        if "oral" not in dec.lower() and "poster" not in dec.lower() and "accept" not in dec.lower() and "highlight" not in dec.lower():
            if "poster" not in et and "oral" not in et and "highlight" not in et:
                return None

    authors_list = []
    affs = []
    for a in item.get("authors") or []:
        if isinstance(a, dict):
            nm = clean_text(a.get("fullname") or a.get("name"))
            if nm:
                authors_list.append(nm)
                inst = clean_text(a.get("institution"))
                if inst and inst not in affs and len(affs) < 4:
                    affs.append(inst)
    pres, pres_raw = pres_from_virtual(item)
    # CVPR virtual Highlight in decision
    if "highlight" in dec.lower():
        pres = "Highlight"

    paper_url = clean_text(item.get("paper_url")) or None
    pdf_url = clean_text(item.get("paper_pdf_url")) or None
    vurl = clean_text(item.get("virtualsite_url")) or None
    if vurl and vurl.startswith("/"):
        host_root = {"neurips": "https://neurips.cc", "icml": "https://icml.cc", "iclr": "https://iclr.cc",
                     "cvpr": "https://cvpr.thecvf.com", "iccv": "https://iccv.thecvf.com", "eccv": "https://eccv.ecva.net"}.get(venue_id, "")
        vurl = host_root + vurl
    or_id = extract_or_id(paper_url, pdf_url)
    forum = None
    if or_id:
        forum, or_pdf = or_links(or_id)
        forum_url = forum
        if not pdf_url and venue_id in ("iclr", "neurips"):
            pdf_url = or_pdf
    else:
        forum_url = None

    # Prefer official proceedings PDF URLs over OpenReview when available
    best_pdf = pdf_url
    if paper_url and "-Abstract" in paper_url and paper_url.endswith(".html"):
        proc_pdf = paper_url.replace("-Abstract", "-Paper")
        best_pdf = proc_pdf
    url = forum or (paper_url if paper_url and paper_url.startswith("http") else None) or vurl
    if pdf_url and "-Abstract" in pdf_url:
        best_pdf = pdf_url.replace("-Abstract", "-Paper")

    topic = clean_text(item.get("topic")) or None
    return {k: v for k, v in {
        "t": title,
        "a": "; ".join(split_authors(";".join(authors_list), sep=";")),
        "ab": clean_text(item.get("abstract")) or None,
        "p": pres,
        "pr": pres_raw,
        "url": url,
        "pdf": best_pdf,
        "or": forum_url,
        "area": topic[:80] if topic else None,
        "_vt_id": item.get("id"),
        "_dec": dec,
        "_et": clean_text(et),
        "aff": "; ".join(affs) if affs else None,
    }.items() if v not in (None, "")}


def merge_virtual_dedup(recs: list[dict]) -> list[dict]:
    """Merge duplicate schedule rows (e.g. Oral row + Poster row for the same paper) by title and OR id."""
    by_key: dict[str, dict] = {}
    key_alias: dict[str, str] = {}
    order: list[str] = []
    for r in recs:
        nt = norm_title(r["t"])
        or_id = r.get("or", "").split("id=")[-1] if r.get("or") else None
        aliases = [f"t:{nt}"] + ([f"or:{or_id}"] if or_id else [])
        canonical = next((key_alias[a] for a in aliases if a in key_alias), None)
        if canonical is None:
            canonical = f"t:{nt}"
            by_key[canonical] = dict(r)
            order.append(canonical)
        target = by_key[canonical]
        for a in aliases:
            key_alias[a] = canonical
        target["p"] = _higher_pres(target.get("p", "Main"), r.get("p", "Main"))
        if not target.get("pr") and r.get("pr"):
            target["pr"] = r["pr"]
        for field in ("a", "ab", "pdf", "url", "or", "area", "aff"):
            if not target.get(field) and r.get(field):
                target[field] = r[field]
        # Prefer proceedings PDF over OpenReview PDF
        if r.get("pdf") and "openreview.net" in str(target.get("pdf", "")) and "openreview.net" not in r["pdf"]:
            target["pdf"] = r["pdf"]
        # Preserve non-OpenReview paper_url in url if target url was virtual page
        if r.get("url") and "openreview.net/forum" in r["url"]:
            target["or"] = target.get("or") or r["url"]
            if not target.get("url") or "/virtual/" in target["url"]:
                target["url"] = r["url"]
    return [by_key[k] for k in order]


def _higher_pres(a: str, b: str) -> str:
    return a if pres_rank(a) >= pres_rank(b) else b


def parse_awards_detail(html_text: str, base_host: str) -> list[dict]:
    """Parse official /virtual/<year>/awards_detail pages (both table and card layouts)."""
    doc = LH.fromstring(html_text)
    results: list[dict] = []
    seen_links: set[str] = set()

    # 1) Table rows
    for tr in doc.xpath("//tr"):
        tds = tr.xpath("./td|./th")
        links = [a for a in tr.xpath(".//a[@href]") if re.search(r"/virtual/\d+/(poster|oral)/\d+", a.get("href") or "")]
        if not links or len(tds) < 2:
            continue
        label = clean_text(tds[0].text_content())
        if not label or len(label) > 100:
            continue
        # Each link inside card title anchors (.small-title or class containing title)
        title_anchors = tr.xpath('.//a[contains(@class,"small-title") or contains(@class,"title")]')
        if not title_anchors:
            title_anchors = links
        for a in title_anchors:
            href = a.get("href") or ""
            if not re.search(r"/virtual/\d+/(poster|oral)/\d+", href):
                continue
            t = clean_text(a.text_content())
            full_href = href if href.startswith("http") else base_host.rstrip("/") + href
            if (label, t) in seen_links:
                continue
            seen_links.add((label, t))
            ab_el = tr.xpath('.//details//div[contains(@class,"text-")]|.//div[contains(@class,"abstract")]')
            ab = clean_text(ab_el[0].text_content())[:1800] if ab_el else None
            vt_m = re.search(r"/(poster|oral)/(\d+)", href)
            results.append({
                "title": t,
                "label": label,
                "url": full_href,
                "vt_id": int(vt_m.group(2)) if vt_m else None,
                "ab": ab,
            })
        if results and tr.xpath('.//details'):
            pass

    if results:
        return results

    # 2) Card layout fallback (older years): find cards and look upwards for short award label
    cards = doc.xpath('//div[contains(@class,"virtual-card")]')
    for card in cards:
        anchors = card.xpath('.//a[contains(@class,"title") or @href[contains("/poster/") or contains("/oral/")]]')
        anchor = next((a for a in anchors if re.search(r"/(poster|oral)/\d+", a.get("href") or "")), None)
        if anchor is None:
            continue
        t = clean_text(anchor.text_content())
        if not t:
            continue
        # Search preceding text nodes / small headers for award label
        label = ""
        node = card
        for _ in range(6):
            prev = node.xpath("preceding::*[self::h2 or self::h3 or self::h4 or self::h5 or self::div or self::p or self::span][1]")
            if not prev:
                break
            pt = clean_text(prev[0].text_content())
            if 3 <= len(pt) <= 60 and any(k in pt.lower() for k in ("paper", "award", "mention", "runner", "honor", "test of time", "prize", "outstanding")):
                label = pt
                break
            node = prev[0]
        if not label:
            continue
        href = anchor.get("href") or ""
        full_href = href if href.startswith("http") else base_host.rstrip("/") + href
        vt_m = re.search(r"/(poster|oral)/(\d+)", href)
        if (label, t) not in seen_links:
            seen_links.add((label, t))
            results.append({"title": t, "label": label, "url": full_href, "vt_id": int(vt_m.group(2)) if vt_m else None})
    return results


ICLR_BLOG_POSTS = {
    2022: "https://blog.iclr.cc/2022/04/20/announcing-the-iclr-2022-outstanding-paper-award-recipients/",
    2023: "https://blog.iclr.cc/2023/03/21/announcing-the-iclr-2023-outstanding-paper-award-recipients/",
    2024: "https://blog.iclr.cc/2024/05/06/iclr-2024-outstanding-paper-awards/",
    2025: "https://blog.iclr.cc/2025/04/22/announcing-the-outstanding-paper-awards-at-iclr-2025/",
    2026: "https://blog.iclr.cc/2026/04/23/announcing-the-iclr-2026-outstanding-papers/",
}


def fetch_iclr_blog_awards(http: HttpClient, year: int) -> list[dict]:
    """Fetch official ICLR blog outstanding paper announcements via WP REST API (with HTML fallback)."""
    if year not in ICLR_BLOG_POSTS:
        return []
    slug_url = ICLR_BLOG_POSTS[year]
    slug = slug_url.rstrip("/").split("/")[-1]
    api_url = f"https://blog.iclr.cc/wp-json/wp/v2/posts?slug={slug}"
    content_html = None
    try:
        posts = http.get_json(api_url, ttl=86400 * 30, timeout=(8, 30))
        if isinstance(posts, list) and posts:
            content_html = posts[0].get("content", {}).get("rendered")
    except Exception as e:
        print(f"[iclr-blog] WP api failed for {year}: {e}", flush=True)
    if not content_html:
        try:
            page = http.get_text(slug_url, ttl=86400 * 30, timeout=(8, 30))
            doc = LH.fromstring(page)
            arts = doc.xpath("//article") or doc.xpath("//div[contains(@class,'entry-content')]")
            if arts:
                content_html = LH.tostring(arts[0], encoding="unicode")
        except Exception as e:
            print(f"[iclr-blog] HTML failed for {year}: {e}", flush=True)
            return []

    doc = LH.fromstring(content_html or "")
    body_nodes = doc.xpath(".//*[self::h2 or self::h3 or self::h4 or self::p or self::li]")
    cur_label: Optional[str] = None
    out: list[dict] = []
    seen: set[str] = set()
    for el in body_nodes:
        # Avoid processing a <p> that is inside an already-processed li or nested duplication
        tag = el.tag
        txt = clean_text(el.text_content())
        low = txt.lower()
        if tag in ("h2", "h3", "h4"):
            if "honorable" in low or "honourable" in low:
                cur_label = "Honorable Mention"
            elif "outstanding" in low or "award" in low and "selection" not in low and "process" not in low and "committee" not in low and "sponsor" not in low:
                if "selection" in low or "process" in low or "miscellanea" in low or "committee" in low:
                    cur_label = None
                else:
                    cur_label = "Outstanding Paper"
            else:
                cur_label = None
            continue
        if cur_label is None:
            # Also detect inline lead-in like 'Outstanding Papers: <link>' only if heading wasn't used
            continue
        # For p containing ul children, skip direct processing (li handled separately)
        if tag == "p" and el.xpath(".//li"):
            continue
        or_ids = []
        for a in el.xpath(".//a[@href]"):
            oid = extract_or_id(a.get("href"))
            if oid and oid not in or_ids:
                or_ids.append(oid)
        if not or_ids:
            for m in re.finditer(r"openreview\.net/(?:forum|pdf)\?id=([A-Za-z0-9_-]+)", txt):
                if m.group(1) not in or_ids:
                    or_ids.append(m.group(1))
        if or_ids:
            # Prefer the OpenReview link's anchor text as title when descriptive
            title = ""
            for a in el.xpath(".//a[@href]"):
                oid = extract_or_id(a.get("href"))
                at = clean_text(a.text_content())
                if oid and at and "openreview" not in at.lower() and "here" != at.lower() and len(at) > 8:
                    title = at
                    break
            if not title:
                # text before (authors...) or after bullet
                title = re.split(r"\s*[—–]\s*|\s*\(", txt, maxsplit=1)[0].strip(" *.:")[:200]
            dedup_k = "|".join(sorted(or_ids))
            if dedup_k not in seen:
                seen.add(dedup_k)
                out.append({"title": title, "label": cur_label, "or_ids": or_ids, "text": txt[:400]})
    return out
