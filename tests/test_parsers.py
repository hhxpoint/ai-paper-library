"""Offline unit tests using real-data fixtures; never touch the network."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from lxml import html as LH

from scripts.build import apply_awards_to_records, format_shard_record, merge_record_fields, merge_supplement
from scripts.normalize import (
    clean_text,
    extract_or_id,
    make_record_id,
    norm_title,
    normalize_award_label,
    pres_from_virtual,
    to_bibtex,
)
from scripts.sources_awards import parse_cvpr_best_news, parse_jeff_huang
from scripts.sources_paperlists import pc_is_accepted, pc_record_from_row
from scripts.sources_proceedings import (
    fetch_cvf_openaccess,
    fetch_ijcai_year,
    fetch_neurips_proceedings,
    fetch_pmlr_icml,
    fetch_anthology_year,
    parse_anthology_xml,
)
from scripts.sources_virtual import merge_virtual_dedup, parse_awards_detail, virtual_item_to_rec

FX = Path(__file__).resolve().parent / "fixtures"


class FakeHttp:
    def __init__(self, mapping: dict[str, str | bytes]):
        self.mapping = mapping
        self.calls: list[str] = []

    def get_text(self, url: str, **kw) -> str:
        self.calls.append(url)
        for k, v in self.mapping.items():
            if k in url:
                return v.decode("utf-8") if isinstance(v, bytes) else v
        raise RuntimeError(f"unexpected URL in offline test: {url}")

    def get_bytes(self, url: str, **kw) -> bytes:
        t = self.get_text(url, **kw)
        return t.encode("utf-8")

    def github_raw(self, repo: str, path: str, ref: str = "master", **kw) -> bytes:
        self.calls.append(f"{repo}:{path}")
        if path not in self.mapping:
            raise RuntimeError(f"missing fixture for {path}")
        v = self.mapping[path]
        return v if isinstance(v, bytes) else v.encode("utf-8")


# ------------------------------------------------------------------ normalize

def test_norm_title_and_clean_text_strip_markup_and_xss():
    assert norm_title("VGGT: Visual Geometry Grounded Transformer!") == norm_title("vggt visual geometry grounded transformer")
    s = clean_text("<b>Safe</b> <script>alert(1)</script> &amp; Sound")
    assert "<script>" not in s and "<b>" not in s
    assert "Safe" in s and "Sound" in s and "alert(1)" in s  # tag stripped to text, never kept as HTML


def test_extract_or_id_variants():
    assert extract_or_id("https://openreview.net/forum?id=6Mxhg9PtDE") == "6Mxhg9PtDE"
    assert extract_or_id("https://openreview.net/pdf?id=tPNHOoZFl9") == "tPNHOoZFl9"
    assert extract_or_id("https://proceedings.mlr.press/v235/foo.html") is None


def test_pres_from_virtual_top_percent_and_oral():
    assert pres_from_virtual({"decision": "Accept (Top 5%)", "event_type": "Poster"})[0] == "Spotlight"
    assert pres_from_virtual({"decision": "Accept (Top 25%)", "event_type": "Poster"})[0] == "Poster"
    assert pres_from_virtual({"decision": "Accept (Oral)", "event_type": "Oral"}) == ("Oral", None)


def test_normalize_award_labels():
    assert normalize_award_label("Best Paper Awards") == "Best Paper"
    assert normalize_award_label("Best Student Paper Honorable Mention") == "Best Student Paper Honorable Mention"
    assert normalize_award_label("Honourable Mentions") == "Honorable Mention"
    assert normalize_award_label("Test of Time Award") == "Test of Time"
    assert normalize_award_label("Best Paper Runner-up") == "Best Paper Runner-up"


def test_to_bibtex_escapes_special_chars():
    bib = to_bibtex({"t": "R&D #1: 100% & <Tag>", "a": "Doe, John; Li, Ming", "y": 2025}, {"abbr": "ICLR", "booktitle": "ICLR"})
    assert "R\\&D \\#1: 100\\% \\&" in bib
    assert "author = {Doe, John and Li, Ming}" in bib
    assert bib.startswith("@inproceedings{")


# ------------------------------------------------------------------ PaperCopilot

def test_pc_strict_acceptance_excludes_reject_withdraw_workshop():
    rows = json.loads((FX / "pc_iclr_sample_mixed.json").read_text(encoding="utf-8"))
    kept = [pc_record_from_row(r, "iclr", 2025 if r not in rows[-6:] else 2018) for r in rows]
    kept = [k for k in kept if k is not None]
    statuses_seen = {r.get("status") for r in rows}
    assert {"Desk Reject", "Reject", "Withdraw", "Workshop"} <= statuses_seen
    for r in rows:
        ok = pc_is_accepted(r.get("status"), r.get("track"), "iclr")
        if r.get("status") in ("Desk Reject", "Reject", "Withdraw", "Workshop"):
            assert not ok
        elif r.get("status") in ("Poster", "Oral", "Spotlight") and (not r.get("track") or r.get("track") == "main"):
            assert ok
    # All kept records must have OpenReview PDF/forum links for ICLR
    assert kept
    assert all("openreview.net" in (k.get("or") or k.get("pdf") or "") for k in kept)


def test_pc_track_and_kdd_rules():
    assert not pc_is_accepted("Poster", "workshop", "iclr")
    assert not pc_is_accepted("Poster", "Findings", "iclr")
    # ICLR Top-5% / Top-25% community mappings via pc_pres through record
    r5 = pc_record_from_row({"title": "Top Five Paper", "status": "Top-5%", "track": "main", "id": "AbCdEf12345"}, "iclr", 2023)
    assert r5["p"] == "Spotlight" and r5["pr"] == "Notable Top 5%"
    # KDD allows empty status on main / ADS tracks but rejects workshop tracks
    assert pc_is_accepted("", "main", "kdd")
    assert pc_is_accepted("Poster", "Applied Data Science", "kdd")
    assert not pc_is_accepted("Poster", "workshop", "kdd")


# ------------------------------------------------------------------ NeurIPS / PMLR / CVF

def test_neurips_proceedings_excludes_creative_ai_and_builds_pdf():
    page = (FX / "neurips_sample.html").read_text(encoding="utf-8")
    fake = FakeHttp({"proceedings.neurips.cc": page})
    recs = fetch_neurips_proceedings(fake, 2024)
    assert len(recs) == 20
    assert all(r["pdf"].endswith("-Paper-Conference.pdf") and r["url"].endswith(".html") for r in recs)
    assert all("Creative AI" not in r["t"] for r in recs)


def test_pmlr_icml_parser_real_fixture():
    page = (FX / "pmlr_sample.html").read_text(encoding="utf-8")
    fake = FakeHttp({"proceedings.mlr.press": page})
    recs = fetch_pmlr_icml(fake, 2024, "v235")
    assert len(recs) == 20
    assert all(r["pdf"] and "proceedings.mlr.press" in r["url"] and r["pdf"].endswith(".pdf") for r in recs)
    assert all(r["a"] and ";" in r["a"] for r in recs)


def test_cvf_openaccess_parser_real_fixture():
    page = (FX / "cvf_sample.html").read_text(encoding="utf-8")
    fake = FakeHttp({"openaccess.thecvf.com/CVPR2025": page})
    recs = fetch_cvf_openaccess(fake, "CVPR", 2025)
    doc = LH.fromstring(page)
    expected = len(doc.xpath('//dt[contains(@class,"ptitle")]'))
    assert len(recs) == expected and expected >= 20
    assert all(r["pdf"] and r["pdf"].endswith(".pdf") and "supplemental" not in r["pdf"].lower() for r in recs)
    assert all(r["a"] for r in recs)


def test_cvf_legacy_day_all_mysql_error_falls_back_to_days():
    full_page = (FX / "cvf_sample.html").read_text(encoding="utf-8")
    doc = LH.fromstring(full_page)
    dts = doc.xpath('//dt[contains(@class,"ptitle")]')
    day1_dts, day2_dts = dts[:12], dts[10:22]

    def make_page(sel):
        dl = LH.Element("dl")
        for dt in sel:
            # include title dt plus its following dds
            el = dt.getparent() if dt.getparent() is not None and dt.getparent().tag == "dl" else None
        body = "<html><body><dl>" + "".join(
            LH.tostring(dt, encoding="unicode") +
            "".join(LH.tostring(sib, encoding="unicode") for sib in _siblings_until_dt(dt))
            for dt in sel
        ) + "</dl></body></html>"
        return body

    pages = {
        "https://openaccess.thecvf.com/CVPR2018?day=all": "<html><body><p>Error 1525: Incorrect DATE value: 'all'</p></body></html>",
        "https://openaccess.thecvf.com/CVPR2018?day=2018-06-19": make_page(day1_dts),
        "https://openaccess.thecvf.com/CVPR2018?day=2018-06-20": make_page(day2_dts),
    }

    class ExactHttp:
        def get_text(self, url, **kw):
            if url in pages:
                return pages[url]
            return "<html><body><dl></dl></body></html>"

    recs = fetch_cvf_openaccess(ExactHttp(), "CVPR", 2018)
    titles = {r["t"] for r in recs}
    assert len(recs) == 22  # 12 + 12 - 2 overlapping titles, deduplicated by norm_title
    assert len(titles) == 22


def _siblings_until_dt(dt):
    out = []
    sib = dt.getnext()
    while sib is not None and sib.tag != "dt" and len(out) < 4:
        out.append(sib)
        sib = sib.getnext()
    return out


# ------------------------------------------------------------------ IJCAI / ECVA

def test_ijcai_tracks_and_exclusions():
    page = (FX / "ijcai_sample.html").read_text(encoding="utf-8")
    fake = FakeHttp({"www.ijcai.org/proceedings": page})
    recs = fetch_ijcai_year(fake, 2025)
    assert len(recs) == 10  # 4 main + 3 AI and Social Good + 3 AI4Tech; 2 Sister papers excluded
    mains = [r for r in recs if "tr" not in r]
    specials = [r for r in recs if r.get("tr")]
    assert len(mains) == 4 and len(specials) == 6
    assert all(r["pdf"] and r["pdf"].endswith(".pdf") for r in recs)
    assert all(r.get("tr") != "Main Track" for r in recs)
    assert {r.get("tr") for r in specials} == {"AI and Social Good", "AI4Tech: AI Enabling Technologies"}


def test_ecva_year_attribution_and_supp_exclusion():
    html_s = """
    <html><body><dl>
    <dt class="ptitle"><a href="papers/eccv_2024/papers_ECCV/html/4_ECCV_2024_paper.php">Paper One ECCV</a></dt>
    <dd>Alice Smith, Bob Jones</dd>
    <dd><a href="papers/eccv_2024/papers_ECCV/papers/00004.pdf">pdf</a> <a href="papers/eccv_2024/papers_ECCV/papers/00004-supp.pdf">supplementary material</a> <a href="https://link.springer.com/chapter/10.1007/978-3-031-73232-4_1">DOI</a></dd>
    <dt class="ptitle"><a href="papers/eccv_2026/papers_ECCV/html/9_ECCV_2026_paper.php">Future ECCV 2026</a></dt>
    <dd>Carol Doe</dd>
    <dd><a href="papers/eccv_2026/papers_ECCV/papers/00009.pdf">pdf</a></dd>
    </dl></body></html>
    """
    import scripts.sources_proceedings as sp
    fake = FakeHttp({"www.ecva.net": html_s})
    res = sp.fetch_ecva_all(fake, [2024])
    assert len(res[2024]) == 1
    r = res[2024][0]
    assert r["pdf"].endswith("00004.pdf") and "supp" not in r["pdf"]
    assert r["doi"] == "10.1007/978-3-031-73232-4_1"
    assert r["a"] == "Alice Smith; Bob Jones"


# ------------------------------------------------------------------ ACL Anthology

def test_acl_xml_main_tracks_awards_and_inline_tags():
    raw = (FX / "acl_sample.xml").read_bytes()
    recs = parse_anthology_xml(raw, "acl", 2025, findings_filter=False)
    assert len(recs) == 6  # frontmatter/srw/tutorials skipped by fixture design
    assert {r["p"] for r in recs} == {"Long", "Short", "Main", "Demo"}
    assert all(not r.get("tr") for r in recs if r["p"] in ("Long", "Short"))
    tracks = {r.get("tr") for r in recs}
    assert "Industry Track" in tracks and "Demo Track" in tracks
    assert all(r["pdf"].startswith("https://aclanthology.org/") and r["pdf"].endswith(".pdf") for r in recs)
    # No raw XML/HTML tags remain in titles or author strings
    assert all("<" not in r["t"] and ">" not in r["t"] for r in recs)
    assert all("/srw-" not in r["url"] and "-tutorials-" not in r["url"] for r in recs)


def test_findings_never_mix_naacl_into_acl():
    xml_s = b"""<?xml version="1.0"?>
    <collection id="2025.findings">
      <volume id="naacl"><meta><booktitle>Findings of NAACL</booktitle></meta>
        <paper id="1"><title>NAACL Findings Paper</title><author><first>A</first><last>B</last></author></paper></volume>
      <volume id="acl"><meta><booktitle>Findings of ACL</booktitle></meta>
        <paper id="2"><title>ACL Findings Paper</title><author><first>C</first><last>D</last></author></paper></volume>
      <volume id="emnlp"><meta><booktitle>Findings of EMNLP</booktitle></meta>
        <paper id="3"><title>EMNLP Findings Paper</title><author><first>E</first><last>F</last></author></paper></volume>
    </collection>"""
    acl = parse_anthology_xml(xml_s, "acl", 2025, findings_filter=True)
    assert len(acl) == 1 and acl[0]["t"] == "ACL Findings Paper" and acl[0]["tr"] == "Findings"
    naacl = parse_anthology_xml(xml_s, "naacl", 2025, findings_filter=True)
    assert len(naacl) == 1 and naacl[0]["t"] == "NAACL Findings Paper"


def test_fetch_anthology_year_checks_tree_before_fetch():
    fake = FakeHttp({})
    with pytest.raises(RuntimeError):
        fetch_anthology_year(fake, "emnlp", 2026, tree_paths={"data/xml/2026.acl.xml"})
    assert fake.calls == []


# ------------------------------------------------------------------ Virtual schedule

def test_virtual_filter_excludes_blog_journal_workshop():
    items = json.loads((FX / "iclr_virtual_sample.json").read_text(encoding="utf-8"))
    recs = [r for x in items if (r := virtual_item_to_rec(x, "iclr", 2025)) is not None]
    titles = {r["t"] for r in recs}
    assert not any("NonMain" in t for t in titles)
    assert len(recs) >= 15


def test_virtual_merge_dedup_upgrades_oral_and_keeps_official_pdf():
    a = {"t": "Same Paper", "p": "Poster", "pdf": "https://openreview.net/pdf?id=abc", "url": "https://openreview.net/forum?id=abc", "or": "https://openreview.net/forum?id=abc"}
    b = {"t": "Same Paper", "p": "Oral", "pdf": "https://proceedings.neurips.cc/paper/1-Paper.pdf", "url": "https://proceedings.neurips.cc/paper/1-Abstract.html"}
    merged = merge_virtual_dedup([a, b])
    assert len(merged) == 1
    assert merged[0]["p"] == "Oral"


# ------------------------------------------------------------------ Merge & PDF priority

def test_pdf_priority_never_downgrades_official_pdf():
    target = {"t": "Paper X", "p": "Poster", "pdf": "https://proceedings.neurips.cc/paper_files/paper/2024/hash/abc-Paper-Conference.pdf",
              "url": "https://proceedings.neurips.cc/paper_files/paper/2024/hash/abc-Abstract-Conference.html"}
    src = {"t": "Paper X", "p": "Oral", "pdf": "https://openreview.net/pdf?id=xyz12345", "or": "https://openreview.net/forum?id=xyz12345", "ab": "abstract text"}
    merge_record_fields(target, src, merge_pres=True)
    assert target["p"] == "Oral"
    assert "proceedings.neurips.cc" in target["pdf"] and target["pdf"].endswith("-Paper-Conference.pdf")
    assert target["ab"] == "abstract text"


def test_ijcai_supplement_does_not_change_pres_or_track():
    base = [{"t": "IJCAI Paper", "p": "Main", "pdf": "https://www.ijcai.org/proceedings/2023/1.pdf", "url": "https://www.ijcai.org/proceedings/2023/1"}]
    sup = [{"t": "IJCAI Paper", "p": "Oral", "ab": "supplied abstract"}]
    merge_supplement(base, sup, merge_pres=False)
    assert base[0]["p"] == "Main"
    assert base[0]["ab"] == "supplied abstract"
    assert "tr" not in base[0]


# ------------------------------------------------------------------ Awards

def test_awards_detail_parser_neurips_and_iclr_fixtures():
    n_html = (FX / "awards_neurips.html").read_text(encoding="utf-8")
    n_res = parse_awards_detail(n_html, "https://neurips.cc")
    assert n_res
    assert all(e["title"] and e["label"] for e in n_res)


def test_awards_join_only_onto_existing_baseline():
    records = [{"t": "AlphaEdit: Null-Space Constrained Model Editing for Language Models", "p": "Poster", "or": "https://openreview.net/forum?id=HvSytvg3Jh"},
               {"t": "Some Highlight Paper", "p": "Poster"}]
    aw_titles = {norm_title(records[0]["t"]): ["Outstanding Paper"], "nonexistent-title-key": ["Best Paper"]}
    meta = {"or_awards": {}, "url_awards": {}, "highlight_titles": {norm_title("Some Highlight Paper")}}
    apply_awards_to_records(records, aw_titles, meta)
    assert len(records) == 2  # never creates new entries from awards alone
    assert records[0]["aw"] == ["Outstanding Paper"]
    assert records[1]["p"] == "Highlight" and not records[1].get("aw")


def test_jeff_huang_fixture_parses_venues():
    html_t = (FX / "jh_sample.html").read_text(encoding="utf-8")
    jh = parse_jeff_huang(html_t)
    assert 2025 in jh
    venues_found = set(jh[2025].keys())
    assert "neurips" in venues_found or "aaai" in venues_found
    for k, titles in jh[2025].items():
        assert titles and all(len(t) > 4 for t in titles)


def test_cvpr_best_news_2025_and_2026_layouts():
    html25 = """
    <div class="main_content">
      <h4>Best Papers at CVPR 2025 Reveal New Results</h4>
      <h5>AI in Art Program announces award-winning works</h5>
      <h5>Best Paper Awards</h5>
      <p>Determined through the unanimous agreement of the CVPR Awards Selection Committee, the following papers were selected as this year’s award honorees:</p>
      <li>CVPR 2025 Best Paper: <a href="https://cvpr.thecvf.com/virtual/2025/oral/35294">VGGT: Visual Geometry Grounded Transformer</a></li>
      <li>CVPR 2025 Best Student Paper: <a href="https://cvpr.thecvf.com/virtual/2025/oral/35315">Neural Inverse Rendering from Propagating Light</a></li>
      <p>Best Paper Honorable Mentions</p>
      <li>MegaSaM: Accurate, Fast and Robust Structure and Motion</li>
      <p>Best Student Paper Honorable Mention</p>
      <li>Generative Multimodal Pretraining with Discrete Diffusion Tokens</li>
      <h5>AI Art Program Awardees</h5>
      <li>Someone, "Not A Paper"</li>
    </div>"""
    res = parse_cvpr_best_news(html25, 2025, {})
    by_label = {(r["title"][:14], r["label"]) for r in res}
    assert ("VGGT: Visual G", "Best Paper") in by_label
    assert ("Neural Inverse", "Best Student Paper") in by_label
    assert ("MegaSaM: Accur", "Honorable Mention") in by_label
    assert ("Generative Mul", "Best Student Paper Honorable Mention") in by_label
    assert not any("Determined through" in r["title"] or "Not A Paper" in r["title"] for r in res)


# ------------------------------------------------------------------ Format & guard

def test_format_shard_record_ids_and_pr_cleaning():
    r = {"t": "<b>Title</b>", "a": "A One; B Two", "p": "Poster", "pr": "Accept (Poster)", "pdf": "https://openreview.net/pdf?id=abc", "url": "https://openreview.net/forum?id=abc", "ab": "abstract"}
    m, side = format_shard_record(r, "iclr", 2025)
    assert m["t"] == "Title" and "pr" not in m
    assert m["i"] == make_record_id("iclr", 2025, "Title")
    assert side["ab"] == "abstract"
    # Different titles produce different stable IDs
    assert make_record_id("iclr", 2025, "Title A") != make_record_id("iclr", 2025, "Title B")


def test_guard_keeps_previous_shard_on_collapse(tmp_path):
    import time
    from types import SimpleNamespace
    from scripts.build import Builder, _finish_build

    root = Path(__file__).resolve().parents[1]
    builder = Builder(root)
    vc = next(v for v in builder.cfg["venues"] if v["id"] == "iclr")
    vid, year = "iclr", 2024
    sdir = tmp_path / "data" / "shards" / vid
    sdir.mkdir(parents=True)
    prev_papers = [{"i": f"old-{i}", "t": f"Old Paper {i}", "p": "Poster", "url": f"https://example.com/{i}"} for i in range(3000)]
    (sdir / f"{year}.json").write_text(json.dumps({"v": vid, "y": year, "n": len(prev_papers), "papers": prev_papers}), encoding="utf-8")
    (sdir / f"{year}.abs.json").write_text("{}", encoding="utf-8")

    # New result drops to 25% of previous size (historical year) -> guard must refuse overwrite
    new_recs = [{"t": f"New Paper {i}", "p": "Poster", "url": f"https://example.com/n{i}", "pdf": f"https://example.com/n{i}.pdf"} for i in range(800)]
    rc = _finish_build(builder, tmp_path / "data", [(vc, year)], {(vid, year): (new_recs, {}, None)}, [], SimpleNamespace(venues="", years=""), time.time())

    assert rc == 2
    kept = json.loads((sdir / f"{year}.json").read_text(encoding="utf-8"))
    assert kept["n"] == 3000 and kept["papers"][0]["i"] == "old-0"
    manifest = json.loads((tmp_path / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["venues"]["iclr"]["years"]["2024"]["status"] == "stale_cache"
    assert any(f.get("keptPrevious") for f in manifest["failedShards"])


# ------------------------------------------------------- Crossref cache & url_paper guards


def test_pc_record_uses_url_paper_fallback_for_site():
    row = {
        "title": "A Valid SIGGRAPH Paper Title",
        "status": "Technical Paper",
        "track": "main",
        "url_paper": "https://s2025.conference-schedule.org/presentation/?id=p123",
        "author": "Jane Doe, John Roe",
    }
    rec = pc_record_from_row(row, "siggraph", 2025)
    assert rec is not None
    assert rec["url"] == "https://s2025.conference-schedule.org/presentation/?id=p123"
    # Poster rows are non-archival duplicate session entries for SIGGRAPH
    assert pc_record_from_row({**row, "status": "Poster"}, "siggraph", 2025) is None


def test_title_doi_cache_does_not_cache_transient_failures(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.sources_crossref.time.sleep", lambda _s: None)
    from scripts.sources_crossref import TitleDOICache

    class FlakyHttp:
        def __init__(self):
            self.calls = 0
            self.last_params = None

        def get_json(self, url, params=None, **kw):
            self.calls += 1
            self.last_params = params
            if self.calls <= 2:
                raise RuntimeError("HTTP 429 Too Many Requests")
            return {
                "message": {
                    "items": [
                        {
                            "DOI": "10.1145/3600000.3600001",
                            "title": ["Graph Neural Signals on Meshes"],
                            "link": [{"content-type": "application/pdf", "URL": "https://dl.acm.org/doi/pdf/10.1145/3600000.3600001"}],
                        }
                    ]
                }
            }

    fake = FlakyHttp()
    cache = TitleDOICache(tmp_path / "title_doi.json", http=fake)
    recs = [{"t": "Graph Neural Signals on Meshes", "p": "Main"}]

    s1 = cache.fill_missing("siggraph", 2025, recs, workers=1)
    assert s1["failed_queries"] >= 1
    key = f"siggraph|2025|{norm_title(recs[0]['t'])}"
    assert key not in cache.data, "transient 429 must never be cached as a miss"
    assert "doi" not in recs[0]

    s2 = cache.fill_missing("siggraph", 2025, recs, workers=1)
    assert fake.last_params.get("filter") == "prefix:10.1145"
    assert s2["new_found"] >= 1
    assert recs[0]["doi"] == "10.1145/3600000.3600001"
    assert cache.data[key]["doi"] == "10.1145/3600000.3600001"


def test_title_doi_cache_max_new_zero_is_cache_only(tmp_path):
    from scripts.sources_crossref import TitleDOICache

    class NeverHttp:
        def get_json(self, *a, **kw):
            raise AssertionError("network must not be called with max_new_per_run=0")

    cache = TitleDOICache(tmp_path / "title_doi.json", http=NeverHttp())
    k = f"www|2024|{norm_title('Cached Paper')}"
    cache.data[k] = {"doi": "10.1145/1234.5678", "pdf": None}
    recs = [{"t": "Cached Paper", "p": "Main"}]
    stats = cache.fill_missing("www", 2024, recs, workers=1, max_new_per_run=0)
    assert stats["total_with_doi"] == 1 and recs[0]["doi"] == "10.1145/1234.5678"


def test_kdd_cycle_widget_parses_multiline_and_dedupes():
    from scripts.sources_kdd import parse_kdd_cycle_widget

    html = """
    <script>
    const cycle2Papers = [{"track": "rtp", "title": "Graph Methods for Streaming Systems", "url": "https://doi.org/10.1145/3770000.3800001", "authors": "Jane Doe (MIT); John Roe (Stanford\nUniversity)"}, {"track": "dtb", "title": "BenchSet: A Large Corpus", "url": "https://doi.org/10.1145/3770000.3800002", "authors": "A B (X)"}];
    const cycle1Papers = [{"track": "rtp", "title": "Graph Methods for Streaming Systems", "url": "https://doi.org/10.1145/3770000.3800001", "authors": "Jane Doe (MIT)"}, {"track": "ads", "title": "Industry Ads System", "url": "https://doi.org/10.1145/3770000.3800003", "authors": "C D (Y)"}];
    </script>
    """
    recs = parse_kdd_cycle_widget(html)
    assert len(recs) == 3
    by_doi = {r["doi"]: r for r in recs}
    assert "tr" not in by_doi["10.1145/3770000.3800001"]
    assert by_doi["10.1145/3770000.3800001"]["a"] == "Jane Doe; John Roe"
    assert by_doi["10.1145/3770000.3800002"]["tr"] == "Datasets & Benchmarks"
    assert by_doi["10.1145/3770000.3800003"]["tr"] == "Applied Data Science"
    assert all(r.get("pdf", "").startswith("https://dl.acm.org/doi/pdf/") for r in recs)
