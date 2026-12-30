from scripts.build import clean_or_url, format_shard_record
from scripts.sources_arxiv_map import (
    arxiv_year_from_id,
    extract_arxiv_id,
    norm_doi,
    pick_arxiv_candidate,
    strict_title_key,
)


def test_tex_normalization_in_title_key():
    assert strict_title_key(r"On the $\theta$-split side") == strict_title_key("On the θ-split side")
    assert strict_title_key(r"\alpha-$\beta$ Divergence") == strict_title_key("α-β Divergence")
    assert strict_title_key(r"\mathbb{R}^n") == strict_title_key("ℝⁿ") or strict_title_key(r"\mathbb{R}^n") == strict_title_key("ℝn")


def test_arxiv_year_from_id():
    assert arxiv_year_from_id("1706.03762") == 2017
    assert arxiv_year_from_id("2503.10148") == 2025
    assert arxiv_year_from_id("cs/0701001") == 2007


def test_extract_arxiv_id_variants():
    assert extract_arxiv_id("https://arxiv.org/abs/2503.10148") == "2503.10148"
    assert extract_arxiv_id("http://arxiv.org/pdf/2310.06825v3.pdf") == "2310.06825"
    assert extract_arxiv_id("https://doi.org/10.48550/arXiv.2401.12345") == "2401.12345"
    assert extract_arxiv_id("https://arxiv.org/abs/cs/0701001") == "cs/0701001"
    assert extract_arxiv_id("https://arxiv.org/abs/math.GT/0309136v2") == "math.GT/0309136"
    assert extract_arxiv_id("https://openreview.net/forum?id=abc123") is None


def test_strict_title_key_preserves_greek():
    assert strict_title_key("Attention Is All You Need") == strict_title_key("attention, is all you need!")
    assert strict_title_key("Alpha α Beta") != strict_title_key("Alpha a Beta")
    assert strict_title_key("β-VAE") != strict_title_key("α-VAE")


def test_norm_doi():
    assert norm_doi("https://doi.org/10.1145/3581783.3611700") == "10.1145/3581783.3611700"
    assert norm_doi("10.48550/arXiv.2401.00001") == "10.48550/arxiv.2401.00001"


def test_pick_arxiv_candidate_disambiguation():
    assert pick_arxiv_candidate({"2401.00001": {2024}}, 2024) == "2401.00001"
    cands = {"2201.11111": {2022}, "2306.22222": {2023}}
    assert pick_arxiv_candidate(cands, 2023) == "2306.22222"
    # Two distinct arXiv IDs equally close to paper year -> refuse to guess
    cands_amb = {"2301.11111": {2022}, "2306.22222": {2024}}
    assert pick_arxiv_candidate(cands_amb, 2023) is None
    assert pick_arxiv_candidate({}, 2024) is None


def test_clean_or_url_drops_synthetic_schedule_slugs():
    fake = "https://openreview.net/pdf?id=2025-Oral--3792-1b8c5011"
    assert clean_or_url(fake) is None
    assert clean_or_url("https://openreview.net/forum?id=HkAxPGqY7") == "https://openreview.net/forum?id=HkAxPGqY7"
    assert clean_or_url("https://openreview.net/forum?id=" + "a" * 40) is None


def test_format_shard_record_ax_and_clean_or():
    rec = {
        "t": "Attention Is All You Need",
        "a": "A Vaswani",
        "pdf": "https://openreview.net/pdf?id=2025-Oral--3792-1b8c5011",
        "url": "https://openreview.net/forum?id=2025-Oral--3792-1b8c5011",
        "ax": "1706.03762",
    }
    out, _ = format_shard_record(rec, "iclr", 2017)
    assert out["ax"] == "1706.03762"
    assert "pdf" not in out
    assert "url" not in out
    assert "or" not in out

    rec2 = {"t": "Some Paper", "doi": "https://doi.org/10.48550/arXiv.2401.12345"}
    out2, _ = format_shard_record(rec2, "icml", 2024)
    assert out2["ax"] == "2401.12345"
