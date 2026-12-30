import json
from pathlib import Path

from scripts.fetch_citations import bare_doi, extract_work_info, merge_parts


def test_bare_doi_and_work_extraction():
    assert bare_doi("https://doi.org/10.1109/CVPR.2017.123") == "10.1109/cvpr.2017.123"
    w = {
        "id": "https://openalex.org/W123",
        "doi": "https://doi.org/10.48550/arXiv.1706.03762",
        "cited_by_count": 90000,
        "locations": [
            {"landing_page_url": "https://arxiv.org/abs/1706.03762"},
            {"pdf_url": "http://arxiv.org/pdf/1706.03762v5.pdf"},
            {"landing_page_url": "https://proceedings.neurips.cc/paper/2017/hash/xxx"},
        ],
    }
    dois, axs = extract_work_info(w)
    assert dois == set()
    assert axs == {"1706.03762"}


def test_merge_parts_doi_precedence(tmp_path: Path):
    shards = tmp_path / "shards" / "iclr"
    shards.mkdir(parents=True)
    (shards / "2020.json").write_text(json.dumps({
        "papers": [
            {"i": "iclr-2020-a", "doi": "10.1234/official", "ax": "1701.00001"},
            {"i": "iclr-2020-b", "ax": "1701.00002"},
        ]
    }), encoding="utf-8")
    pdir = tmp_path / "parts"
    pdir.mkdir()
    (pdir / "part-0.json").write_text(json.dumps({
        "updatedAt": 1000,
        "works": {
            "W1": {"c": 500, "d": ["10.1234/official"], "ax": ["1701.00001"]},
            "W2": {"c": 700, "d": [], "ax": ["1701.00001", "1701.00002"]},
        },
    }), encoding="utf-8")
    out = tmp_path / "citations.json"
    payload = merge_parts(pdir, tmp_path / "shards", out)
    assert payload["papers"]["iclr-2020-a"] == {"c": 500, "s": "doi"}
    assert payload["papers"]["iclr-2020-b"] == {"c": 700, "s": "ax"}
    assert json.loads(out.read_text(encoding="utf-8"))["count"] == 2
