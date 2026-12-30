"""Apply offline enrichment caches (topics `f`, citations `c`, taxonomy) to data outputs.

Idempotent: can be run directly after backfilling caches, and is also called at the
end of `scripts.build` so daily CI automatically keeps tags, citations, featured
records and manifest taxonomy statistics in sync without re-fetching metadata.
"""

from __future__ import annotations

import json
from pathlib import Path

from .taxonomy import GROUPS, LEAVES, LEAF_BY_ID, public_taxonomy
from .sources_arxiv_map import strict_title_key

ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def load_enrichment_caches(root: Path = ROOT):
    t_obj = load_json(root / "cache" / "topic_map.json", {})
    topic_map: dict = t_obj.get("map") or {}
    c_obj = load_json(root / "cache" / "citations.json", {})
    citations: dict = c_obj.get("papers") or {}
    c_date = c_obj.get("date")
    return topic_map, citations, c_date


_COMPILED_LEX = None


def lexicon_fallback_tags(title: str, ab: str = "") -> list[str]:
    """Pure-Python topic tags for brand-new papers not yet in topic_map cache (no GPU)."""
    global _COMPILED_LEX
    from .classify_topics import compile_leaf_patterns, lexicon_raw_scores, lex_score_norm

    if _COMPILED_LEX is None:
        _COMPILED_LEX = compile_leaf_patterns()
    raw = lexicon_raw_scores(title, ab, _COMPILED_LEX)
    ls = lex_score_norm(raw)
    order = sorted(range(len(LEAVES)), key=lambda i: -ls[i])
    out: list[str] = []
    for i in order:
        if ls[i] < 0.32:
            break
        out.append(LEAVES[i]["id"])
        if len(out) >= 3:
            break
    return out


def apply_enrichment_to_outputs(out_dir: Path, root: Path = ROOT, fallback_lexicon: bool = True) -> dict:
    topic_map, citations, c_date = load_enrichment_caches(root)
    valid_leaves = set(LEAF_BY_ID)
    shards_dir = out_dir / "shards"

    leaf_total: dict[str, int] = {}
    primary_total: dict[str, int] = {}
    total = cited = tagged = abs_n = 0
    venue_cited: dict[str, int] = {}

    for fp in sorted(shards_dir.glob("*/*.json")):
        if fp.name.endswith(".abs.json"):
            continue
        vdir = fp.parent.name
        side_path = fp.with_name(fp.stem + ".abs.json")
        side = load_json(side_path, {})
        obj = json.loads(fp.read_text(encoding="utf-8"))
        papers = obj.get("papers") or []
        changed = False
        for p in papers:
            pid = p.get("i")
            t = p.get("t") or ""
            key = strict_title_key(t)
            f = (topic_map.get(key) or {}).get("f")
            if not f and fallback_lexicon:
                f = lexicon_fallback_tags(t, (side.get(pid) or {}).get("ab") or "")
            if f:
                clean_f: list[str] = []
                for x in f:
                    if x in valid_leaves and x not in clean_f:
                        clean_f.append(x)
                    if len(clean_f) == 4:
                        break
                if clean_f and p.get("f") != clean_f:
                    p["f"] = clean_f
                    changed = True
            elif "f" in p:
                p.pop("f")
                changed = True

            cent = citations.get(pid)
            c_val = int(cent["c"]) if isinstance(cent, dict) and "c" in cent else (int(cent) if isinstance(cent, int) else None)
            if c_val is not None and c_val >= 0:
                if p.get("c") != c_val:
                    p["c"] = c_val
                    changed = True
            elif "c" in p:
                p.pop("c")
                changed = True

        if changed:
            tmp = fp.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            tmp.replace(fp)

        cfg_abbr = obj.get("v", vdir).upper()
        for p in papers:
            total += 1
            f = p.get("f") or []
            if f:
                tagged += 1
                for lid in f:
                    leaf_total[lid] = leaf_total.get(lid, 0) + 1
                primary_total[f[0]] = primary_total.get(f[0], 0) + 1
            if p.get("c") is not None:
                cited += 1
                venue_cited[vdir] = venue_cited.get(vdir, 0) + 1
            if (side.get(p.get("i")) or {}).get("ab"):
                abs_n += 1

    # Rebuild featured.json from shards so f/c are always present and consistent.
    prev_feat = load_json(out_dir / "featured.json", {}).get("papers") or []
    v_abbr = {p.get("v"): p.get("abbr") for p in prev_feat if p.get("v")}
    cfg_path = root / "config" / "venues.json"
    cfg = load_json(cfg_path, {})
    for vc in cfg.get("venues", []):
        v_abbr[vc["id"]] = vc["abbr"]

    featured: list[dict] = []
    for fp in sorted(shards_dir.glob("*/*.json")):
        if fp.name.endswith(".abs.json"):
            continue
        vid = fp.parent.name
        yy = int(fp.stem)
        obj = json.loads(fp.read_text(encoding="utf-8"))
        cnt = 0
        for m in obj.get("papers") or []:
            aw = m.get("aw") or []
            if cnt >= 3:
                break
            is_best_out = any(
                "runner" not in a.lower()
                and "honorable" not in a.lower()
                and "honourable" not in a.lower()
                and "candidate" not in a.lower()
                and ("best paper" in a.lower() or "outstanding" in a.lower())
                for a in aw
            )
            if is_best_out and aw:
                featured.append({
                    "i": m["i"], "t": m["t"], "a": m.get("a", ""), "v": vid,
                    "abbr": v_abbr.get(vid, vid.upper()), "y": yy,
                    "p": m.get("p", "Main"), "aw": aw,
                    "pdf": m.get("pdf"), "ax": m.get("ax"), "url": m.get("url"), "tr": m.get("tr"),
                    **({"f": m["f"]} if m.get("f") else {}),
                    **({"c": m["c"]} if m.get("c") is not None else {}),
                })
                cnt += 1
    if not featured and prev_feat:
        featured = prev_feat
    else:
        featured.sort(key=lambda p: (-p["y"], p["abbr"], p["t"]))
    tmp = (out_dir / "featured.json").with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"n": len(featured), "papers": featured}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(out_dir / "featured.json")

    manifest_path = out_dir / "manifest.json"
    manifest = load_json(manifest_path, {})
    if manifest:
        st = manifest.setdefault("stats", {})
        st["topicTaggedCount"] = tagged
        st["citedPaperCount"] = cited
        st["citationRate"] = round(cited / total, 4) if total else 0
        st["absCount"] = abs_n
        st["absRate"] = round(abs_n / total, 4) if total else 0
        if c_date:
            st["citationDate"] = c_date
        st["taxonomyGroupCount"] = len(GROUPS)
        st["taxonomyLeafCount"] = len(LEAVES)
        for vid, vstat in (manifest.get("venues") or {}).items():
            vstat["citedN"] = venue_cited.get(vid, 0)

        tax = public_taxonomy()
        for g in tax:
            sub_n_sum = 0
            for s in g["subs"]:
                s["n"] = leaf_total.get(s["id"], 0)
                s["primaryN"] = primary_total.get(s["id"], 0)
                sub_n_sum += s["n"]
            # Distinct papers per group = sum of primaryN for leaves in group.
            g["n"] = sum(s["primaryN"] for s in g["subs"])
        manifest["taxonomy"] = {"groups": tax, "mode": "multi-label (f[0] primary; g.n counts primary papers)"}
        tmpm = manifest_path.with_suffix(".json.tmp")
        tmpm.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        tmpm.replace(manifest_path)

    # Ensure frontier blogs carry topic tags without overwriting GPU-computed tags.
    blogs_path = root / "data" / "blogs.json"
    blogs_obj = load_json(blogs_path, {})
    blogs = blogs_obj.get("blogs") or []
    b_changed = False
    for b in blogs:
        if not b.get("f"):
            f = lexicon_fallback_tags(b.get("t") or "", b.get("ab") or "")
            if f:
                b["f"] = f
                b_changed = True
    if b_changed:
        blogs_obj["count"] = len(blogs)
        tmpb = blogs_path.with_suffix(".json.tmp")
        tmpb.write_text(json.dumps(blogs_obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmpb.replace(blogs_path)

    summary = {"total": total, "tagged": tagged, "cited": cited, "c_date": c_date, "absCount": abs_n, "featured": len(featured), "blogs": len(blogs)}
    print(f"[enrich] summary={summary}", flush=True)
    return summary


def main() -> int:
    apply_enrichment_to_outputs(ROOT / "data")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
