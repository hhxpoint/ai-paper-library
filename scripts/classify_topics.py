"""Multi-label hierarchical topic classifier for Bibliotheca.

Combines two complementary signals over BAAI/bge-m3 embeddings:
  1. Prototype similarity: cosine to curated exemplar phrases of each leaf
     (0.45 * centroid cosine + 0.55 * mean top-3 exemplar cosine).
  2. Curated lexicon evidence: domain-signature regex hits on title and abstract
     (title hits weighted higher; homonym-safe when combined with proto floor).

Leaf `cut` in taxonomy.py is the pure-similarity floor for non-lexicon assignment.
Outputs 1..4 leaf IDs per item (ordered best-first, f[0] = primary subtopic).
Embeddings are cached once to disk so threshold tuning never re-runs the model.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np

from .taxonomy import GROUPS, GROUP_LEAVES, LEAVES
from .sources_arxiv_map import strict_title_key

ROOT = Path(__file__).resolve().parents[1]
SHARDS = ROOT / "data" / "shards"
MODEL_DIR = "D:/tmp/models/bge-m3"
EMB_CACHE = Path("D:/tmp/paper_emb_1024.f16.npy")
CACHE_PATH = ROOT / "cache" / "topic_map.json"
VERSION = 1

# Per-group tuning overrides can live here if a leaf proves noisy after audit.
LEAF_OVERRIDES: dict[str, dict] = {}

MAX_TAGS = 4
MARGIN = 0.055
LEX_TITLE_W = 2.2
LEX_ABS_W = 0.65


def compile_leaf_patterns() -> list[list[re.Pattern]]:
    out = []
    for leaf in LEAVES:
        flags = re.I if any(ord(c) > 127 for c in " ".join(leaf["pats"])) else 0
        # Case-insensitive matching everywhere: patterns are lowercase regexes;
        # abbreviations like MoE/CUDA/VLA match case-insensitively too, except pure
        # short acronyms which already have \b word boundaries.
        flags = re.I
        out.append([re.compile(p, flags) for p in leaf["pats"]])
    return out


def lexicon_raw_scores(title: str, abstract: str, compiled: list[list[re.Pattern]] | None = None) -> np.ndarray:
    if compiled is None:
        compiled = compile_leaf_patterns()
    t = title or ""
    a = (abstract or "")[:2400]
    scores = np.zeros(len(LEAVES), dtype=np.float32)
    for li, pats in enumerate(compiled):
        th = sum(1 for p in pats if p.search(t))
        if th == 0 and not a:
            continue
        ah = sum(1 for p in pats if p.search(a)) if a else 0
        scores[li] = th * LEX_TITLE_W + min(ah, 8) * LEX_ABS_W
    return scores


def lex_score_norm(lex_raw: np.ndarray) -> np.ndarray:
    return 1.0 - np.exp(-lex_raw / 3.0)


def classify_from_scores(
    proto_sims: np.ndarray,
    lex_raw: np.ndarray,
    max_tags: int = MAX_TAGS,
    margin: float = MARGIN,
) -> list[str]:
    """Pure selection logic given a single item's 74 prototype sims and raw lex scores."""
    n = len(LEAVES)
    lex_s = lex_score_norm(lex_raw)
    cuts = np.array([LEAF_OVERRIDES.get(l["id"], {}).get("cut", l["cut"]) for l in LEAVES])
    # Qualifying: either strong lexicon evidence (guarded by near-cut proto) or pure high sim.
    qual = ((lex_s >= 0.32) & (proto_sims >= cuts - 0.11)) | (proto_sims >= cuts)
    scores = 0.62 * proto_sims + 0.38 * lex_s
    scores = np.where(qual, scores, -1.0)
    order = np.argsort(-scores)
    chosen: list[str] = []
    group_cnt: dict[str, int] = {}
    top_score = -1.0
    for idx in order:
        sc = float(scores[idx])
        if sc < 0:
            break
        if not chosen:
            # Never force a completely unrelated tag on empty/garbage text, but research
            # papers almost always pass the floor of their best leaf.
            chosen.append(LEAVES[idx]["id"])
            top_score = sc
            g = LEAVES[idx]["g"]
            group_cnt[g] = group_cnt.get(g, 0) + 1
            continue
        if len(chosen) >= max_tags:
            break
        if sc < top_score - margin:
            break
        leaf = LEAVES[idx]
        g = leaf["g"]
        # Cap at 2 tags per top-level group so one paper doesn't flood 4 sibling leaves.
        if group_cnt.get(g, 0) >= 2:
            continue
        # Secondary tag must have real support beyond being close to a weak top1.
        if not (lex_s[idx] >= 0.20 or proto_sims[idx] >= cuts[idx] + 0.01):
            continue
        chosen.append(leaf["id"])
        group_cnt[g] = group_cnt.get(g, 0) + 1
    return chosen


def encode_texts(
    texts: list[str],
    model_dir: str = MODEL_DIR,
    batch_size: int = 40,
    max_len: int = 192,
    ckpt_path: Path | None = None,
) -> np.ndarray:
    """GPU batched bge-m3 CLS embeddings, length-sorted batches for minimal padding.

    Uses SDPA attention to avoid quadratic memory blowup on 8GB GPUs. When ckpt_path
    is given, persists progress after each 16k-text chunk and resumes cleanly.
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True, attn_implementation="sdpa").half().cuda().eval()

    n = len(texts)
    out = np.zeros((n, 1024), dtype=np.float16)
    order = sorted(range(n), key=lambda i: len(texts[i]))
    t0 = time.time()
    state_path = Path(str(ckpt_path) + ".state") if ckpt_path is not None else None

    chunks_done = 0
    chunk_size = 16000
    if state_path and state_path.exists() and ckpt_path and ckpt_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        if st.get("n") == n and st.get("maxLen") == max_len:
            chunks_done = int(st.get("chunksDone", 0))
            out = np.load(ckpt_path)
            print(f"[encode] resuming from chunk {chunks_done} ({chunks_done*chunk_size} texts already done)", flush=True)

    with torch.inference_mode():
        for chunk_idx in range(chunks_done, (n + chunk_size - 1) // chunk_size):
            c_start = chunk_idx * chunk_size
            c_end = min(n, c_start + chunk_size)
            for b_start in range(c_start, c_end, batch_size):
                idxs = order[b_start:min(c_end, b_start + batch_size)]
                batch = [texts[i] for i in idxs]
                enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
                hidden = model(**enc).last_hidden_state[:, 0].float()
                hidden = F.normalize(hidden, p=2, dim=1)
                arr = hidden.cpu().numpy().astype(np.float16)
                for j, i in enumerate(idxs):
                    out[i] = arr[j]
            done = c_end
            if ckpt_path is not None and state_path is not None:
                np.save(ckpt_path, out)
                state_path.write_text(json.dumps({"n": n, "maxLen": max_len, "chunksDone": chunk_idx + 1}), encoding="utf-8")
            el = time.time() - t0
            print(f"[encode] {done}/{n} chunk={chunk_idx+1} elapsed={el:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()
    return out


def leaf_prototype_matrix(model_dir: str = MODEL_DIR) -> np.ndarray:
    """Return (74, 1024) centroid-like prototype matrix + per-leaf exemplars cached to npz."""
    proto_path = ROOT / "cache" / "topic_prototypes.npz"
    ex_texts: list[str] = []
    spans: list[tuple[int, int]] = []
    for leaf in LEAVES:
        s = len(ex_texts)
        ex_texts.extend(leaf["ex"])
        spans.append((s, len(ex_texts)))
    vecs = encode_texts(ex_texts, model_dir=model_dir, batch_size=32, max_len=64).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12

    # Store stacked exemplars padded to max count for top-3 cosine computation.
    max_e = max(b - a for a, b in spans)
    ex_mat = np.zeros((len(LEAVES), max_e, 1024), dtype=np.float32)
    mask = np.zeros((len(LEAVES), max_e), dtype=bool)
    for li, (a, b) in enumerate(spans):
        k = b - a
        ex_mat[li, :k] = vecs[a:b]
        mask[li, :k] = True
    centroid = np.zeros((len(LEAVES), 1024), dtype=np.float32)
    for li, (a, b) in enumerate(spans):
        c = vecs[a:b].mean(axis=0)
        centroid[li] = c / (np.linalg.norm(c) + 1e-12)
    np.savez_compressed(proto_path, ex_mat=ex_mat, mask=mask, centroid=centroid)
    print(f"[proto] saved {proto_path} shape={ex_mat.shape}", flush=True)
    return proto_path


def load_prototypes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    proto_path = ROOT / "cache" / "topic_prototypes.npz"
    if not proto_path.exists():
        leaf_prototype_matrix()
    z = np.load(proto_path)
    return z["ex_mat"], z["mask"], z["centroid"]


def compute_proto_sims(doc_vecs: np.ndarray, ex_mat: np.ndarray, mask: np.ndarray, centroid: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """doc_vecs: (N,1024) normalized. Returns (N,74) prototype similarities."""
    n = doc_vecs.shape[0]
    out = np.zeros((n, len(LEAVES)), dtype=np.float32)
    ex_flat = ex_mat.reshape(-1, 1024)
    k_per = ex_mat.shape[1]
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        v = doc_vecs[s:e].astype(np.float32)
        c_sim = v @ centroid.T  # (B,74)
        ex_sim = (v @ ex_flat.T).reshape(e - s, len(LEAVES), k_per)
        ex_sim = np.where(mask[None, :, :], ex_sim, -1.0)
        top3 = np.sort(ex_sim, axis=2)[:, :, -3:]
        t3_mean = np.where(top3 > -0.5, top3, 0.0).sum(axis=2) / np.maximum((top3 > -0.5).sum(axis=2), 1)
        out[s:e] = 0.45 * c_sim + 0.55 * t3_mean
    return out


def load_papers(shards_dir: Path = SHARDS) -> tuple[list[str], list[str], list[str]]:
    """Return (paper_ids, titles, abstracts) across all shards."""
    pids: list[str] = []
    titles: list[str] = []
    abstracts: list[str] = []
    for fp in sorted(shards_dir.glob("*/*.json")):
        if fp.name.endswith(".abs.json"):
            continue
        side_path = fp.with_name(fp.stem + ".abs.json")
        side = json.loads(side_path.read_text(encoding="utf-8")) if side_path.exists() else {}
        obj = json.loads(fp.read_text(encoding="utf-8"))
        for p in obj["papers"]:
            pids.append(p["i"])
            titles.append(p.get("t") or "")
            abstracts.append((side.get(p["i"]) or {}).get("ab") or "")
    return pids, titles, abstracts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--emb-cache", default=str(EMB_CACHE))
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--recompute-emb", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    emb_path = Path(args.emb_cache)
    pids, titles, abstracts = load_papers()
    print(f"[cls] loaded {len(pids)} papers from shards", flush=True)

    if emb_path.exists() and not args.recompute_emb and np.load(emb_path, mmap_mode="r").shape[0] == len(pids):
        doc_vecs = np.load(emb_path)
        print(f"[cls] loaded cached embeddings {emb_path} shape={doc_vecs.shape}", flush=True)
    else:
        texts = []
        for t, a in zip(titles, abstracts):
            s = t
            if a:
                s = f"{t}. {a[:1500]}"
            texts.append(s)
        doc_vecs = encode_texts(texts, model_dir=args.model_dir, batch_size=args.batch_size, max_len=args.max_len, ckpt_path=emb_path)
        np.save(emb_path, doc_vecs)
        Path(str(emb_path) + ".state").unlink(missing_ok=True)
        print(f"[cls] saved embeddings to {emb_path}", flush=True)

    # Ensure unit norm in float32
    doc_f32 = doc_vecs.astype(np.float32)
    doc_f32 /= np.linalg.norm(doc_f32, axis=1, keepdims=True) + 1e-12

    ex_mat, mask, centroid = load_prototypes()
    proto_sims = compute_proto_sims(doc_f32, ex_mat, mask, centroid)
    np.save(Path(args.emb_cache).with_name("paper_proto_sims.npy"), proto_sims.astype(np.float16))

    compiled = compile_leaf_patterns()
    topic_map: dict[str, dict] = {}
    leaf_counts: dict[str, int] = {}
    primary_counts: dict[str, int] = {}
    tag_dist: dict[int, int] = {}
    t0 = time.time()
    for i, pid in enumerate(pids):
        lex_raw = lexicon_raw_scores(titles[i], abstracts[i], compiled)
        f = classify_from_scores(proto_sims[i], lex_raw)
        if not f:
            f = [LEAVES[int(np.argmax(proto_sims[i]))]["id"]]
        tag_dist[len(f)] = tag_dist.get(len(f), 0) + 1
        for x in f:
            leaf_counts[x] = leaf_counts.get(x, 0) + 1
        primary_counts[f[0]] = primary_counts.get(f[0], 0) + 1
        key = strict_title_key(titles[i])
        if key:
            # In case of duplicate titles across venues, keep first (stable deterministic order).
            topic_map.setdefault(key, {"f": f, "v": VERSION})

    print(f"[cls] scored {len(pids)} in {time.time()-t0:.0f}s tag_dist={tag_dist}", flush=True)
    if not args.dry_run:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"version": VERSION, "map": topic_map}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(CACHE_PATH)
        print(f"[cls] wrote {CACHE_PATH} uniqueTitles={len(topic_map)}", flush=True)

    report = {
        "leafTotal": {l["id"]: leaf_counts.get(l["id"], 0) for l in LEAVES},
        "leafPrimary": {l["id"]: primary_counts.get(l["id"], 0) for l in LEAVES},
        "groups": {g["id"]: sum(leaf_total for lid, leaf_total in ((l["id"], leaf_counts.get(l["id"], 0)) for l in LEAVES) if l["g"] == g["id"]) for g in GROUPS},
        "tagDist": tag_dist,
    }
    Path("/d/tmp/topic-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for g in GROUPS:
        leaves_in = [l for l in LEAVES if l["g"] == g["id"]]
        print(f"GROUP {g['id']} ({g['zh']}): total_tags={sum(leaf_counts.get(l['id'],0) for l in leaves_in)}")
        for l in leaves_in:
            print(f"  {l['id']:14s} {l['zh']:10s} total={leaf_counts.get(l['id'],0):6d} primary={primary_counts.get(l['id'],0):6d} cut={l['cut']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
