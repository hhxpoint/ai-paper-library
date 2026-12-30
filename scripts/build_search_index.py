"""Build compact hybrid-search indexes shared by browser offline Worker and Cloudflare Worker.

Produces in data/index/ (committed to git, each .gz file < 12 MB for jsDelivr):
  - manifest.json          (shards table, venues, leaf/group tables, zh2en, file part metadata)
  - lex-0.bin.gz           (BM25 term dictionary + varint postings)
  - meta.bin.gz            (per-doc shard/row/venue/year/kind/docLen/flags/citations arrays)
  - tags.bin.gz            (4 ordered leaf indices per doc, 255 = empty)
  - vec-0..N.bin.gz        (int8 128d PCA unit vectors, contiguous doc ranges, scale=250)
  - concepts.json          (concept keys + specificity weights)
  - cvec-0.bin.gz          (int8 128d concept vectors aligned with concepts.json keys)

Also in data/index/:
  - coarse.bin.gz         (256 fp32 centroids + u32 clusterOffsets + u32 clusterDocIds)
  - pcaw.bin              (PCA mu + W for online bge-m3 query projection)
  - ctx/<shardIdx>.json   ([title, year, abSnippet180, pid, ax, url] per row for /ask context)

Both the offline browser Worker and the Cloudflare Worker fetch the exact same
files from jsDelivr / raw.githubusercontent and share hybrid-core.mjs.

Stopwords, stemmer and tokenizer MUST stay byte-for-byte compatible with the JS
implementations in hybrid-core.mjs (workers/library-api and main site).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import shutil
import struct
import time
from array import array
from collections import Counter
from pathlib import Path

import numpy as np

from .taxonomy import GROUPS, LEAVES, LEAF_BY_ID
from .classify_topics import (
    EMB_CACHE,
    MODEL_DIR,
    SHARDS,
    compute_proto_sims,
    encode_texts,
    load_papers,
    load_prototypes,
)
from .concept_lexicon import CONCEPT_PAIRS, EXTRA_EN_PHRASES

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "data" / "index"
PCA_CACHE = ROOT / "cache" / "pca128.npz"

DIMS = 128
QSCALE = 250
N_CLUSTERS = 256

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "for", "with", "by", "from",
    "at", "as", "is", "are", "was", "were", "be", "been", "being", "into", "via", "using", "use",
    "used", "uses", "based", "on", "over", "under", "between", "through", "toward", "towards",
    "their", "its", "this", "that", "these", "those", "we", "our", "you", "your", "it", "can",
    "how", "what", "when", "where", "which", "who", "why", "not", "no", "nor", "than", "then",
    "them", "they", "he", "she", "his", "her", "there", "here", "also", "more", "most", "less",
    "such", "both", "each", "all", "any", "some", "other", "new", "method", "methods", "approach",
    "approaches", "model", "models", "learning", "network", "networks", "neural", "deep",
}


def stem_token(w: str) -> str:
    n = len(w)
    if n <= 4:
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith("sses"):
        return w[:-2]
    if w.endswith("ing") and n > 6:
        b = w[:-3]
        bl = len(b)
        if bl >= 3 and b[bl - 1] == b[bl - 2] and b[bl - 1] not in "lsz":
            b = b[:-1]
        return b
    if w.endswith("ed") and n > 5:
        b = w[:-2]
        bl = len(b)
        if bl >= 3 and b[bl - 1] == b[bl - 2]:
            b = b[:-1]
        return b
    if w.endswith("es") and n > 5 and (w.endswith("ches") or w.endswith("shes") or w.endswith("xes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and not w.endswith("us") and n > 4:
        return w[:-1]
    return w


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for raw in TOKEN_RE.findall((text or "").lower()):
        if len(raw) < 2:
            continue
        if raw in STOPWORDS:
            continue
        s = stem_token(raw)
        if len(s) >= 2 and s not in STOPWORDS:
            out.append(s)
    return out


def pack_varints(delta_doc: np.ndarray, tf: np.ndarray) -> bytes:
    """LEB128 unsigned delta-docid + LEB128 tf per posting."""
    dd = delta_doc.tolist()
    tt = tf.tolist()
    res = bytearray()
    ap = res.append
    for d, t in zip(dd, tt):
        if d < 128 and t < 128:
            ap(d)
            ap(t)
            continue
        x = d
        while x >= 0x80:
            ap((x & 0x7F) | 0x80)
            x >>= 7
        ap(x)
        y = t
        while y >= 0x80:
            ap((y & 0x7F) | 0x80)
            y >>= 7
        ap(y)
    return bytes(res)


def write_gz(path: Path, data: bytes) -> tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    comp = gzip.compress(data, compresslevel=6, mtime=0)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(comp)
    tmp.replace(path)
    return len(data), len(comp)


def load_all_records():
    """Deterministic doc order matching load_papers() for papers, then blogs."""
    pids: list[str] = []
    titles: list[str] = []
    abstracts: list[str] = []
    shard_keys: list[str] = []
    rows: list[int] = []
    venues: list[str] = []
    years: list[int] = []
    kinds: list[int] = []
    flags: list[int] = []
    cits: list[int] = []
    axs: list[str] = []
    urls: list[str] = []

    shard_names: list[str] = []
    shard_vy: list[tuple[str, int]] = []
    shard_index: dict[str, int] = {}

    citations_obj = json.loads((ROOT / "cache" / "citations.json").read_text("utf-8")) if (ROOT / "cache" / "citations.json").exists() else {}
    citations = citations_obj.get("papers") or {}

    for fp in sorted(SHARDS.glob("*/*.json")):
        if fp.name.endswith(".abs.json"):
            continue
        skey = f"{fp.parent.name}/{fp.stem}"
        if skey not in shard_index:
            shard_index[skey] = len(shard_names)
            shard_names.append(skey)
            shard_vy.append((fp.parent.name, int(fp.stem)))
        sidx = shard_index[skey]
        v_abbr = fp.parent.name
        y = int(fp.stem)
        obj = json.loads(fp.read_text(encoding="utf-8"))
        side_path = fp.with_name(fp.stem + ".abs.json")
        side = json.loads(side_path.read_text(encoding="utf-8")) if side_path.exists() else {}
        for ri, p in enumerate(obj["papers"]):
            pid = p["i"]
            t = p.get("t") or ""
            ab = (side.get(pid) or {}).get("ab") or ""
            aw = [a.lower() for a in (p.get("aw") or [])]
            fl = 0
            if any(("best paper" in a or "outstanding" in a) and not any(k in a for k in ("runner", "honorable", "honourable", "candidate")) for a in aw):
                fl |= 1
            pt = str(p.get("p") or "").lower()
            if any("oral" in a for a in aw) or "oral" in pt:
                fl |= 2
            if any("spotlight" in a or "highlight" in a for a in aw) or "spotlight" in pt or "highlight" in pt:
                fl |= 4
            if aw:
                fl |= 8
            if p.get("ax"):
                fl |= 16
            if ab:
                fl |= 32
            if not p.get("tr"):
                fl |= 64
            c_obj = citations.get(pid)
            c_val = 0xFFFFFFFF
            if isinstance(c_obj, dict) and isinstance(c_obj.get("c"), int) and c_obj["c"] >= 0:
                c_val = c_obj["c"]
            pids.append(pid)
            titles.append(t)
            abstracts.append(ab)
            shard_keys.append(skey)
            rows.append(ri)
            venues.append(v_abbr)
            years.append(y)
            kinds.append(0)
            flags.append(fl)
            cits.append(c_val)
            axs.append(p.get("ax") or "")
            urls.append("")
    n_papers = len(pids)

    blogs_obj = json.loads((ROOT / "data" / "blogs.json").read_text("utf-8"))
    blogs = blogs_obj.get("blogs") or []
    # Blog pseudo-shard appended at index len(shard_names).
    shard_index["blogs"] = len(shard_names)
    shard_names.append("blogs")
    shard_vy.append(("blogs", 0))
    blog_sidx = len(shard_names) - 1
    venue_list = sorted(set(venues))
    venue_idx_map = {v: i for i, v in enumerate(venue_list)}

    for bi, b in enumerate(blogs):
        d = b.get("d") or ""
        by = int(d[:4]) if len(d) >= 4 and d[:4].isdigit() else 0
        pids.append(b["i"])
        titles.append(b.get("t") or "")
        abstracts.append(b.get("ab") or "")
        shard_keys.append("blogs")
        rows.append(bi)
        venues.append("")
        years.append(by)
        kinds.append(2 if b.get("kind") == "report" else 1)
        flags.append(0)
        cits.append(0xFFFFFFFF)
        axs.append(b.get("ax") or "")
        urls.append(b.get("url") or "")

    sidx_arr = np.array([shard_index[s] for s in shard_keys], dtype=np.uint16)
    row_arr = np.array(rows, dtype=np.uint32)
    vidx_arr = np.array([venue_idx_map.get(v, 255) for v in venues], dtype=np.uint8)
    year_arr = np.array(years, dtype=np.uint16)
    kind_arr = np.array(kinds, dtype=np.uint8)
    flag_arr = np.array(flags, dtype=np.uint8)
    cit_arr = np.array(cits, dtype=np.uint32)

    return {
        "pids": pids, "titles": titles, "abstracts": abstracts, "n_papers": n_papers,
        "shards": [{"id": s, "v": v, "y": y} for s, (v, y) in zip(shard_names, shard_vy)],
        "venues": venue_list,
        "sidx": sidx_arr, "row": row_arr, "vidx": vidx_arr, "year": year_arr,
        "kind": kind_arr, "flags": flag_arr, "cit": cit_arr, "blogs": blogs,
        "axs": axs, "urls": urls,
    }


def encode_blogs_and_tag(rec) -> np.ndarray:
    """GPU-encode blog titles+abstracts and compute GPU-quality topic tags for blogs.json."""
    blogs = rec["blogs"]
    texts = []
    for b in blogs:
        t = b.get("t") or ""
        a = b.get("ab") or ""
        texts.append(f"{t}. {a[:1500]}" if a else t)
    vecs = encode_texts(texts, model_dir=MODEL_DIR, batch_size=96, max_len=192)
    blog_cache = ROOT / ".cache" / "blog_emb_1024.f16.npy"
    blog_cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(blog_cache, vecs)
    vf = vecs.astype(np.float32)
    vf /= np.linalg.norm(vf, axis=1, keepdims=True) + 1e-12
    ex_mat, mask, centroid = load_prototypes()
    sims = compute_proto_sims(vf, ex_mat, mask, centroid)
    from .classify_topics import classify_from_scores, compile_leaf_patterns, lexicon_raw_scores

    compiled = compile_leaf_patterns()
    from .taxonomy import LEAVES
    leaf_ids = [l["id"] for l in LEAVES]
    for bi, b in enumerate(blogs):
        f = classify_from_scores(sims[bi], lexicon_raw_scores(b.get("t") or "", b.get("ab") or "", compiled))
        if not f:
            f = [leaf_ids[int(np.argmax(sims[bi]))]]
        b["f"] = f
    obj = json.loads((ROOT / "data" / "blogs.json").read_text("utf-8"))
    # Merge f back by blog id so any concurrent fields stay intact.
    by_id = {b["i"]: b.get("f") for b in blogs if b.get("f")}
    for b in obj.get("blogs") or []:
        if by_id.get(b["i"]):
            b["f"] = by_id[b["i"]]
    tmp = (ROOT / "data" / "blogs.json").with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(ROOT / "data" / "blogs.json")
    print(f"[idx] wrote f tags for {len(by_id)}/{len(blogs)} blogs", flush=True)
    return vecs


def fit_pca(paper_emb_mmap: np.ndarray, blog_emb: np.ndarray | None, n_papers: int) -> tuple[np.ndarray, np.ndarray, float]:
    if PCA_CACHE.exists():
        z = np.load(PCA_CACHE)
        if int(z["nfit"]) == n_papers:
            print(f"[pca] loaded cached PCA from {PCA_CACHE} explained={float(z['explained']):.4f}", flush=True)
            return z["mu"], z["W"], float(z["explained"])
    t0 = time.time()
    mu = np.zeros(1024, dtype=np.float64)
    n_total = paper_emb_mmap.shape[0] + (blog_emb.shape[0] if blog_emb is not None else 0)
    for s in range(0, paper_emb_mmap.shape[0], 8192):
        x = paper_emb_mmap[s:s + 8192].astype(np.float64)
        mu += x.sum(axis=0)
    if blog_emb is not None:
        mu += blog_emb.astype(np.float64).sum(axis=0)
    mu /= n_total

    cov = np.zeros((1024, 1024), dtype=np.float64)
    for s in range(0, paper_emb_mmap.shape[0], 8192):
        x = paper_emb_mmap[s:s + 8192].astype(np.float64) - mu
        cov += x.T @ x
    if blog_emb is not None:
        x = blog_emb.astype(np.float64) - mu
        cov += x.T @ x
    cov /= (n_total - 1)
    vals, vecs = np.linalg.eigh(cov)
    explained = float(vals[::-1][:DIMS].sum() / vals.sum())
    W = vecs[:, ::-1][:, :DIMS].astype(np.float32)
    mu32 = mu.astype(np.float32)
    np.savez_compressed(PCA_CACHE, mu=mu32, W=W, explained=np.float64(explained), nfit=np.int64(n_papers))
    print(f"[pca] fitted PCA-{DIMS} explained variance={explained:.4f} in {time.time()-t0:.1f}s", flush=True)
    return mu32, W, explained


def project_int8(emb: np.ndarray, mu: np.ndarray, W: np.ndarray) -> np.ndarray:
    out = np.empty((emb.shape[0], DIMS), dtype=np.int8)
    for s in range(0, emb.shape[0], 8192):
        x = emb[s:s + 8192].astype(np.float32) - mu
        y = x @ W
        y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-12
        out[s:s + 8192] = np.clip(np.round(y * QSCALE), -127, 127).astype(np.int8)
    return out


def build_bm25_exact(rec, doc_tags: np.ndarray, leaf_en_names: list[str]) -> tuple[bytes, np.ndarray, dict]:
    n_docs = len(rec["titles"])
    V_raw = 0
    vocab_map: dict[str, int] = {}
    vocab_list: list[str] = []
    did_parts = []
    tid_parts = []
    tf_parts = []
    dl_all = np.zeros(n_docs, dtype=np.uint32)

    for s in range(0, n_docs, 8000):
        e = min(n_docs, s + 8000)
        cd, ct, cf = [], [], []
        for i in range(s, e):
            stems = tokenize(rec["titles"][i])
            for li in doc_tags[i]:
                if li == 255:
                    continue
                tw = 2 if li == doc_tags[i][0] else 1
                stems.extend(tokenize(leaf_en_names[int(li)]) * tw)
            counts = Counter(stems)
            dl_all[i] = min(255, sum(counts.values()))
            cd.append(np.full(len(counts), i, dtype=np.int32))
            tids = []
            tfs = []
            for w, c in counts.items():
                tid = vocab_map.get(w)
                if tid is None:
                    tid = V_raw
                    vocab_map[w] = tid
                    vocab_list.append(w)
                    V_raw += 1
                tids.append(tid)
                tfs.append(min(c, 255))
            ct.append(np.array(tids, dtype=np.int32))
            cf.append(np.array(tfs, dtype=np.int32))
        did_parts.append(np.concatenate(cd))
        tid_parts.append(np.concatenate(ct))
        tf_parts.append(np.concatenate(cf))

    did = np.concatenate(did_parts)
    tid = np.concatenate(tid_parts)
    tf = np.concatenate(tf_parts)
    del did_parts, tid_parts, tf_parts

    # Counts of docs per raw term (already unique per doc).
    df_raw = np.bincount(tid, minlength=V_raw)
    keep_raw = np.nonzero((df_raw >= 2) & (df_raw <= int(n_docs * 0.6)))[0]
    # keep_raw is ascending raw id (insertion order); sort alphabetically by stem string.
    keep_sorted = sorted((vocab_list[r] for r in keep_raw), key=lambda x: x.encode("utf-8"))
    V = len(keep_sorted)
    # Map old raw id -> new compact sorted id (or -1).
    old_to_new = np.full(V_raw, -1, dtype=np.int32)
    new_strings: list[str] = []
    # Build sorted raw indices in same order as keep_sorted.
    sorted_raw = sorted(keep_raw.tolist(), key=lambda r: vocab_list[r].encode("utf-8"))
    for new_id, old_id in enumerate(sorted_raw):
        old_to_new[old_id] = new_id
        new_strings.append(vocab_list[old_id])

    mask = old_to_new[tid] >= 0
    did = did[mask]
    tid = old_to_new[tid[mask]]
    tf = tf[mask]

    # Lexicographic sort by (term, doc).
    order = np.lexsort((did, tid))
    tid_s = tid[order]
    did_s = did[order]
    tf_s = tf[order]
    total_postings = len(tid_s)
    print(f"[lex] vocab={V} rawVocab={V_raw} postings={total_postings} avgdl={float(dl_all.mean()):.2f}", flush=True)

    starts = np.r_[0, np.flatnonzero(np.diff(tid_s)) + 1]
    ends = np.r_[starts[1:], total_postings]

    # String blob
    str_blob = bytearray()
    str_offsets = np.zeros(V, dtype=np.uint32)
    str_lens = np.zeros(V, dtype=np.uint32)
    for i, s in enumerate(new_strings):
        b = s.encode("ascii")
        str_offsets[i] = len(str_blob)
        str_lens[i] = len(b)
        str_blob.extend(b)

    # Term table placeholders (fill after encoding postings)
    term_table = bytearray(V * 16)
    postings_blob = bytearray()
    cur_off = 0
    for ti in range(V):
        a, b = int(starts[ti]), int(ends[ti])
        doc_slice = did_s[a:b]
        tf_slice = tf_s[a:b]
        deltas = np.empty_like(doc_slice)
        deltas[0] = doc_slice[0]
        if len(doc_slice) > 1:
            deltas[1:] = np.diff(doc_slice)
        encoded = pack_varints(deltas, tf_slice)
        postings_blob.extend(encoded)
        struct.pack_into("<IIII", term_table, ti * 16, int(str_offsets[ti]), int(str_lens[ti]), b - a, cur_off)
        cur_off += len(encoded)

    N = n_docs
    avgdl = float(dl_all.mean())
    header_size = 64
    term_index_off = header_size
    str_off = term_index_off + len(term_table)
    post_off = str_off + len(str_blob)
    header = struct.pack(
        "<4sIIIfffIIII20x",
        b"LEX1", 1, V, N, avgdl, 1.2, 0.75, len(postings_blob),
        term_index_off, str_off, post_off,
    )
    assert len(header) == 64
    buf = header + bytes(term_table) + bytes(str_blob) + bytes(postings_blob)
    info = {"vocab": V, "postings": int(total_postings), "avgdl": round(avgdl, 3), "uncompressedBytes": len(buf)}
    return buf, np.minimum(dl_all, 255).astype(np.uint8), info


def write_meta(rec, dl_u8: np.ndarray) -> bytes:
    n = len(rec["pids"])
    sections = [
        rec["sidx"].astype("<u2").tobytes(),
        rec["row"].astype("<u4").tobytes(),
        rec["vidx"].astype(np.uint8).tobytes(),
        rec["year"].astype("<u2").tobytes(),
        rec["kind"].astype(np.uint8).tobytes(),
        dl_u8.astype(np.uint8).tobytes(),
        rec["flags"].astype(np.uint8).tobytes(),
        rec["cit"].astype("<u4").tobytes(),
    ]
    header_size = 16 + 12 * len(sections)
    # Align each section to 4 bytes.
    offset = header_size
    offsets = []
    for b in sections:
        pad = (-offset) % 4
        offset += pad
        offsets.append((offset, len(b)))
        offset += len(b)
    out = bytearray(offset)
    struct.pack_into("<4sIII", out, 0, b"BMET", 1, n, len(sections))
    for i, (off, length) in enumerate(offsets):
        struct.pack_into("<III", out, 16 + i * 12, i, off, length)
    for i, b in enumerate(sections):
        off, _ = offsets[i]
        out[off:off + len(b)] = b
    return bytes(out)


def fit_clusters(vecs_i8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.cluster import MiniBatchKMeans

    n = vecs_i8.shape[0]
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(n, size=min(45000, n), replace=False)
    X_sample = vecs_i8[sample_idx].astype(np.float32) / QSCALE
    km = MiniBatchKMeans(n_clusters=N_CLUSTERS, batch_size=4096, max_iter=120, n_init=3, random_state=42)
    km.fit(X_sample)
    centroids = km.cluster_centers_.astype(np.float32)
    norms = np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12
    centroids /= norms

    # Full assignment via cosine (dot on unit vectors) in chunks.
    assignments = np.empty(n, dtype=np.uint8)
    for s in range(0, n, 16384):
        v = vecs_i8[s:s + 16384].astype(np.float32) / QSCALE
        sim = v @ centroids.T
        assignments[s:s + 16384] = np.argmax(sim, axis=1).astype(np.uint8)

    order = np.argsort(assignments, kind="stable").astype(np.uint32)
    counts = np.bincount(assignments, minlength=N_CLUSTERS)
    offsets = np.r_[0, np.cumsum(counts)].astype(np.uint32)
    b_cent = centroids.astype("<f4").tobytes()
    b_off = offsets.astype("<u4").tobytes()
    b_doc = order.astype("<u4").tobytes()
    hdr = struct.pack("<4sIII", b"COAR", 1, N_CLUSTERS, n)
    buf = hdr + b_cent + b_off + b_doc
    return buf, centroids, assignments


def build_concepts(rec, mu: np.ndarray, W: np.ndarray) -> tuple[bytes, bytes, dict]:
    keys: list[str] = []
    weights: list[float] = []
    text_for_vec: list[str] = []
    seen: set[str] = set()

    def add_key(k: str, weight: float, vec_text: str):
        kk = k.strip().lower()
        if not kk or kk in seen or len(kk) > 90:
            return
        seen.add(kk)
        keys.append(kk)
        weights.append(round(float(weight), 3))
        text_for_vec.append(vec_text)

    for zh, en in CONCEPT_PAIRS:
        # Chinese anchor: vector from combined zh + en embedding below via pair encoding.
        add_key(zh, 1.35 + min(2.2, len(zh) * 0.18), f"{zh} {en}")
        add_key(en, 1.1 + min(1.6, len(en.split()) * 0.3), en)

    for leaf in LEAVES:
        add_key(leaf["zh"], 2.2, f"{leaf['zh']} {leaf['en']}")
        add_key(leaf["en"], 1.9, leaf["en"])
        for ex in leaf["ex"]:
            add_key(ex, 1.2, ex)

    for ph in EXTRA_EN_PHRASES:
        add_key(ph, 1.4, ph)

    # Top title bigrams/trigrams (contain at least one non-stopword technical token).
    phrase_counts: Counter = Counter()
    for t in rec["titles"][:rec["n_papers"]]:
        words = re.findall(r"[a-z][a-z0-9]+", (t or "").lower())
        for ng in (2, 3):
            for i in range(len(words) - ng + 1):
                gram = words[i:i + ng]
                if any(w in STOPWORDS for w in gram[:1]) or any(w in STOPWORDS for w in gram[-1:]):
                    continue
                phrase_counts[" ".join(gram)] += 1
    for ph, c in phrase_counts.most_common(5000):
        if c < 14:
            continue
        add_key(ph, min(2.0, 1.0 + math.log10(c) * 0.35), ph)

    print(f"[concepts] encoding {len(keys)} concept strings on GPU...", flush=True)
    vecs = encode_texts(text_for_vec, model_dir=MODEL_DIR, batch_size=128, max_len=64)
    vf = vecs.astype(np.float32)
    vf /= np.linalg.norm(vf, axis=1, keepdims=True) + 1e-12

    y = (vf - mu) @ W
    y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-12
    cvecs_i8 = np.clip(np.round(y * QSCALE), -127, 127).astype(np.int8)

    cobj = {"v": 1, "dims": DIMS, "scale": QSCALE, "keys": keys, "weights": weights}
    cjson = json.dumps(cobj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    cbin = cvecs_i8.tobytes()
    print(f"[concepts] {len(keys)} concepts, vector bytes={len(cbin)}", flush=True)
    return cjson, cbin, cobj


LEAF_EXTRA_ALIASES: dict[str, list[str]] = {
    "llm-arch": ["大模型架构", "moe架构", "模型架构", "transformer架构"],
    "llm-pretrain": ["预训练", "scaling law", "scaling laws", "扩展律", "缩放定律"],
    "llm-sft": ["sft", "指令微调", "监督微调", "微调", "蒸馏"],
    "llm-rl": ["rlhf", "dpo", "ppo", "grpo", "后训练", "偏好优化", "强化学习后训练", "rlhf对齐"],
    "llm-reason": ["推理", "思维链", "cot", "reasoning", "数学推理", "逻辑推理", "测试时计算"],
    "llm-eval": ["评测", "评估", "基准", "bench", "benchmark", "大模型评测", "模型评测", "评估基准"],
    "llm-safety": ["安全", "对齐", "幻觉", "hallucination", "alignment", "jailbreak", "越狱", "偏见"],
    "llm-eff": ["推理加速", "量化", "剪枝", "kv cache", "kv缓存", "推理优化", "训练加速", "speculative decoding"],
    "llm-agent": ["智能体", "agent", "agents", "agentic", "多智能体", "multi-agent", "工具调用", "tool use", "mcp"],
    "llm-rag": ["rag", "检索增强", "长上下文", "long context", "向量检索", "知识库问答"],
    "llm-code": ["代码", "编程", "code", "coding", "代码生成", "swe", "程序员"],
    "llm-multiling": ["多语言", "低资源", "multilingual", "跨语言", "方言"],
    "emb-vla": ["vla", "视觉语言动作", "vision-language-action"],
    "emb-manip": ["机械臂", "操作", "抓取", "灵巧手", "manipulation", "grasping"],
    "emb-nav": ["导航", "空间智能", "navigation", "空间推理"],
    "emb-sim": ["仿真", "sim2real", "sim-to-real", "世界模型", "world model", "模拟器"],
    "emb-loco": ["人形机器人", "足式", "四足", "双足", "运动控制", "humanoid", "locomotion", "人形"],
    "emb-hri": ["示教", "遥操作", "人机协作", "行为克隆", "imitation learning", "模仿学习", "teleoperation"],
    "emb-drive": ["自动驾驶", "无人驾驶", "autonomous driving", "车载", "端到端自动驾驶"],
    "mm-vlm": ["多模态", "视觉语言模型", "vlm", "vlms", "多模态大模型", "多模态理解", "image-text", "看图"],
    "mm-vqa": ["vqa", "视觉问答", "文档理解", "图表理解", "chart", "document understanding"],
    "mm-ground": ["视觉定位", "指代", "grounding", "referring expression"],
    "mm-omni": ["全模态", "omni", "omnimodal", "跨模态统一", "any-to-any"],
    "gen-image": ["图像生成", "文生图", "图片生成", "画图", "image generation", "text-to-image", "文生图片", "生图"],
    "gen-video": ["视频生成", "文生视频", "图生视频", "text-to-video", "video generation", "sora", "视频合成"],
    "gen-edit": ["图像编辑", "可控生成", "定制生成", "风格化", "inpainting", "personalization", "edit"],
    "gen-3d": ["3d", "三维", "3d生成", "三维重建", "3d重建", "nerf", "高斯泼溅", "高斯溅射", "gaussian splatting", "点云生成", "mesh"],
    "gen-avatar": ["数字人", "虚拟人", "说话头像", "talking head", "肖像驱动", "avatar", "数字人生成"],
    "gen-eval": ["生成评测", "美学评分", "图像质量评价", "偏好奖励模型生成"],
    "sp-asr": ["语音识别", "asr", "speech recognition", "口语识别", "whisper"],
    "sp-tts": ["语音合成", "tts", "配音", "克隆声音", "声音克隆", "text-to-speech", "语音克隆", "音色"],
    "sp-audio": ["音频", "音乐生成", "音乐", "声音", "audio", "music generation", "音效"],
    "cv-detect": ["检测", "分割", "跟踪", "目标检测", "图像分割", "object detection", "segmentation", "tracking"],
    "cv-rep": ["视觉表征", "视觉预训练", "自监督视觉", "vit", "vision pretraining"],
    "cv-3d": ["深度估计", "位姿", "slam", "点云", "三维几何", "stereo", "pose estimation", "3d perception"],
    "cv-video": ["动作识别", "视频理解", "video understanding", "action recognition", "行为识别"],
    "cv-low": ["超分", "超分辨率", "图像复原", "去噪", "去模糊", "去雾", "底层视觉", "super-resolution"],
    "cv-med": ["医学影像", "医疗影像", "病理", "遥感", "medical imaging", "remote sensing", "ct", "mri"],
    "cv-ocr": ["ocr", "文字识别", "文档视觉", "票据识别", "公式识别"],
    "nlp-ie": ["信息抽取", "命名实体", "关系抽取", "知识图谱", "entity", "relation extraction"],
    "nlp-qa": ["问答", "信息检索", "搜索", "question answering", "retrieval"],
    "nlp-mt": ["机器翻译", "翻译", "translation"],
    "nlp-sum": ["摘要", "总结", "文本生成", "summarization"],
    "nlp-nlu": ["语义理解", "句法", "语法", "语义角色", "语言学", "nlu"],
    "ml-theory": ["泛化理论", "学习理论", "泛化", "generalization", "learning theory"],
    "ml-opt": ["优化算法", "优化器", "梯度下降", "optimizer", "loss landscape"],
    "ml-ssl": ["自监督", "对比学习", "self-supervised", "contrastive learning"],
    "ml-trans": ["迁移学习", "域适应", "持续学习", "domain adaptation", "continual learning", "灾难性遗忘"],
    "ml-meta": ["元学习", "小样本", "meta-learning", "few-shot"],
    "ml-graph": ["图神经网络", "gnn", "graph neural", "图学习"],
    "ml-bayes": ["贝叶斯", "不确定性", "bayesian", "uncertainty", "校准"],
    "ml-causal": ["因果", "因果推断", "因果发现", "causal"],
    "ml-rl": ["强化学习", "rl", "reinforcement learning", "策略梯度", "bandit"],
    "ml-sys": ["分布式训练", "并行训练", "机器学习系统", "训练框架", "mlsys", "分布式"],
    "dm-rec": ["推荐系统", "推荐算法", "recsys", "recommendation", "点击率", "推荐"],
    "dm-ts": ["时序", "时间序列", "异常检测", "time series", "forecasting"],
    "db-sys": ["数据库", "向量数据库", "查询优化", "database", "索引"],
    "web-soc": ["社交网络", "谣言", "舆情", "社会计算", "信息传播", "social media"],
    "sci-protein": ["蛋白质", "蛋白", "基因", "序列", "protein", "基因组"],
    "sci-drug": ["药物", "分子生成", "药物发现", "drug discovery", "分子对接"],
    "sci-mat": ["材料", "化学", "晶体", "materials", "chemistry"],
    "sci-pde": ["偏微分", "流体", "气象", "天气预报", "物理仿真", "神经算子", "气候", "pde"],
    "sci-math": ["定理证明", "形式化证明", "自动证明", "lean", "theorem proving"],
    "sci-quantum": ["量子", "quantum"],
    "tr-robust": ["对抗鲁棒", "对抗攻击", "分布偏移", "鲁棒性", "adversarial robustness", "ood"],
    "tr-fair": ["公平", "偏见", "伦理", "fairness", "bias"],
    "tr-priv": ["隐私", "差分隐私", "隐私保护", "privacy", "联邦学习", "遗忘"],
    "tr-xai": ["可解释", "可解释性", "归因", "机制可解释", "interpretability", "explainable"],
    "tr-sec": ["攻防", "越狱", "提示注入", "红队", "安全漏洞", "水印", "投毒", "后门", "prompt injection", "jailbreak"],
    "gx-render": ["渲染", "材质", "光线追踪", "rendering", "可微渲染"],
    "gx-sim": ["几何处理", "物理动画", "网格", "形变", "simulation", "mesh processing"],
    "gx-mm": ["多媒体", "多媒体内容", "multimedia"],
    "hci-int": ["人机交互", "可视化", "hci", "交互设计", "visualization"],
    "hci-cog": ["脑科学", "脑机接口", "认知", "神经解码", "brain-computer", "eeg", "fmri"],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(INDEX_DIR))
    ap.add_argument("--no-blogs-vec", action="store_true", help="Skip blog dense vectors (lexical/tags still included)")
    args = ap.parse_args()

    t0 = time.time()
    rec = load_all_records()
    n_papers = rec["n_papers"]
    n_docs = len(rec["pids"])
    print(f"[idx] docs total={n_docs} papers={n_papers} blogs={n_docs - n_papers}", flush=True)

    if args.no_blogs_vec:
        blog_emb = None
    else:
        blog_emb = encode_blogs_and_tag(rec)
        rec["blogs"] = json.loads((ROOT / "data" / "blogs.json").read_text("utf-8"))["blogs"]

    paper_mmap = np.load(EMB_CACHE, mmap_mode="r")
    mu, W, explained = fit_pca(paper_mmap, blog_emb, n_papers)

    paper_q = project_int8(paper_mmap, mu, W)
    if blog_emb is not None:
        blog_q = project_int8(blog_emb, mu, W)
        full_q = np.concatenate([paper_q, blog_q], axis=0)
    else:
        # Zero vectors for blogs without dense vectors: vector search filter skips kind>0 when needed;
        # better: keep zero vector (norm 0 -> dot 0 for all queries -> never ranked in vector channel).
        full_q = np.concatenate([paper_q, np.zeros((n_docs - n_papers, DIMS), dtype=np.int8)], axis=0)

    # Recall check: 128d int8 vs 1024d fp32 on a 20,000-doc subset for 400 sampled queries.
    rng = np.random.default_rng(7)
    pool = rng.choice(n_papers, size=20000, replace=False)
    qidx = rng.choice(n_papers, size=400, replace=False)
    ref = np.asarray(paper_mmap[pool], dtype=np.float32)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True) + 1e-12
    qv_full = paper_mmap[qidx].astype(np.float32)
    qv_full /= np.linalg.norm(qv_full, axis=1, keepdims=True) + 1e-12
    ref_sim = qv_full @ ref.T
    ref_top = np.argpartition(-ref_sim, 50, axis=1)[:, :50]

    vq = (full_q[qidx].astype(np.float32) / QSCALE)
    vsim = vq @ (full_q[pool].astype(np.float32) / QSCALE).T
    q_top = np.argpartition(-vsim, 50, axis=1)[:, :50]
    recalls = [len(set(r) & set(s)) / 50.0 for r, s in zip(ref_top, q_top)]
    recall50 = float(np.mean(recalls))
    print(f"[pca] 128d int8 vs 1024d recall@50 (20k pool) = {recall50:.4f}", flush=True)

    # Topic tags from cache/topic_map.json keyed by strict_title_key.
    from .sources_arxiv_map import strict_title_key
    topic_map = json.loads((ROOT / "cache" / "topic_map.json").read_text("utf-8")).get("map") or {}
    leaf_idx_map = {l["id"]: i for i, l in enumerate(LEAVES)}
    doc_tags = np.full((n_docs, 4), 255, dtype=np.uint8)
    tagged_count = 0
    for i, t in enumerate(rec["titles"]):
        if i < n_papers:
            f = (topic_map.get(strict_title_key(t)) or {}).get("f")
        else:
            b = rec["blogs"][i - n_papers]
            f = b.get("f")
        if f:
            tagged_count += 1
            clean = []
            for x in f:
                if x in leaf_idx_map and leaf_idx_map[x] not in clean:
                    clean.append(leaf_idx_map[x])
                if len(clean) == 4:
                    break
            for k, li in enumerate(clean):
                doc_tags[i, k] = li

    out_dir = Path(args.out)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    leaf_en_names = [l["en"] for l in LEAVES]
    lex_bytes, dl_u8, lex_info = build_bm25_exact(rec, doc_tags, leaf_en_names)
    meta_bytes = write_meta(rec, dl_u8)
    tags_bytes = doc_tags.tobytes()
    lex_raw, lex_gz = write_gz(out_dir / "lex-0.bin.gz", lex_bytes)
    meta_raw, meta_gz = write_gz(out_dir / "meta.bin.gz", meta_bytes)
    tags_raw, tags_gz = write_gz(out_dir / "tags.bin.gz", tags_bytes)

    # Vector parts: chunks of 30,000 docs (~3.84MB uncompressed int8).
    vec_parts = []
    chunk = 30000
    for pi, s in enumerate(range(0, n_docs, chunk)):
        e = min(n_docs, s + chunk)
        hdr = struct.pack("<4sIII", b"VEC1", s, e - s, DIMS)
        vb = hdr + full_q[s:e].tobytes()
        raw, gz = write_gz(out_dir / f"vec-{pi}.bin.gz", vb)
        vec_parts.append({"file": f"vec-{pi}.bin.gz", "start": s, "count": e - s, "rawBytes": raw, "gzBytes": gz})

    cjson, cbin, _ = build_concepts(rec, mu, W)
    (out_dir / "concepts.json").write_bytes(cjson)
    c_raw, c_gz = write_gz(out_dir / "cvec-0.bin.gz", cbin)

    coarse_bytes, centroids, _ = fit_clusters(full_q)
    coarse_raw, coarse_gz = write_gz(out_dir / "coarse.bin.gz", coarse_bytes)

    # Context metadata per venue-year shard for Worker /ask grounding (fetched on demand).
    ctx_dir = out_dir / "ctx"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    n_shards = len(rec["shards"])
    ctx_rows: dict[int, list] = {i: [] for i in range(n_shards)}
    for i in range(n_papers):
        si = int(rec["sidx"][i])
        ctx_rows[si].append([rec["titles"][i], int(rec["year"][i]), (rec["abstracts"][i] or "")[:180].replace("\n", " "), rec["pids"][i], rec["axs"][i] or None, None])
    for bi, b in enumerate(rec["blogs"]):
        i = n_papers + bi
        ctx_rows[n_shards - 1].append([b.get("t") or "", int(rec["year"][i]), (b.get("ab") or "")[:180].replace("\n", " "), rec["pids"][i], rec["axs"][i] or None, rec["urls"][i] or None, b.get("lab") or b.get("src") or ""])
    for si, rows_list in ctx_rows.items():
        (ctx_dir / f"{si}.json").write_text(json.dumps(rows_list, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    w_bytes = struct.pack("<4sIII", b"PCAW", 1, DIMS, 1024) + mu.astype("<f4").tobytes() + W.astype("<f4").tobytes()
    (out_dir / "pcaw.bin").write_bytes(w_bytes)

    # zh2en mapping from concept pairs (only clean alphabetic en values).
    zh2en = {zh: en for zh, en in CONCEPT_PAIRS if re.search(r"[a-zA-Z]", en) and len(en) <= 64}
    leaf_aliases: dict[str, list[str]] = {}
    for li, l in enumerate(LEAVES):
        al = {l["zh"], l["en"].lower(), l["id"]}
        al.update(LEAF_EXTRA_ALIASES.get(l["id"], []))
        # Also strip parenthetical suffixes like "评测与基准 Bench" -> "评测与基准"
        al.add(re.split(r"[\s（(]", l["zh"])[0])
        leaf_aliases[str(li)] = sorted(a for a in al if a and len(a) >= 2)

    group_leaf_indices = []
    for g in GROUPS:
        group_leaf_indices.append([i for i, l in enumerate(LEAVES) if l["g"] == g["id"]])

    manifest = {
        "v": 1,
        "builtAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "count": n_docs,
        "paperCount": n_papers,
        "blogCount": n_docs - n_papers,
        "taggedDocCount": int(tagged_count),
        "dims": DIMS,
        "qscale": QSCALE,
        "explainedVariance": round(explained, 4),
        "recall50Vs1024d": round(recall50, 4),
        "shards": rec["shards"],
        "venues": rec["venues"],
        "groups": [{"id": g["id"], "zh": g["zh"], "en": g["en"]} for g in GROUPS],
        "leaves": [{"id": l["id"], "g": l["g"], "zh": l["zh"], "en": l["en"]} for l in LEAVES],
        "leafGroupIdx": [next(gi for gi, g in enumerate(GROUPS) if g["id"] == l["g"]) for l in LEAVES],
        "groupLeaves": group_leaf_indices,
        "leafAliases": leaf_aliases,
        "zh2en": zh2en,
        "files": {
            "lex": [{"file": "lex-0.bin.gz", "rawBytes": lex_raw, "gzBytes": lex_gz}],
            "meta": {"file": "meta.bin.gz", "rawBytes": meta_raw, "gzBytes": meta_gz},
            "tags": {"file": "tags.bin.gz", "rawBytes": tags_raw, "gzBytes": tags_gz},
            "vec": vec_parts,
            "concepts": {"file": "concepts.json", "bytes": len(cjson)},
            "cvec": [{"file": "cvec-0.bin.gz", "rawBytes": c_raw, "gzBytes": c_gz}],
            "coarse": {"file": "coarse.bin.gz", "rawBytes": coarse_raw, "gzBytes": coarse_gz},
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    total_gz = sum(f.stat().st_size for f in out_dir.glob("*.gz"))
    print(f"[idx] done in {time.time()-t0:.0f}s files={len(list(out_dir.iterdir()))} totalGzMB={total_gz/1e6:.2f} maxGzMB={max(f.stat().st_size for f in out_dir.glob('*.gz'))/1e6:.2f}", flush=True)
    print(f"[idx] recall50={recall50:.4f} explainedVar={explained:.4f} lex={lex_info}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
