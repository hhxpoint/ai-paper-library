"""Backfill missing paper abstracts in .abs.json sidecars from the public arXiv metadata snapshot.

Uses hf-mirror.com direct downloads of Parquet files (only id and abstract columns are
decoded). Never overwrites an existing non-empty abstract. Safe to re-run.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
SHARDS = ROOT / "data" / "shards"
BASE = "https://hf-mirror.com/datasets/librarian-bots/arxiv-metadata-snapshot/resolve/main/data"
FILES = [f"train-{i:05d}-of-00011.parquet" for i in range(11)]
WS_RE = re.compile(r"\s+")


def clean_abs(text: str) -> str:
    s = WS_RE.sub(" ", (text or "").replace("$", "")).strip()
    return s[:1800]


def missing_targets(shards_dir: Path = SHARDS) -> tuple[set[str], dict[Path, dict]]:
    targets: set[str] = set()
    ax_by_abs: dict[Path, dict] = {}
    for fp in sorted(shards_dir.glob("*/*.json")):
        if fp.name.endswith(".abs.json"):
            continue
        side_path = fp.with_name(fp.stem + ".abs.json")
        side = json.loads(side_path.read_text(encoding="utf-8")) if side_path.exists() else {}
        ax_by_abs[side_path] = side
        ax_by_id = {p["i"]: (p.get("ax") or "").lower() for p in json.loads(fp.read_text(encoding="utf-8"))["papers"]}
        for pid, entry in side.items():
            ax = ax_by_id.get(pid, "")
            if ax and not (entry.get("ab") or "").strip():
                targets.add(ax)
    return targets, ax_by_abs


def download_one(idx_name: tuple[int, str], dl_dir: Path) -> Path:
    i, name = idx_name
    url = f"{BASE}/{name}"
    out = dl_dir / name
    if out.exists() and out.stat().st_size > 50_000_000:
        try:
            pq.ParquetFile(out)
            return out
        except Exception:
            out.unlink(missing_ok=True)
    tmp = dl_dir / (name + ".part")
    s = requests.Session()
    s.trust_env = False
    for att in range(6):
        pos = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        try:
            with s.get(url, stream=True, timeout=(30, 60), headers=headers) as r:
                if r.status_code == 416 and pos > 0:
                    tmp.replace(out)
                    return out
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"status {r.status_code}")
                mode = "ab" if (pos and r.status_code == 206) else "wb"
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            tmp.replace(out)
            pq.ParquetFile(out)
            print(f"[parquet] {i} {name} ok bytes={out.stat().st_size}", flush=True)
            return out
        except Exception as e:
            print(f"[parquet] {i} try {att} err {type(e).__name__} {str(e)[:120]}", flush=True)
            time.sleep(5 * (att + 1))
    raise RuntimeError(f"failed to download {name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-dir", default="D:/tmp/arxiv-parquet")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    dl_dir = Path(args.download_dir)
    dl_dir.mkdir(parents=True, exist_ok=True)

    targets, ax_by_abs = missing_targets()
    print(f"[fill-abs] missing-with-arxiv targets={len(targets)}", flush=True)

    paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for p in ex.map(lambda t: download_one(t, dl_dir), list(enumerate(FILES))):
            paths.append(p)

    found: dict[str, str] = {}
    for i, p in enumerate(paths):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=25000, columns=["id", "abstract"]):
            ids = batch.column("id").to_pylist()
            abs_list = batch.column("abstract").to_pylist()
            for raw_id, ab in zip(ids, abs_list):
                if not raw_id or not ab:
                    continue
                bid = raw_id.split("v")[0].lower()
                if bid in targets and bid not in found:
                    found[bid] = clean_abs(ab)
        print(f"[fill-abs] scanned {i+1}/{len(paths)} found={len(found)}/{len(targets)}", flush=True)
        if len(found) == len(targets):
            break

    filled = 0
    for side_path, side in ax_by_abs.items():
        # map paper id -> abstract via shard order
        shard_path = side_path.with_name(side_path.name.replace(".abs.json", ".json"))
        changed = False
        if side_path.exists():
            pass
        # Rebuild lookup from shard file to side entries that lack ab
        papers = json.loads(shard_path.read_text(encoding="utf-8"))["papers"]
        for p in papers:
            ax = (p.get("ax") or "").lower()
            pid = p["i"]
            if ax and ax in found and not ((side.get(pid) or {}).get("ab") or "").strip():
                side.setdefault(pid, {})["ab"] = found[ax]
                changed = True
                filled += 1
        if changed:
            side_path.parent.mkdir(parents=True, exist_ok=True)
            side_path.write_text(json.dumps(side, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[fill-abs] DONE filled={filled}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
