"""
Step 2 of 2: attach real product titles to the recovered index -> parent_asin
mapping, producing backend/artifacts/item_meta.json.

Streams the official Amazon Reviews 2023 Video_Games metadata and keeps only
the 25,612 items our model actually knows about.

Includes an independent correctness check. The item embeddings were originally
built by encoding product titles with MiniLM, so if the mapping is right, items
that sit close together in embedding space must have visibly related titles.
That signal is completely separate from the interaction-count fingerprint used
to derive the mapping, so agreement between the two is strong evidence.

Usage:
    python recover_item_titles.py
"""
import gzip
import json
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "original_data" / "_amazon2023"
MAP_FILE = ROOT / "original_data" / "item_index_to_asin.json"
EMB_FILE = ROOT / "original_data" / "item_embeddings_64.npy"
OUT = ROOT / "backend" / "artifacts" / "item_meta.json"

META_URL = ("https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"
            "raw/meta_categories/meta_Video_Games.jsonl.gz")
META_GZ = CACHE / "meta_Video_Games.jsonl.gz"

MAX_TITLE = 160


def download(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  cached: {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
        return
    print(f"  downloading {url}")
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            print(f"\r    {got/1e6:7.1f} / {total/1e6:.1f} MB" if total
                  else f"\r    {got/1e6:7.1f} MB", end="")
    print(f"\r  saved {dest.name} ({dest.stat().st_size/1e6:.1f} MB)      ")


def main():
    if not MAP_FILE.exists():
        raise SystemExit("Run recover_item_mapping.py first.")
    idx_to_asin = {int(k): v for k, v in json.loads(
        MAP_FILE.read_text(encoding="utf-8")).items()}
    wanted = {a: i for i, a in idx_to_asin.items()}
    print(f"Looking up titles for {len(wanted):,} items\n")

    print("=== 1. Fetch category metadata ===")
    download(META_URL, META_GZ)

    print("\n=== 2. Stream and extract ===")
    found = {}
    scanned = 0
    with gzip.open(META_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            scanned += 1
            if scanned % 20000 == 0:
                print(f"\r    scanned {scanned:,} · matched {len(found):,}", end="")
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            asin = rec.get("parent_asin")
            idx = wanted.get(asin)
            if idx is None:
                continue
            title = (rec.get("title") or "").strip()
            if len(title) > MAX_TITLE:
                title = title[:MAX_TITLE - 1].rstrip() + "…"
            entry = {"asin": asin, "title": title or f"Item #{idx}"}
            store = (rec.get("store") or "").strip()
            if store:
                entry["store"] = store[:60]
            if isinstance(rec.get("average_rating"), (int, float)):
                entry["rating"] = round(float(rec["average_rating"]), 2)
            found[idx] = entry
    print(f"\r    scanned {scanned:,} · matched {len(found):,}          ")

    missing = len(wanted) - len(found)
    print(f"\n  matched {len(found):,}/{len(wanted):,} "
          f"({len(found)/len(wanted)*100:.1f}%), {missing} without metadata")
    for idx in range(len(idx_to_asin)):
        found.setdefault(idx, {"asin": idx_to_asin[idx], "title": f"Item #{idx}"})

    # ---- independent check: embedding neighbours should share a theme ----
    print("\n=== 3. Independent check (embeddings vs titles) ===")
    if EMB_FILE.exists():
        emb = np.load(EMB_FILE).astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1
        unit = emb / norms
        rng = np.random.default_rng(0)
        probes = rng.choice(len(idx_to_asin), 4, replace=False)
        for p in probes:
            sims = unit @ unit[p]
            sims[p] = -np.inf
            top = np.argsort(-sims)[:3]
            print(f"\n  [{p}] {found[p]['title'][:70]}")
            for t in top:
                print(f"     {sims[t]:.3f}  {found[int(t)]['title'][:66]}")
        print("\n  ^ these titles were never used to build the mapping. If each"
              "\n    group shares an obvious theme, the mapping is correct.")
    else:
        print("  (item_embeddings_64.npy absent, skipping)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({str(k): v for k, v in sorted(found.items())},
                              ensure_ascii=False), encoding="utf-8")
    print(f"\n=== 4. Wrote {OUT} ({OUT.stat().st_size/1e6:.2f} MB) ===")


if __name__ == "__main__":
    main()
