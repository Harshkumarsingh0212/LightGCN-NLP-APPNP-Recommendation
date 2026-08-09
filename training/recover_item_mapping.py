"""
Recover the item index -> parent_asin mapping for amazon-video-games.

The dataset shipped to the model is index-only, but its shape is an exact match
for the official Amazon Reviews 2023 5-core benchmark (94,762 users / 25,612
items / 814,586 interactions). That benchmark file still carries the real
`parent_asin`, so the mapping can be rebuilt.

The index *ordering* used when the dataset was originally built is unknown, so
this tries several plausible conventions and checks each one against a signal
that cannot match by chance: the per-item interaction count. train.txt fixes an
exact degree for all 25,612 indices. A candidate ordering is accepted only if
every single degree matches.

Step 1 of 2 - run recover_item_titles.py afterwards to attach titles.

Usage:
    python recover_item_mapping.py
"""
import gzip
import json
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
DATA = ROOT / "original_data" / "amazon-video-games"
CACHE = ROOT / "original_data" / "_amazon2023"
CACHE.mkdir(parents=True, exist_ok=True)

RATINGS_URL = ("https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"
               "benchmark/5core/rating_only/Video_Games.csv.gz")
RATINGS_GZ = CACHE / "Video_Games.rating_only.csv.gz"

EXPECTED_USERS, EXPECTED_ITEMS, EXPECTED_INTERACTIONS = 94762, 25612, 814586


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
            if total:
                print(f"\r    {got/1e6:7.1f} / {total/1e6:.1f} MB", end="")
    print(f"\r  saved {dest.name} ({dest.stat().st_size/1e6:.1f} MB)      ")


def load_ours():
    """Per-index item degree from the dataset actually used for training."""
    deg = np.zeros(EXPECTED_ITEMS, dtype=np.int64)
    user_items = {}
    for name in ("train.txt", "test.txt"):
        for line in (DATA / name).read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 2:
                continue
            u = int(p[0])
            items = [int(x) for x in p[1:]]
            user_items.setdefault(u, []).extend(items)
            for i in items:
                deg[i] += 1
    return deg, user_items


def load_benchmark():
    rows = []
    with gzip.open(RATINGS_GZ, "rt", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        idx_u, idx_i = header.index("user_id"), header.index("parent_asin")
        idx_t = header.index("timestamp") if "timestamp" in header else None
        for line in f:
            p = line.rstrip("\n").split(",")
            rows.append((p[idx_u], p[idx_i], int(p[idx_t]) if idx_t is not None else 0))
    return rows


def main():
    print("=== 1. Fetch official 5-core benchmark ===")
    download(RATINGS_URL, RATINGS_GZ)

    print("\n=== 2. Load ===")
    ours_deg, _ = load_ours()
    rows = load_benchmark()
    users = {r[0] for r in rows}
    asins = {r[1] for r in rows}
    print(f"  ours      : {EXPECTED_ITEMS} items, {ours_deg.sum():,} interactions")
    print(f"  benchmark : {len(asins)} items, {len(users)} users, {len(rows):,} interactions")

    if len(rows) != EXPECTED_INTERACTIONS or len(asins) != EXPECTED_ITEMS:
        raise SystemExit(
            "Benchmark file does not match the training dataset shape. "
            "The dataset was probably built differently; cannot recover mapping."
        )
    print("  shape matches exactly")

    bench_deg = Counter(r[1] for r in rows)

    print("\n=== 3. Test index orderings against the degree fingerprint ===")
    first_seen = {}
    for _, a, _ in rows:
        if a not in first_seen:
            first_seen[a] = len(first_seen)

    candidates = {
        "sorted_asin": sorted(asins),
        "first_appearance": sorted(first_seen, key=first_seen.get),
        "sorted_by_degree_desc": sorted(asins, key=lambda a: (-bench_deg[a], a)),
        "sorted_by_degree_asc": sorted(asins, key=lambda a: (bench_deg[a], a)),
    }

    winner = None
    for name, order in candidates.items():
        cand = np.array([bench_deg[a] for a in order], dtype=np.int64)
        exact = int((cand == ours_deg).sum())
        print(f"  {name:24s} {exact:6d}/{EXPECTED_ITEMS} indices match "
              f"({exact/EXPECTED_ITEMS*100:5.1f}%)")
        if exact == EXPECTED_ITEMS:
            winner = (name, order)

    if not winner:
        # Degrees are a multiset invariant: if the sorted degree histograms agree
        # the data is right and only the ordering convention is wrong.
        if sorted(bench_deg.values()) == sorted(ours_deg.tolist()):
            print("\n  Degree multisets are IDENTICAL, so the underlying data is the"
                  "\n  same file - only the index ordering convention differs.")
        raise SystemExit(
            "\nNo candidate ordering reproduced the degree fingerprint exactly.\n"
            "Recovering this needs the original preprocessing code (a Colab\n"
            "notebook). Not guessing - a wrong mapping would silently mislabel\n"
            "every product."
        )

    name, order = winner
    print(f"\n  MATCH: '{name}' reproduces all {EXPECTED_ITEMS} degrees")

    out = ROOT / "original_data" / "item_index_to_asin.json"
    out.write_text(json.dumps({str(i): a for i, a in enumerate(order)}), encoding="utf-8")
    print(f"\n=== 4. Wrote {out.name} ({out.stat().st_size/1e6:.2f} MB) ===")
    print("Next: python recover_item_titles.py")


if __name__ == "__main__":
    main()
