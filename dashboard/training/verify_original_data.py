"""Sanity-check the artifacts recovered from Google Drive against the numbers
reported in the source repo's README."""
from pathlib import Path

import numpy as np

D = Path(__file__).parent.parent / "original_data"

EXPECTED = {
    "amazon-video-games": {"users": 94762, "items": 25612, "interactions": 814586},
    "amazon-software": {"users": 146396, "items": 17591, "interactions": 1130444},
}


def stats(path):
    users = 0
    items = set()
    interactions = 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        users += 1
        ids = list(map(int, parts[1:]))
        items.update(ids)
        interactions += len(ids)
    return users, items, interactions


for ds, exp in EXPECTED.items():
    tr, te = D / ds / "train.txt", D / ds / "test.txt"
    if not tr.exists():
        print(f"{ds}: MISSING")
        continue
    tru, tri, trn = stats(tr)
    teu, tei, ten = stats(te)
    all_items = tri | tei
    total = trn + ten
    max_u = max(tru, teu)
    print(f"\n=== {ds} ===")
    print(f"  train: {tru} users, {trn} interactions")
    print(f"  test : {teu} users, {ten} interactions")
    print(f"  total interactions: {total:,}  expected {exp['interactions']:,}  "
          f"match={total == exp['interactions']}")
    print(f"  distinct items: {len(all_items):,}  max_item_id: {max(all_items)}  "
          f"expected {exp['items']:,}")
    print(f"  users seen: {max_u:,}  expected {exp['users']:,}")

print("\n=== NLP embeddings ===")
for name in ["user_embeddings_64.npy", "item_embeddings_64.npy"]:
    p = D / name
    if p.exists():
        a = np.load(p)
        print(f"  {name}: shape={a.shape} dtype={a.dtype} "
              f"min={a.min():.4f} max={a.max():.4f} mean={a.mean():.4f} "
              f"std={a.std():.4f} norm_mean={np.linalg.norm(a, axis=1).mean():.4f}")
    else:
        print(f"  {name}: MISSING")
