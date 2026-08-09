"""
Convert a raw training export into a lean bundle suitable for committing to Git
and serving on a memory-constrained host (Render free tier = 512 MB RAM).

Two wins over the raw export:

  * `id_maps.json` is dropped entirely. It only ever held synthetic ids
    ("user_0", "item_0", ...) that the backend can derive, so shipping ~4 MB of
    JSON and ~20 MB of Python strings for it was pure waste.
  * `train_interactions.json` becomes a CSR-style pair of int32 arrays. Same
    data, but it stays as numpy instead of exploding into ~700k boxed Python
    ints (~30 MB of heap for a ~3 MB payload).

Usage:
    python prepare_deploy.py --source path/to/export --dest ../backend/artifacts
    python prepare_deploy.py --source path/to/export --dest ../backend/artifacts --float16
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def human(n: int) -> str:
    return f"{n / 1e6:.2f} MB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True,
                    help="directory holding the raw export from train_and_export.py")
    ap.add_argument("--dest", default=str(Path(__file__).parent.parent / "backend" / "artifacts"))
    ap.add_argument("--float16", action="store_true",
                    help="halve embedding size by storing float16. Scores lose ~3 decimal "
                         "places of precision; top-K ordering is almost always unchanged, "
                         "but it is a lossy step - leave off unless you need the space.")
    args = ap.parse_args()

    src, dest = Path(args.source), Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    for required in ["user_final_embeddings.npy", "item_final_embeddings.npy"]:
        if not (src / required).exists():
            raise SystemExit(f"Missing {required} in {src}")

    user_emb = np.load(src / "user_final_embeddings.npy")
    item_emb = np.load(src / "item_final_embeddings.npy")
    n_users, n_items = user_emb.shape[0], item_emb.shape[0]
    print(f"embeddings: users {user_emb.shape}, items {item_emb.shape}")

    if user_emb.shape[1] != item_emb.shape[1]:
        raise SystemExit(
            f"Embedding dim mismatch: {user_emb.shape} vs {item_emb.shape}"
        )

    dtype = np.float16 if args.float16 else np.float32
    if args.float16:
        # Quantify the damage rather than claiming it's negligible.
        u32, i32 = user_emb.astype(np.float32), item_emb.astype(np.float32)
        probe = min(64, n_users)
        exact = i32 @ u32[:probe].T
        approx = (i32.astype(np.float16) @ u32[:probe].astype(np.float16)).astype(np.float32)
        max_err = float(np.abs(exact - approx).max())
        top20_exact = np.argsort(-exact, axis=0)[:20]
        top20_approx = np.argsort(-approx, axis=0)[:20]
        agree = np.mean([
            len(set(top20_exact[:, c]) & set(top20_approx[:, c])) / 20
            for c in range(probe)
        ])
        print(f"float16: max score error {max_err:.5f}, "
              f"top-20 overlap {agree * 100:.1f}% over {probe} sampled users")

    user_emb = user_emb.astype(dtype)
    item_emb = item_emb.astype(dtype)

    # --- interactions -> CSR ---
    seen_path_json = src / "train_interactions.json"
    if seen_path_json.exists():
        raw = json.loads(seen_path_json.read_text(encoding="utf-8"))
        interactions = {int(k): v for k, v in raw.items()}
    else:
        print("WARNING: no train_interactions.json; recommendations will not "
              "exclude already-seen items")
        interactions = {}

    indptr = np.zeros(n_users + 1, dtype=np.int32)
    flat = []
    for u in range(n_users):
        items = interactions.get(u, ())
        flat.extend(items)
        indptr[u + 1] = len(flat)
    indices = np.asarray(flat, dtype=np.int32) if flat else np.zeros(0, dtype=np.int32)

    if indices.size and indices.max() >= n_items:
        raise SystemExit(
            f"Interaction references item {indices.max()} but only {n_items} items exist"
        )
    print(f"interactions: {indices.size:,} across {n_users:,} users (CSR int32)")

    out_npz = dest / "model.npz"
    np.savez_compressed(
        out_npz,
        user_emb=user_emb,
        item_emb=item_emb,
        seen_indptr=indptr,
        seen_indices=indices,
    )

    metrics = None
    metrics_path = src / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        # The per-epoch history is only useful offline; keep the bundle lean.
        metrics.pop("history", None)

    item_meta_src = src / "item_meta.json"
    has_titles = item_meta_src.exists()
    if has_titles:
        shutil.copy(item_meta_src, dest / "item_meta.json")
        print(f"item_meta.json copied ({human((dest / 'item_meta.json').stat().st_size)})")
    else:
        print("item_meta.json absent -> items will render as 'Item #N'")

    (dest / "meta.json").write_text(json.dumps({
        "n_users": int(n_users),
        "n_items": int(n_items),
        "emb_dim": int(user_emb.shape[1]),
        "dtype": str(dtype.__name__),
        "has_titles": has_titles,
        "metrics": metrics,
    }, indent=2), encoding="utf-8")

    print("\n=== deploy bundle ===")
    total = 0
    for f in sorted(dest.iterdir()):
        if f.is_file() and f.name != "README.md":
            total += f.stat().st_size
            print(f"  {human(f.stat().st_size):>10}  {f.name}")
    print(f"  {human(total):>10}  TOTAL")
    if total > 90e6:
        print("\nWARNING: bundle exceeds 90 MB; consider --float16 or Git LFS")


if __name__ == "__main__":
    main()
