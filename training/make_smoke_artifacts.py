"""
Generate artifacts with the exact shape/schema train_and_export.py produces,
but from the REAL recovered train.txt and random embeddings. Lets us verify the
backend + frontend end to end before spending GPU time on training.

These are NOT a trained model - scores are meaningless. Delete them before
dropping in real artifacts.

Usage:
    python make_smoke_artifacts.py [--dataset amazon-video-games] [--users 300]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
OUT = ROOT / "backend" / "artifacts"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="amazon-video-games")
    ap.add_argument("--users", type=int, default=300,
                    help="subset of users to keep, so the smoke test stays small")
    ap.add_argument("--dim", type=int, default=64)
    args = ap.parse_args()

    train_file = ROOT / "original_data" / args.dataset / "train.txt"
    if not train_file.exists():
        raise SystemExit(f"Missing {train_file}")

    interactions = {}
    for line in train_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        interactions[int(parts[0])] = [int(x) for x in parts[1:]]

    # Keep the busiest users so the dropdown has meaningful history counts.
    kept = dict(sorted(interactions.items(), key=lambda kv: -len(kv[1]))[: args.users])
    n_items = max(max(v) for v in interactions.values()) + 1
    n_users = max(kept) + 1

    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "user_final_embeddings.npy",
            rng.normal(scale=0.1, size=(n_users, args.dim)).astype(np.float32))
    np.save(OUT / "item_final_embeddings.npy",
            rng.normal(scale=0.1, size=(n_items, args.dim)).astype(np.float32))

    (OUT / "train_interactions.json").write_text(
        json.dumps({str(k): v for k, v in kept.items()}), encoding="utf-8")

    (OUT / "id_maps.json").write_text(json.dumps({
        "user_id_to_idx": {f"user_{i}": i for i in range(n_users)},
        "idx_to_user_id": [f"user_{i}" for i in range(n_users)],
        "item_id_to_idx": {f"item_{i}": i for i in range(n_items)},
        "idx_to_item_id": [f"item_{i}" for i in range(n_items)],
    }), encoding="utf-8")

    (OUT / "metrics.json").write_text(json.dumps({
        "dataset": args.dataset,
        "model": "SMOKE TEST - random weights, not a trained model",
        "layers": 7,
        "recdim": args.dim,
        "epochs": 0,
        "topks": [20],
        "best_recall": 0.0,
        "history": [],
    }, indent=2), encoding="utf-8")

    print(f"Smoke artifacts in {OUT}")
    print(f"  users={n_users} (kept {len(kept)} with history), items={n_items}, dim={args.dim}")
    print("  item_meta.json intentionally absent -> exercises the no-titles path")


if __name__ == "__main__":
    main()
