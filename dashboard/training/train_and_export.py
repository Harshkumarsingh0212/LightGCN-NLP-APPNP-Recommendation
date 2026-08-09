"""
Step 2: train LightGCN + NLP + APPNP and export dashboard artifacts.

This is the author's original Kaggle driver (notebook80a370d504 cell 41 /
notebookef70dad236 cell 15) with two additions:

  1. torch.save() of the best checkpoint. The Kaggle version had this; the copy
     committed to GitHub had it stripped, leaving only a misleading
     print("[SAVED]") - so the GitHub script could never have produced a model.
  2. An export step that reloads the best checkpoint, runs the APPNP-patched
     computer() once, and writes the final propagated embeddings plus the
     lookup files the dashboard backend needs.

Copy this file into the LightGCN-PyTorch root (next to the code/ folder) and
run it from there, so world.py picks up the CLI args:

    cd /kaggle/working/LightGCN-PyTorch
    python train_and_export.py --dataset="amazon-video-games" --model="lgn" \
        --layer=7 --epochs=80 --topks="[20]" --recdim=64 --tensorboard=0 \
        --bpr_batch=4096 --multicore=1

Artifacts land in <repo>/export/. Download that folder and drop its contents
into backend/artifacts/ locally.
"""
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
CODE_DIR = REPO_ROOT / "code"
EXPORT_DIR = REPO_ROOT / "export"

os.chdir(CODE_DIR)
sys.path.insert(0, str(CODE_DIR))

import world  # noqa: E402  (must come after sys.path/chdir setup)

world.tensorboard = False

import numpy as np  # noqa: E402
import torch  # noqa: E402

user_emb_path = REPO_ROOT / "user_embeddings_64_scaled.npy"
item_emb_path = REPO_ROOT / "item_embeddings_64_scaled.npy"
if not user_emb_path.exists() or not item_emb_path.exists():
    raise SystemExit(
        f"Missing scaled embeddings in {REPO_ROOT}. Run setup_environment.py first."
    )

user_emb = np.load(user_emb_path).astype(np.float32)
item_emb = np.load(item_emb_path).astype(np.float32)

world.config["user_emb"] = user_emb
world.config["item_emb"] = item_emb
world.config["pretrain"] = 1

print(f"User emb: {user_emb.shape}, std: {user_emb.std():.4f}")
print(f"Item emb: {item_emb.shape}, std: {item_emb.std():.4f}")
print("Pretrain:", world.config["pretrain"])

import register  # noqa: E402
import Procedure  # noqa: E402
import utils  # noqa: E402

dataset = register.dataset

# Guard against a silent mismatch: LightGCN would happily train on the wrong
# graph if the embedding row counts disagreed with the dataset.
if user_emb.shape[0] != dataset.n_users or item_emb.shape[0] != dataset.m_items:
    raise SystemExit(
        f"Embedding/dataset mismatch: embeddings are "
        f"({user_emb.shape[0]} users, {item_emb.shape[0]} items) but dataset has "
        f"({dataset.n_users} users, {dataset.m_items} items). "
        f"Wrong --dataset, or wrong embeddings downloaded."
    )

Recmodel = register.MODELS[world.model_name](world.config, dataset)
Recmodel = Recmodel.to(world.device)
bpr = utils.BPRLoss(Recmodel, world.config)

CKPT = CODE_DIR / "checkpoints" / (
    f"lgn-nlp-appnp-{world.dataset}-{world.config['lightGCN_n_layers']}"
    f"-{world.config['latent_dim_rec']}.pth.tar"
)
CKPT.parent.mkdir(parents=True, exist_ok=True)

best_recall = 0.0
history = []

for epoch in range(world.TRAIN_epochs):
    output_info = Procedure.BPR_train_original(
        dataset, Recmodel, bpr, epoch, neg_k=1, w=None
    )
    print(f"EPOCH[{epoch + 1}/{world.TRAIN_epochs}] {output_info}")

    if (epoch + 1) % 10 == 0:
        results = Procedure.Test(
            dataset, Recmodel, epoch, w=None, multicore=world.config["multicore"]
        )
        print(f"[TEST] {results}")
        history.append({
            "epoch": epoch + 1,
            "recall": [float(x) for x in results["recall"]],
            "ndcg": [float(x) for x in results["ndcg"]],
            "precision": [float(x) for x in results["precision"]],
        })
        if results["recall"][0] > best_recall:
            best_recall = float(results["recall"][0])
            torch.save(Recmodel.state_dict(), CKPT)
            print(f"[SAVED] Best recall: {best_recall:.4f} -> {CKPT}")

print(f"\nFinal best Recall@{world.topks[0]}: {best_recall:.4f}")

# ---------------------------------------------------------------- export ----
print("\n=== Exporting dashboard artifacts ===")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

if CKPT.exists():
    Recmodel.load_state_dict(torch.load(CKPT, map_location=world.device))
    print(f"Reloaded best checkpoint ({best_recall:.4f}) for export")
else:
    print("WARNING: no checkpoint was saved (did evaluation ever run?); "
          "exporting final-epoch weights instead")

Recmodel.eval()
with torch.no_grad():
    final_users, final_items = Recmodel.computer()

np.save(EXPORT_DIR / "user_final_embeddings.npy", final_users.cpu().numpy())
np.save(EXPORT_DIR / "item_final_embeddings.npy", final_items.cpu().numpy())
print(f"  user_final_embeddings.npy {tuple(final_users.shape)}")
print(f"  item_final_embeddings.npy {tuple(final_items.shape)}")

train_file = REPO_ROOT / "data" / world.dataset / "train.txt"
train_interactions = {}
for line in train_file.read_text(encoding="utf-8").splitlines():
    parts = line.split()
    if len(parts) < 2:
        continue
    train_interactions[int(parts[0])] = [int(x) for x in parts[1:]]
(EXPORT_DIR / "train_interactions.json").write_text(
    json.dumps(train_interactions), encoding="utf-8"
)
print(f"  train_interactions.json ({len(train_interactions)} users)")

# The datasets are index-only - no ASINs or titles exist anywhere in them - so
# these maps are synthetic placeholders. If the original ASIN/title mapping is
# ever recovered, drop a real item_meta.json into backend/artifacts/ and the
# dashboard will pick up product names with no code change.
n_users, n_items = dataset.n_users, dataset.m_items
(EXPORT_DIR / "id_maps.json").write_text(json.dumps({
    "user_id_to_idx": {f"user_{i}": i for i in range(n_users)},
    "idx_to_user_id": [f"user_{i}" for i in range(n_users)],
    "item_id_to_idx": {f"item_{i}": i for i in range(n_items)},
    "idx_to_item_id": [f"item_{i}" for i in range(n_items)],
}), encoding="utf-8")
print(f"  id_maps.json ({n_users} users, {n_items} items - synthetic ids)")

(EXPORT_DIR / "metrics.json").write_text(json.dumps({
    "dataset": world.dataset,
    "model": "LightGCN + NLP + APPNP",
    "layers": world.config["lightGCN_n_layers"],
    "recdim": world.config["latent_dim_rec"],
    "epochs": world.TRAIN_epochs,
    "topks": world.topks,
    "best_recall": best_recall,
    "history": history,
}, indent=2), encoding="utf-8")
print(f"  metrics.json (best_recall={best_recall:.4f})")

print(f"\nDone. Download {EXPORT_DIR} and copy its contents into backend/artifacts/")
