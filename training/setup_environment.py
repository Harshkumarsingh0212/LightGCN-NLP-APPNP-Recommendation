"""
Step 1: reproduce the original training environment.

Clones upstream LightGCN-PyTorch, registers the custom Amazon dataset,
applies the APPNP patch to model.py, downloads the real datasets and NLP
embeddings from Google Drive, and derives the *_scaled embeddings.

Every patch and Drive ID here was recovered verbatim from the author's Kaggle
notebooks (see ../original_notebooks/_dumps/). Nothing is invented.

Usage:
    python setup_environment.py --dataset amazon-video-games --root /kaggle/working
    python setup_environment.py --dataset amazon-software     --root /kaggle/working
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

DRIVE_IDS = {
    "amazon-video-games": {
        "train.txt": "1XMh3rIMpOo87b2ADvtJrxaG5ec0D3aVW",
        "test.txt": "1NMV0HgrLmy-NqHxQWGQfVn7G7XBbYYUr",
        "s_pre_adj_mat.npz": "1AY0rBOHd1a1Y-PtV-VGc_SKAmKGTkNeI",
        "user_emb": "1oIaXCOz7pJ30-CIdEGDURZAQJ1JQ3_56",
        "item_emb": "1sve4s3544LO5SjQEzGGTwvmN8UtTLj76",
        "shape": (94762, 25612),
        "train_interactions": 719824,
    },
    "amazon-software": {
        "train.txt": "1H8X9_UxBkOme2tt7LLj-zdeiqPkK3HvD",
        "test.txt": "1jGBvhaS6cxwBcm9kBDykYzEqnrMV0p7I",
        "s_pre_adj_mat.npz": "1Cq5RpX3lcrtAs1-k2rTA9T7g7r2d66Q2",
        "user_emb": "1N3pPwpkHS8WtoqV0ZadLMEn4j4n1ZxEX",
        "item_emb": "1oDYBI7U125jcEeXi4VDnkzwXFaTL_NkD",
        "shape": (146396, 17591),
        "train_interactions": 1130444,
    },
}

# Recovered verbatim from notebook80a370d504 cell 39 / notebookef70dad236 cell 1.
APPNP_COMPUTER = '''    def computer(self):
        """
        propagate methods for lightGCN with APPNP
        APPNP formula: h^(k) = (1-alpha) * A * h^(k-1) + alpha * h^(0)
        alpha = teleportation factor (keeps node close to original embedding)
        """
        users_emb = self.embedding_user.weight
        items_emb = self.embedding_item.weight
        all_emb = torch.cat([users_emb, items_emb])
        original_emb = all_emb  # save original embedding (h^0)
        alpha = 0.1  # teleportation factor

        embs = [all_emb]
        if self.config['dropout']:
            if self.training:
                print("droping")
                g_droped = self.__dropout(self.keep_prob)
            else:
                g_droped = self.Graph
        else:
            g_droped = self.Graph

        for layer in range(self.n_layers):
            if self.A_split:
                temp_emb = []
                for f in range(len(g_droped)):
                    temp_emb.append(torch.sparse.mm(g_droped[f], all_emb))
                side_emb = torch.cat(temp_emb, dim=0)
                all_emb = (1 - alpha) * side_emb + alpha * original_emb
            else:
                all_emb = (1 - alpha) * torch.sparse.mm(g_droped, all_emb) + alpha * original_emb
            embs.append(all_emb)
        embs = torch.stack(embs, dim=1)
        light_out = torch.mean(embs, dim=1)
        users, items = torch.split(light_out, [self.num_users, self.num_items])
        return users, items'''


def run(cmd, **kw):
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, **kw)


def patch_file(path: Path, old: str, new: str, label: str):
    content = path.read_text(encoding="utf-8")
    if new in content:
        print(f"  {label}: already applied")
        return
    if old not in content:
        raise SystemExit(
            f"  {label}: FAILED - anchor text not found in {path}.\n"
            f"  Upstream LightGCN-PyTorch may have changed. Anchor was:\n{old}"
        )
    path.write_text(content.replace(old, new), encoding="utf-8")
    print(f"  {label}: OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DRIVE_IDS))
    ap.add_argument("--root", default="/kaggle/working",
                    help="directory to clone LightGCN-PyTorch into")
    args = ap.parse_args()

    cfg = DRIVE_IDS[args.dataset]
    root = Path(args.root)
    repo = root / "LightGCN-PyTorch"

    if not repo.exists():
        run(["git", "clone", "https://github.com/gusye1234/LightGCN-PyTorch.git", str(repo)])
    else:
        print(f"{repo} already exists, skipping clone")

    run([sys.executable, "-m", "pip", "install", "-q", "tensorboardX", "gdown"])

    print("\n=== Registering dataset ===")
    patch_file(
        repo / "code" / "world.py",
        "all_dataset = ['lastfm', 'gowalla', 'yelp2018', 'amazon-book']",
        f"all_dataset = ['lastfm', 'gowalla', 'yelp2018', 'amazon-book', '{args.dataset}']",
        "world.py all_dataset",
    )
    patch_file(
        repo / "code" / "register.py",
        "if world.dataset in ['gowalla', 'yelp2018', 'amazon-book']:",
        f"if world.dataset in ['gowalla', 'yelp2018', 'amazon-book', '{args.dataset}']:",
        "register.py dataset branch",
    )
    # The author's fix: upstream evaluates on epoch 0 instead of every 10th completed epoch.
    patch_file(
        repo / "code" / "main.py",
        "if epoch %10 == 0:",
        "if (epoch + 1) % 10 == 0:",
        "main.py eval trigger",
    )

    print("\n=== Applying APPNP patch to model.py ===")
    model_py = repo / "code" / "model.py"
    content = model_py.read_text(encoding="utf-8")
    if "APPNP formula" in content:
        print("  APPNP: already applied")
    else:
        pattern = r"    def computer\(self\):.*?return users, items"
        if not re.search(pattern, content, re.DOTALL):
            raise SystemExit("  APPNP: FAILED - could not locate computer() in model.py")
        content = re.sub(pattern, APPNP_COMPUTER, content, count=1, flags=re.DOTALL)
        model_py.write_text(content, encoding="utf-8")
        print("  APPNP: OK")

    print("\n=== Downloading dataset + NLP embeddings from Drive ===")
    import gdown
    import numpy as np

    data_dir = repo / "data" / args.dataset
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["train.txt", "test.txt", "s_pre_adj_mat.npz"]:
        dest = data_dir / fname
        if dest.exists():
            print(f"  {fname}: already present")
            continue
        gdown.download(id=cfg[fname], output=str(dest), quiet=False)

    for key, fname in [("user_emb", "user_embeddings_64.npy"),
                       ("item_emb", "item_embeddings_64.npy")]:
        dest = repo / fname
        if dest.exists():
            print(f"  {fname}: already present")
            continue
        gdown.download(id=cfg[key], output=str(dest), quiet=False)

    print("\n=== Deriving *_scaled embeddings (emb * 0.1/std) ===")
    # Matches notebookef70dad236 cell 14: rescale to LightGCN's nn.init.normal_(std=0.1).
    for src, dst in [("user_embeddings_64.npy", "user_embeddings_64_scaled.npy"),
                     ("item_embeddings_64.npy", "item_embeddings_64_scaled.npy")]:
        emb = np.load(repo / src)
        scaled = (emb * (0.1 / emb.std())).astype(np.float32)
        np.save(repo / dst, scaled)
        print(f"  {src} std={emb.std():.6f} -> {dst} std={scaled.std():.6f}")

    print("\n=== VERIFICATION ===")
    n_users, n_items = cfg["shape"]
    ue = np.load(repo / "user_embeddings_64_scaled.npy")
    ie = np.load(repo / "item_embeddings_64_scaled.npy")
    print(f"  user emb {ue.shape} expected ({n_users}, 64) match={ue.shape == (n_users, 64)}")
    print(f"  item emb {ie.shape} expected ({n_items}, 64) match={ie.shape == (n_items, 64)}")

    total = sum(len(l.split()) - 1
                for l in (data_dir / "train.txt").read_text(encoding="utf-8").splitlines()
                if l.strip())
    exp = cfg["train_interactions"]
    print(f"  train interactions {total:,} expected {exp:,} match={total == exp}")

    try:
        import torch
        print(f"  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'}")
    except ImportError:
        print("  torch not importable yet")

    ok = ue.shape == (n_users, 64) and ie.shape == (n_items, 64) and total == exp
    print(f"\n{'=== ALL READY ===' if ok else '=== VERIFICATION FAILED - do not train ==='}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
