"""
Serves top-K recommendations from a trained LightGCN + NLP + APPNP model.

Two artifact layouts are accepted:

  compact  model.npz + meta.json      - produced by training/prepare_deploy.py.
                                        What gets committed and deployed.
  raw      *_final_embeddings.npy +   - produced directly by
           train_interactions.json      train_and_export.py. Convenient locally
           (+ id_maps.json)             straight out of the training export.

Both are normalized to the same in-memory form (float32 embeddings + a CSR pair
for seen-item exclusion), so there is a single scoring path.

item_meta.json is optional. The recovered datasets are index-only, with no ASINs
or titles anywhere in them, so without it items render as "Item #N". Scores and
ranking are unaffected.
"""
import json
from pathlib import Path

import numpy as np

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"


class MissingArtifactsError(RuntimeError):
    pass


class Recommender:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        self.artifacts_dir = artifacts_dir
        if (artifacts_dir / "model.npz").exists():
            self.layout = "compact"
            self._load_compact(artifacts_dir)
        elif (artifacts_dir / "user_final_embeddings.npy").exists():
            self.layout = "raw"
            self._load_raw(artifacts_dir)
        else:
            raise MissingArtifactsError(
                f"No model artifacts in {artifacts_dir}. Expected either "
                f"model.npz (deploy bundle) or user_final_embeddings.npy "
                f"(raw training export)."
            )

        if self.user_emb.shape[1] != self.item_emb.shape[1]:
            raise MissingArtifactsError(
                f"Embedding dim mismatch: users {self.user_emb.shape}, "
                f"items {self.item_emb.shape}"
            )
        if self.seen_indptr.shape[0] != self.n_users + 1:
            raise MissingArtifactsError(
                f"seen_indptr has {self.seen_indptr.shape[0]} entries, "
                f"expected {self.n_users + 1}"
            )

        self._interaction_counts = np.diff(self.seen_indptr)

    # ------------------------------------------------------------ loading ---
    @staticmethod
    def _read_json(path: Path):
        return json.loads(path.read_text(encoding="utf-8"))

    def _load_compact(self, d: Path):
        with np.load(d / "model.npz") as z:
            # Upcast float16 back to float32: the halving is a *repo size* win,
            # but float16 matmul on CPU is slower and less accurate.
            self.user_emb = np.ascontiguousarray(z["user_emb"], dtype=np.float32)
            self.item_emb = np.ascontiguousarray(z["item_emb"], dtype=np.float32)
            self.seen_indptr = z["seen_indptr"].astype(np.int64)
            self.seen_indices = z["seen_indices"].astype(np.int64)

        self.n_users, self.n_items = self.user_emb.shape[0], self.item_emb.shape[0]

        meta_path = d / "meta.json"
        meta = self._read_json(meta_path) if meta_path.exists() else {}
        self.metrics = meta.get("metrics")
        self.stored_dtype = meta.get("dtype", "float32")
        self._load_item_meta(d)

    def _load_raw(self, d: Path):
        self.user_emb = np.load(d / "user_final_embeddings.npy").astype(np.float32)
        self.item_emb = np.load(d / "item_final_embeddings.npy").astype(np.float32)
        self.n_users, self.n_items = self.user_emb.shape[0], self.item_emb.shape[0]
        self.stored_dtype = "float32"

        seen_path = d / "train_interactions.json"
        if seen_path.exists():
            raw = self._read_json(seen_path)
            interactions = {int(k): v for k, v in raw.items()}
        else:
            interactions = {}

        indptr = np.zeros(self.n_users + 1, dtype=np.int64)
        flat = []
        for u in range(self.n_users):
            flat.extend(interactions.get(u, ()))
            indptr[u + 1] = len(flat)
        self.seen_indptr = indptr
        self.seen_indices = np.asarray(flat, dtype=np.int64)

        metrics_path = d / "metrics.json"
        self.metrics = self._read_json(metrics_path) if metrics_path.exists() else None
        self._load_item_meta(d)

    def _load_item_meta(self, d: Path):
        path = d / "item_meta.json"
        if path.exists():
            self.item_meta = {int(k): v for k, v in self._read_json(path).items()}
            self.has_titles = True
        else:
            self.item_meta = {}
            self.has_titles = False

    # --------------------------------------------------------------- api ----
    def info(self):
        metrics = dict(self.metrics) if self.metrics else None
        if metrics:
            metrics.pop("history", None)
        return {
            "n_users": int(self.n_users),
            "n_items": int(self.n_items),
            "emb_dim": int(self.user_emb.shape[1]),
            "layout": self.layout,
            "stored_dtype": self.stored_dtype,
            "has_titles": self.has_titles,
            "metrics": metrics,
        }

    def _seen(self, user_idx: int) -> np.ndarray:
        lo, hi = self.seen_indptr[user_idx], self.seen_indptr[user_idx + 1]
        return self.seen_indices[lo:hi]

    def list_users(self, limit: int = 100):
        # Busiest users first: their recommendations are the most meaningful,
        # and a user with no history would just get the global popularity order.
        limit = max(1, min(limit, self.n_users))
        top = np.argpartition(-self._interaction_counts, limit - 1)[:limit]
        top = top[np.argsort(-self._interaction_counts[top])]
        return [
            {
                "user_idx": int(u),
                "user_id": f"user_{int(u)}",
                "n_interactions": int(self._interaction_counts[u]),
            }
            for u in top
        ]

    def resolve_user_idx(self, user_id_or_idx: str) -> int:
        token = user_id_or_idx.strip()
        if token.startswith("user_"):
            token = token[len("user_"):]
        if not token.isdigit():
            raise KeyError(f"Unrecognized user identifier: {user_id_or_idx!r}")
        idx = int(token)
        if not (0 <= idx < self.n_users):
            raise KeyError(f"user index {idx} out of range [0, {self.n_users})")
        return idx

    def _label(self, idx: int):
        meta = self.item_meta.get(idx)
        if meta:
            return meta.get("title") or f"Item #{idx}", meta.get("asin", str(idx))
        return f"Item #{idx}", str(idx)

    @property
    def _unit_items(self) -> np.ndarray:
        """L2-normalized item embeddings, built once, for cosine similarity."""
        if getattr(self, "_unit_items_cache", None) is None:
            norms = np.linalg.norm(self.item_emb, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._unit_items_cache = self.item_emb / norms
        return self._unit_items_cache

    def item_popularity(self) -> np.ndarray:
        """How many training interactions each item appears in."""
        if getattr(self, "_pop_cache", None) is None:
            self._pop_cache = np.bincount(self.seen_indices, minlength=self.n_items)
        return self._pop_cache

    def search_items(self, query: str, limit: int = 20):
        """Search items by title when titles are available, otherwise by numeric
        id. Kept as one endpoint so the frontend needs no change if an
        item_meta.json is dropped in later."""
        q = query.strip()
        if not q:
            return {"mode": "none", "results": []}

        pop = self.item_popularity()

        if self.has_titles:
            ql = q.lower()
            hits = [
                idx for idx, meta in self.item_meta.items()
                if ql in (meta.get("title") or "").lower()
                or ql == str(meta.get("asin", "")).lower()
            ]
            # Most-interacted first: a title substring can match hundreds of items.
            hits.sort(key=lambda i: -pop[i])
            mode = "title"
        elif q.isdigit():
            idx = int(q)
            hits = [idx] if 0 <= idx < self.n_items else []
            mode = "id"
        else:
            return {"mode": "unavailable", "results": []}

        results = []
        for idx in hits[:limit]:
            title, asin = self._label(idx)
            results.append({
                "item_idx": idx,
                "asin": asin,
                "title": title,
                "popularity": int(pop[idx]),
            })
        return {"mode": mode, "total": len(hits), "results": results}

    def similar_items(self, item_idx: int, k: int = 10):
        """Nearest neighbours in the learned embedding space. Because the
        embeddings were initialized from MiniLM title vectors and then refined by
        graph propagation, neighbours are both semantically and behaviourally
        related."""
        if not (0 <= item_idx < self.n_items):
            raise IndexError(f"item_idx {item_idx} out of range [0, {self.n_items})")

        sims = self._unit_items @ self._unit_items[item_idx]
        sims[item_idx] = -np.inf
        k = max(1, min(k, self.n_items - 1))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]

        pop = self.item_popularity()
        title, asin = self._label(item_idx)
        return {
            "item_idx": item_idx,
            "title": title,
            "asin": asin,
            "has_titles": self.has_titles,
            "neighbours": [
                {
                    "item_idx": int(i),
                    "asin": self._label(int(i))[1],
                    "title": self._label(int(i))[0],
                    "similarity": float(sims[i]),
                    "popularity": int(pop[i]),
                }
                for i in top
            ],
        }

    def recommend(self, user_idx: int, k: int = 10):
        if not (0 <= user_idx < self.n_users):
            raise IndexError(f"user_idx {user_idx} out of range [0, {self.n_users})")

        scores = self.item_emb @ self.user_emb[user_idx]
        seen = self._seen(user_idx)
        if seen.size:
            scores = scores.copy()
            scores[seen] = -np.inf

        k = max(1, min(k, self.n_items))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]

        items = []
        for idx in top:
            idx = int(idx)
            title, asin = self._label(idx)
            items.append({
                "item_idx": idx,
                "asin": asin,
                "title": title,
                "score": float(scores[idx]),
            })
        return {
            "user_idx": int(user_idx),
            "n_seen": int(seen.size),
            "has_titles": self.has_titles,
            "items": items,
        }
