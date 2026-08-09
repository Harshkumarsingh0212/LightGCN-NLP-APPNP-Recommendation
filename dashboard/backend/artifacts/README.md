# Model artifacts

This directory is empty until a model has been trained. The deployed app boots
fine without it and reports `model_loaded: false` on `/api/health`.

## What ships here (committed to Git, served by Render)

Produced by `training/prepare_deploy.py`:

| File | Contents |
|---|---|
| `model.npz` | user/item embeddings + seen-items CSR arrays (~29 MB) |
| `meta.json` | counts, dims, and the training metrics shown in the UI |
| `item_meta.json` | *optional* — `{"4471": {"asin": ..., "title": ...}}`. Absent means items render as `Item #N`. |

## Also accepted (local only, gitignored)

Straight from `training/train_and_export.py`, no conversion needed:
`user_final_embeddings.npy`, `item_final_embeddings.npy`,
`train_interactions.json`, `metrics.json`.

Handy for poking at a fresh training run locally, but ~39 MB and slower to load,
so don't commit it — `prepare_deploy.py` exists to shrink it.

## Refreshing a running server

Drop new files in and `POST /api/reload` — no restart needed.
