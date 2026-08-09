# LightGCN + NLP + APPNP — Live Recommendation Dashboard

A local dashboard serving the model from
[Harshkumarsingh0212/LightGCN-NLP-APPNP-Recommendation](https://github.com/Harshkumarsingh0212/LightGCN-NLP-APPNP-Recommendation):
LightGCN bipartite propagation, initialized from sentence-transformer (MiniLM)
embeddings, with APPNP teleport propagation to counter oversmoothing at depth.

```
training/   -> run on Colab/Kaggle GPU; produces export/ artifacts
backend/    -> FastAPI, loads export/ from backend/artifacts/, serves /api/*
frontend/   -> plain HTML/CSS/JS, served by the backend at http://127.0.0.1:8000/
```

---

## Why retraining was necessary

The GitHub repo contains only a training-loop driver — no data prep, no
embedding generation, no APPNP model code. Those lived in the author's
Kaggle/Colab notebooks. Investigating turned up three things worth recording:

1. **No trained model survived.** All four LightGCN Kaggle notebooks return 404
   for `kaggle kernels output` — no version was ever committed, so
   `/kaggle/working` (including the `.pth.tar`) was discarded when each session
   ended.
2. **The committed script could never have saved a model anyway.** The Kaggle
   version calls `torch.save(...)`; the copy pushed to GitHub has that line
   stripped, leaving only `print("[SAVED] ...")`. The log message implies a save
   that doesn't happen — worth fixing upstream.
3. **The datasets and NLP embeddings were recoverable**, hosted on the author's
   Google Drive and reachable via `gdown`. These are the genuine artifacts, not
   reconstructions:

   | Dataset | Users | Items | Interactions | Verified |
   |---|---|---|---|---|
   | Video Games | 94,762 | 25,612 | 814,586 | exact match |
   | Software | 146,396 | 17,591 | 1,130,444 (train) | exact match |

   Plus NLP embeddings for both: `(94762, 64)`/`(25612, 64)` and
   `(146396, 64)`/`(17591, 64)`.

So training reruns on the **real, full data** — no subsampling, no
re-embedding, no guessed architecture. Every patch in
`setup_environment.py` was lifted verbatim from the author's notebooks
(flattened under `original_notebooks/_dumps/` for auditing).

Note: the README's Software figure of 1,130,444 is the **train-only** count.
Train+test is 1,276,840.

---

## 1. Train (Colab or Kaggle, GPU required)

Upload `training/setup_environment.py` and `training/train_and_export.py` to a
GPU session, then run `training/train_colab.ipynb`. Or manually:

```bash
pip install -r requirements.txt
python setup_environment.py --dataset amazon-video-games --root /kaggle/working
cp train_and_export.py /kaggle/working/LightGCN-PyTorch/
cd /kaggle/working/LightGCN-PyTorch
python train_and_export.py --dataset="amazon-video-games" --model="lgn" \
    --layer=7 --epochs=80 --topks="[20]" --recdim=64 --tensorboard=0 \
    --bpr_batch=4096 --multicore=1
```

`setup_environment.py` verifies embedding shapes and interaction counts and
**exits non-zero** rather than letting a bad run start. Expect Recall@20 ≈
0.097 on Video Games (README reports 0.0973).

⚠️ On Kaggle, use **Save & Run All** to commit a version — otherwise the
outputs vanish exactly as they did the first time.

Download `export/` when it finishes.

## 2. Run the dashboard

```bash
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows
pip install -r requirements.txt
# copy export/ contents into backend/artifacts/
uvicorn app:app --reload
```

Open **http://127.0.0.1:8000/**. The header shows dataset, layer count and the
real Recall@20 read from `metrics.json`. Retrained? Drop in new artifacts and
`POST /api/reload` — no restart needed.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | model status + dataset/metric info |
| `GET /api/users?limit=100` | sample users, busiest first |
| `GET /api/recommend/{user_idx}?k=10` | live top-K |
| `GET /api/search?q=…` | item search — by title if `item_meta.json` exists, else by index |
| `GET /api/similar/{item_idx}?k=10` | nearest neighbours in embedding space |
| `GET /api/user/{user_idx}/history` | items the user actually interacted with |
| `POST /api/reload` | reload artifacts from disk |

The dashboard shows live model stats, a benchmark chart comparing this run
against the author's own NGCF and Residual baselines, top-K recommendations
with relative score bars, and an item explorer for walking the embedding
neighbourhood.

Static assets are requested with a `?v=` stamp and served `immutable`, while
HTML and API responses are `no-store` — so a redeploy is picked up immediately
instead of serving a stale cached bundle. **Bump the `?v=` in `index.html`
whenever you edit `style.css` or `app.js`.**

---

## 3. Deploy to Render (free tier)

**Order matters: train first.** Deploying before training gives you a live URL
that says *"No model loaded"* — the app boots fine, there's just nothing to
serve.

```bash
# after training, from training/:
python prepare_deploy.py --source <path-to-export> --dest ../backend/artifacts
```

That compacts the export into `model.npz` + `meta.json` (~29 MB, down from
~39 MB): synthetic `id_maps.json` is dropped since the backend derives those
ids, and the interactions become CSR int32 arrays instead of JSON, which keeps
them as numpy rather than ~700k boxed Python ints.

Then commit and push (`.gitignore` is already set up to include the bundle and
exclude the bulky raw export), create a Render **Blueprint** service pointed at
the repo, and it reads [render.yaml](render.yaml).

### Free-tier realities

| Constraint | Impact |
|---|---|
| Spins down after ~15 min idle | First visit takes **50 s+** to wake. Fine for a demo link you send someone; bad for a live presentation — hit the URL a minute beforehand. |
| 512 MB RAM | Measured RSS is ~93 MB with the bundle loaded, so there's plenty of headroom. |
| No persistent disk | Artifacts must be committed to Git, which is why the bundle is compacted. |

Measured locally: **RSS 92.6 MB**, one uvicorn worker. Note `torch` is
deliberately absent from `backend/requirements.txt` — inference is pure numpy,
which keeps the build fast and the image small.

`--float16` on `prepare_deploy.py` halves embedding size if you ever need it. It
prints the actual max score error and top-20 overlap so the tradeoff is
measured rather than assumed. It's lossy; leave it off unless space demands it.

---

## Known limitation: no product titles

The recovered datasets are **index-only** — no ASINs or titles exist anywhere
in them, so items display as `Item #4471`. Scores and ranking are genuine model
output; only the labels are missing.

Every Kaggle notebook was searched for a metadata file; the only Google Drive
IDs referenced anywhere are the ten already recovered, none of which contain
ASINs or titles. So this cannot be fixed from the artifacts on hand.

**Text search is wired but dormant.** `GET /api/search` matches titles when
`item_meta.json` is present and falls back to numeric index lookup when it
isn't, and the UI switches its placeholder text accordingly. Drop a real
`item_meta.json` into `backend/artifacts/` shaped
`{"4471": {"asin": "B00...", "title": "..."}}` and product-name search plus
titles throughout light up with **no code change**.

The likeliest source is the notebook that first built these dataset files from
Amazon Reviews 2023 — probably one of the author's Colab notebooks, which
weren't recoverable here (Colab needs interactive Google auth).

Rebuilding the dataset from scratch *would* yield titles but would assign
different indices, invalidating the recovered NLP embeddings and breaking
comparability with the paper — so it's a last resort.

---

## Verification status

**Verified by running:**
- Datasets and embeddings match the paper's counts exactly
  (`training/verify_original_data.py`)
- Backend boots; `/api/health`, `/api/users`, `/api/recommend` all return
  correct JSON against realistic artifacts built from the real `train.txt`
  (`training/make_smoke_artifacts.py`)
- **Both** artifact layouts load: raw export and the compacted `model.npz`
  bundle, including seen-item exclusion (472 items excluded for a sampled user)
  and a 404 on an unparseable user id
- Deploy bundle conversion: 33.5 MB raw → 28.6 MB compact; server RSS 92.6 MB
- Frontend static files serve; `node --check` passes; every DOM id app.js
  references exists, CSS braces balance, all three API calls match real routes
  (`frontend/check_frontend.py`)
- Notebook JSON parses

- **The full training run completed on a Kaggle T4**, 7 layers / 80 epochs on
  Video Games, reaching **Recall@20 = 0.0988** — against the 0.0973 reported in
  the source repo. Reproducing the paper's result to within 0.0015 is the
  strongest evidence the recovered pipeline is faithful.
- **The UI renders and works**: model stats display, the user dropdown
  populates, and clicking through produces a results table whose rows match the
  API response exactly for the selected user.
- Recommendations are genuinely personalized — three sampled users produced
  three disjoint top-5 lists, with scores scaling by interaction depth
  (472 interactions → ~46, 5 interactions → ~13).

**Not yet verified:**
- The Render deployment itself (blueprint config is written but not yet applied).
- `amazon-software` has never been trained; only `amazon-video-games`.

---

## Helper scripts

| Script | Purpose |
|---|---|
| `training/verify_original_data.py` | check recovered data against paper counts |
| `training/dump_notebooks.py` | flatten `.ipynb` files to readable `.py` (`--with-outputs` to keep saved stdout) |
| `training/make_smoke_artifacts.py` | fake artifacts with real schema, to test the stack without a GPU |
| `training/prepare_deploy.py` | compact the export into the committed deploy bundle |
| `frontend/check_frontend.py` | static HTML/CSS/JS consistency check |
