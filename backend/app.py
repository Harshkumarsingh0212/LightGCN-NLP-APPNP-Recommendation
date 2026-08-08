"""
FastAPI backend for the LightGCN + NLP + APPNP recommendation dashboard.

Serves the static frontend at "/" and a small JSON API under /api, backed by
whatever model artifacts are present in backend/artifacts/.

Local:
    pip install -r requirements.txt
    uvicorn app:app --reload
    -> http://127.0.0.1:8000/

Render (see ../render.yaml):
    uvicorn app:app --host 0.0.0.0 --port $PORT
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from inference import MissingArtifactsError, Recommender

BASE_DIR = Path(__file__).parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"

_state = {"recommender": None, "error": None}


def _load_model():
    try:
        _state["recommender"] = Recommender()
        _state["error"] = None
        info = _state["recommender"].info()
        print(f"[model] loaded {info['layout']} bundle: "
              f"{info['n_users']} users, {info['n_items']} items, "
              f"dim={info['emb_dim']}, titles={info['has_titles']}")
    except MissingArtifactsError as e:
        _state["recommender"] = None
        _state["error"] = str(e)
        print(f"[model] NOT loaded: {e}")
    except Exception as e:  # a corrupt bundle shouldn't take the whole app down
        _state["recommender"] = None
        _state["error"] = f"Failed to load artifacts: {type(e).__name__}: {e}"
        print(f"[model] load error: {_state['error']}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model()
    yield


app = FastAPI(title="LightGCN + NLP + APPNP Dashboard", lifespan=lifespan)

# The frontend is served from the same origin, so CORS is only needed if you
# point a separately-hosted page at this API. Restrict via ALLOWED_ORIGINS.
_origins = os.environ.get("ALLOWED_ORIGINS", "").strip()
if _origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in _origins.split(",") if o.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


def _require_model() -> Recommender:
    if _state["recommender"] is None:
        raise HTTPException(status_code=503, detail=_state["error"] or "Model not loaded")
    return _state["recommender"]


@app.get("/api/health")
def health():
    """Always 200 so the platform health check reflects process liveness, not
    whether artifacts happen to be present."""
    rec = _state["recommender"]
    return {
        "model_loaded": rec is not None,
        "detail": _state["error"],
        "info": rec.info() if rec else None,
    }


@app.post("/api/reload")
def reload_model():
    """Pick up artifacts dropped in after boot, without a restart."""
    _load_model()
    return health()


@app.get("/api/users")
def list_users(limit: int = 100):
    return _require_model().list_users(limit=max(1, min(limit, 500)))


@app.get("/api/recommend/{user_id}")
def recommend(user_id: str, k: int = 10):
    rec = _require_model()
    try:
        return rec.recommend(rec.resolve_user_idx(user_id), k=max(1, min(k, 50)))
    except (KeyError, IndexError) as e:
        raise HTTPException(status_code=404, detail=str(e))


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
else:
    print(f"[warn] frontend directory not found at {FRONTEND_DIR}; API only")
