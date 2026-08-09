"""
Generate ONE self-contained Kaggle notebook that carries setup_environment.py
and train_and_export.py inline as %%writefile cells.

Built by reading those two files rather than hand-copying them, so the notebook
can never drift out of sync with the real scripts.

Usage:
    python build_allinone_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "KAGGLE_RUN_THIS.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}


def writefile_cell(path: Path):
    body = path.read_text(encoding="utf-8")
    return code(f"%%writefile {path.name}\n{body}")


cells = [
    md("""# LightGCN + NLP + APPNP — train the model (Kaggle)

**Everything you need is in this notebook. Nothing else to upload.**

Before you press anything:

1. Right panel → **Session options** → **Accelerator** → pick **GPU T4 x2** (or any GPU).
2. Then top menu → **Run All**.
3. Wait. Training takes roughly 30–60 minutes.
4. When it finishes, **download `deploy_bundle.zip` straight away** from the
   right-hand panel (see the last cell). Don't close the tab first — anything in
   `/kaggle/working` is deleted when the session ends.

The model settings match the original paper run: 7 layers, 80 epochs,
Video Games dataset. Expect Recall@20 around 0.097.
"""),
    md("## Step 1 — write the scripts to disk"),
    writefile_cell(HERE / "setup_environment.py"),
    writefile_cell(HERE / "train_and_export.py"),
    writefile_cell(HERE / "prepare_deploy.py"),
    md("## Step 2 — check a GPU is actually attached\n\nIf this fails, go set the Accelerator (see top of notebook) and run again."),
    code("""import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
assert torch.cuda.is_available(), "No GPU! Right panel -> Session options -> Accelerator -> GPU"
"""),
    md("""## Step 3 — download the data and set up the model code

Fetches the real dataset and NLP embeddings, patches in APPNP, and verifies
everything. If a single count or shape is wrong it stops here instead of
wasting an hour training on bad data."""),
    code("""DATASET = "amazon-video-games"   # the paper's other option is "amazon-software"
ROOT = "/kaggle/working"
!python setup_environment.py --dataset $DATASET --root $ROOT
"""),
    md("## Step 4 — put the training script where it needs to be"),
    code("""import shutil
repo = f"{ROOT}/LightGCN-PyTorch"
shutil.copy("train_and_export.py", f"{repo}/train_and_export.py")
print("ready:", repo)
"""),
    md("""## Step 5 — quick 3-epoch test run

Takes about a minute. Catches problems before you commit to the full hour.
You should see `use pretarined data` and loss values printed."""),
    code("""!cd $repo && python train_and_export.py --dataset="$DATASET" --model="lgn" \\
    --layer=7 --epochs=3 --topks="[20]" --recdim=64 --tensorboard=0 \\
    --bpr_batch=4096 --multicore=1
"""),
    md("""## Step 6 — the real training run

**This is the slow one: 30–60 minutes.** Leave the tab open.

Every 10 epochs it prints `[TEST]` with the current score and saves the model
whenever the score improves."""),
    code("""!cd $repo && python train_and_export.py --dataset="$DATASET" --model="lgn" \\
    --layer=7 --epochs=80 --topks="[20]" --recdim=64 --tensorboard=0 \\
    --bpr_batch=4096 --multicore=1
"""),
    md("## Step 7 — see what training produced"),
    code("""import os, json

export = f"{repo}/export"
print("Training produced:")
for f in sorted(os.listdir(export)):
    print(f"  {os.path.getsize(os.path.join(export, f))/1e6:8.2f} MB  {f}")

print("\\nBest score:")
print(json.dumps({k: v for k, v in json.load(open(f"{export}/metrics.json")).items()
                  if k != "history"}, indent=2))
"""),
    md("""## Step 8 — package it up for download

Shrinks the results and creates `deploy_bundle.zip`. That is the ONLY file you
need to download."""),
    code("""!python prepare_deploy.py --source $export --dest /kaggle/working/deploy_bundle

import shutil
shutil.make_archive("/kaggle/working/deploy_bundle", "zip", "/kaggle/working/deploy_bundle")
print("\\nDONE -> /kaggle/working/deploy_bundle.zip")
print("Download it NOW from the right-hand Output panel (see instructions below)")
"""),
    md("""## Finished — download the file now

In the **right-hand panel**, find the **Output** / **/kaggle/working** section
(click the folder icon if it's collapsed). You should see
**`deploy_bundle.zip`** — hover it and click the **download** arrow.

That single ~29 MB file is everything you need. Nothing else.

⚠️ **Do this before closing the tab.** Files in `/kaggle/working` are wiped when
the session ends.

If you want a backup copy kept on Kaggle, use **Save Version → Quick Save**
(*not* "Save & Run All", which would re-run the whole hour of training).
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")

# Re-parse what we wrote, so a malformed notebook fails here and not in Kaggle.
reloaded = json.loads(OUT.read_text(encoding="utf-8"))
assert len(reloaded["cells"]) == len(cells), "cell count mismatch after round-trip"
for c in reloaded["cells"]:
    assert c["cell_type"] in ("code", "markdown")
    assert isinstance(c["source"], list)
print(f"round-trip OK: {len(reloaded['cells'])} cells parse cleanly")
print(f"wrote {OUT}  ({OUT.stat().st_size/1024:.1f} KB, {len(cells)} cells)")
