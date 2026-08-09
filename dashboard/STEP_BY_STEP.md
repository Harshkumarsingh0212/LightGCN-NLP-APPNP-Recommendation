# Step by step — from nothing to a live website

Three parts. Do them in order.

- **Part 1** — Train the model on Kaggle (~1 hour, mostly waiting)
- **Part 2** — Check it works on your own computer (~5 minutes)
- **Part 3** — Put it on the internet with Render (~15 minutes)

Words used below:
- **model** = the trained brain that picks recommendations
- **artifacts** = the files the model produces, which the website reads
- **repo** = a folder of code stored on GitHub

---

# PART 1 — Train the model on Kaggle

Your computer has no suitable graphics card, so we borrow Kaggle's for free.

### 1.1 Open Kaggle

Go to **https://www.kaggle.com** and sign in (you already have an account).

### 1.2 Create a new notebook from our file

1. Click **Create** (top left) → **New Notebook**
2. In the notebook, click **File** (top left) → **Import Notebook**
3. Click **Browse Files** and pick this file:
   ```
   C:\Users\hp\Documents\LightGCN-dashboard\dashboard\training\KAGGLE_RUN_THIS.ipynb
   ```
4. Click **Import**

Everything needed is inside that one file. Nothing else to upload.

### 1.3 Turn the GPU on  ← easy to forget

1. Look at the **right-hand panel**. If you don't see it, click the **`<`**
   arrow on the right edge.
2. Find **Session options** → **Accelerator**
3. Change it from *None* to **GPU T4 x2**
4. If it asks you to verify your phone number, do that — GPU access needs it

Without this, training either refuses to start or takes 20+ hours.

### 1.4 Run it

Click **Run All** (top menu).

Now wait. Here's roughly what you'll see:

| Cell | What happens | How long |
|---|---|---|
| Steps 1–2 | Writes files, confirms GPU | seconds |
| Step 3 | Downloads data, ends with `=== ALL READY ===` | 2–5 min |
| Step 5 | Test run, 3 epochs | ~1 min |
| Step 6 | **Real training, 80 epochs** | **30–60 min** |
| Steps 7–8 | Packages the result | ~1 min |

During Step 6 you'll see lines like `EPOCH[12/80] loss0.081`. That's normal —
just let it run. Every 10 epochs a `[TEST]` line shows the score so far.

**You can leave the tab open and do something else.** Don't close it.

### 1.5 Download the one file you need

When all cells are done:

1. In the **right-hand panel**, open the **Output** section (folder icon)
2. Find **`deploy_bundle.zip`** (about 29 MB)
3. Hover over it → click the **download arrow**
4. Save it to your **Downloads** folder

⚠️ **Do this before closing the tab.** Kaggle deletes these files when the
session ends. (This is exactly how the first trained model was lost.)

### Did it work?

In Step 7's output, look for `best_recall`. It should be roughly **0.09 to 0.10**
for Video Games. If it says `0.0`, training didn't evaluate properly — stop and
ask before continuing.

---

# PART 2 — Check it works on your computer

### 2.1 Unzip into the right folder

1. Open your **Downloads** folder, right-click `deploy_bundle.zip` → **Extract All**
2. Inside you'll find **`model.npz`** and **`meta.json`**
3. Copy both into:
   ```
   C:\Users\hp\Documents\LightGCN-dashboard\dashboard\backend\artifacts\
   ```

That folder should then contain: `README.md`, `model.npz`, `meta.json`.

### 2.2 Start the website locally

Open **PowerShell** and paste these lines **one at a time**, pressing Enter
after each:

```powershell
cd C:\Users\hp\Documents\LightGCN-dashboard\dashboard\backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --port 8000
```

The third line takes a minute (it's downloading libraries). That's fine.

After the last line you should see:

```
[model] loaded compact bundle: 94762 users, 25612 items, dim=64, titles=False
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### 2.3 Look at it

Open your browser and go to **http://127.0.0.1:8000**

You should see a dark dashboard with a green **"Model live"** dot, some boxes
showing Users / Items / Recall@20, a user dropdown, and a **Get Recommendations**
button. Click the button — you'll get a ranked list.

Items will show as **`Item #4471`** rather than real product names. That is
expected and not a bug — see the note at the bottom of this file.

**To stop the server:** click in the PowerShell window and press `Ctrl + C`.

### If something goes wrong

| You see | Meaning | Fix |
|---|---|---|
| `[model] NOT loaded` | Files in the wrong place | `model.npz` must be directly inside `dashboard\backend\artifacts\`, not in a subfolder |
| "Backend unreachable" in browser | Server not running | Re-run the `uvicorn` line |
| `python` not recognised | Python not on PATH | Reinstall Python and tick *"Add Python to PATH"* |

---

# PART 3 — Put it on the internet (Render)

Only do this after Part 2 works.

### 3.1 Save the artifacts into the repo

In PowerShell:

```powershell
cd C:\Users\hp\Documents\LightGCN-dashboard
git add -A
git commit -m "Add trained model artifacts"
```

### 3.2 Create a GitHub repo

1. Go to **https://github.com/new**
2. **Repository name:** `lightgcn-appnp-dashboard`
3. Choose **Public**
4. **Do NOT** tick "Add a README file" — the repo already has one
5. Click **Create repository**

### 3.3 Upload your code

On the page GitHub shows next, copy your username, then run (replace
`YOUR-USERNAME`):

```powershell
cd C:\Users\hp\Documents\LightGCN-dashboard
git remote add origin https://github.com/YOUR-USERNAME/lightgcn-appnp-dashboard.git
git push -u origin main
```

A browser window will pop up asking you to sign in to GitHub. Do it, and the
upload continues. This uploads ~29 MB, so give it a minute.

Refresh your GitHub page — you should see all the files.

### 3.4 Deploy on Render

1. Go to **https://render.com** and sign up with **"Sign in with GitHub"**
2. Click **New +** (top right) → **Blueprint**
3. Click **Connect** next to your `lightgcn-appnp-dashboard` repo
   - If it isn't listed, click *"configure account"* and grant Render access
4. Render reads `render.yaml` automatically and shows a service named
   **lightgcn-appnp-dashboard**
5. Click **Apply** / **Create**

Now wait 3–5 minutes while it builds. When the log says **"Live"**, click the URL
at the top — something like `https://lightgcn-appnp-dashboard.onrender.com`.

That's your live demo. 🎉

### 3.5 Important thing about the free plan

Free Render **puts your site to sleep after ~15 minutes** with no visitors. The
next person to visit waits **50+ seconds** for the first page to load. After that
it's fast.

So if you're showing this to someone live (a presentation, a viva, an
interview), **open the URL yourself a minute or two beforehand** to wake it up.

---

# The one known limitation

Products show as `Item #4471` instead of names like "Call of Duty".

**Why:** the dataset files only ever contained numbers, never product names. The
list that maps number → product name was never saved, and isn't in any of the
recovered files.

**Is the demo still real?** Yes. The rankings and scores are genuine output from
your trained model. Only the display labels are missing.

**Can it be fixed?** Probably — if the notebook that originally built these
dataset files can be found (likely one of your Colab notebooks), the mapping can
be rebuilt from it. Then one extra file (`item_meta.json`) dropped into
`dashboard\backend\artifacts\` makes names appear, with no code changes.

---

# Cheat sheet

| I want to... | Do this |
|---|---|
| Run the site locally | `cd backend` then `.\.venv\Scripts\python.exe -m uvicorn app:app --port 8000` |
| Stop the local site | `Ctrl + C` in PowerShell |
| Update the live site | `git add -A`, `git commit -m "update"`, `git push` — Render redeploys itself |
| Retrain | Re-run the Kaggle notebook, then repeat Part 2.1 and Part 3.1–3.3 |
| Load new artifacts | Put the files in `dashboard\backend\artifacts\`, then stop (`Ctrl + C`) and start the server again |
