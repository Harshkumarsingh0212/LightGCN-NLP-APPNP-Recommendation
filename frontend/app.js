const statusEl = document.getElementById("status");
const statusText = document.getElementById("status-text");
const modelInfo = document.getElementById("model-info");
const userSelect = document.getElementById("user-select");
const topkInput = document.getElementById("topk");
const recommendBtn = document.getElementById("recommend-btn");
const emptyState = document.getElementById("empty-state");
const notice = document.getElementById("notice");
const resultsTable = document.getElementById("results-table");
const resultsBody = document.getElementById("results-body");

let usersLoaded = false;

function stat(label, value) {
  return `<div class="stat"><span class="stat-label">${label}</span>` +
         `<span class="stat-value">${value}</span></div>`;
}

function renderModelInfo(info) {
  if (!info) {
    modelInfo.classList.add("hidden");
    return;
  }
  const m = info.metrics;
  const cells = [
    stat("Users", info.n_users.toLocaleString()),
    stat("Items", info.n_items.toLocaleString()),
    stat("Emb dim", info.emb_dim),
  ];
  if (m) {
    if (m.dataset) cells.push(stat("Dataset", m.dataset));
    if (m.layers) cells.push(stat("Layers", m.layers));
    if (typeof m.best_recall === "number") {
      const k = (m.topks && m.topks[0]) || 20;
      cells.push(stat(`Recall@${k}`, m.best_recall.toFixed(4)));
    }
  }
  modelInfo.innerHTML = cells.join("");
  modelInfo.classList.remove("hidden");
}

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.model_loaded) {
      statusEl.className = "status status-live";
      statusText.textContent = "Model live";
      recommendBtn.disabled = false;
      renderModelInfo(data.info);
      if (data.info && !data.info.has_titles) {
        notice.textContent =
          "Product titles unavailable — the dataset is index-only, so items " +
          "show as numeric IDs. Scores and ranking are real model output.";
        notice.classList.remove("hidden");
      } else {
        notice.classList.add("hidden");
      }
      return true;
    }
    statusEl.className = "status status-down";
    statusText.textContent = "No model loaded";
    recommendBtn.disabled = true;
    renderModelInfo(null);
    emptyState.textContent = data.detail || "No model artifacts found.";
    return false;
  } catch (e) {
    statusEl.className = "status status-down";
    statusText.textContent = "Backend unreachable";
    recommendBtn.disabled = true;
    renderModelInfo(null);
    return false;
  }
}

async function loadUsers() {
  try {
    const res = await fetch("/api/users?limit=100");
    if (!res.ok) throw new Error("failed");
    const users = await res.json();
    userSelect.innerHTML = "";
    for (const u of users) {
      const opt = document.createElement("option");
      opt.value = u.user_idx;
      opt.textContent = `${u.user_id} — ${u.n_interactions} interactions`;
      userSelect.appendChild(opt);
    }
    usersLoaded = true;
  } catch (e) {
    userSelect.innerHTML = '<option value="">No model loaded</option>';
    usersLoaded = false;
  }
}

async function getRecommendations() {
  const userIdx = userSelect.value;
  if (userIdx === "") return;
  const k = topkInput.value || 10;

  recommendBtn.disabled = true;
  recommendBtn.textContent = "Scoring...";
  try {
    const res = await fetch(`/api/recommend/${userIdx}?k=${k}`);
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.detail || "request failed");

    resultsBody.innerHTML = "";
    payload.items.forEach((item, i) => {
      const tr = document.createElement("tr");
      const rank = document.createElement("td");
      rank.textContent = i + 1;
      const title = document.createElement("td");
      title.textContent = item.title;
      const id = document.createElement("td");
      id.className = "mono";
      id.textContent = item.asin;
      const score = document.createElement("td");
      score.className = "mono";
      score.textContent = item.score.toFixed(4);
      tr.append(rank, title, id, score);
      resultsBody.appendChild(tr);
    });
    emptyState.classList.add("hidden");
    resultsTable.classList.remove("hidden");
  } catch (e) {
    emptyState.textContent = `Error: ${e.message}`;
    emptyState.classList.remove("hidden");
    resultsTable.classList.add("hidden");
  } finally {
    recommendBtn.disabled = false;
    recommendBtn.textContent = "Get Recommendations";
  }
}

recommendBtn.addEventListener("click", getRecommendations);

(async function init() {
  const live = await checkHealth();
  if (live) await loadUsers();
  setInterval(async () => {
    const ok = await checkHealth();
    // Pick up a freshly trained model dropped in via POST /api/reload.
    if (ok && !usersLoaded) await loadUsers();
  }, 10000);
})();
