const $ = (id) => document.getElementById(id);

const statusEl = $("status");
const statusText = $("status-text");
const modelInfo = $("model-info");
const benchmarkCard = $("benchmark-card");
const benchmarkChart = $("benchmark-chart");
const benchmarkBadge = $("benchmark-badge");
const userSelect = $("user-select");
const userSearch = $("user-search");
const userGo = $("user-go");
const topkInput = $("topk");
const recommendBtn = $("recommend-btn");
const notice = $("notice");
const recMeta = $("rec-meta");
const emptyState = $("empty-state");
const results = $("results");
const itemSearch = $("item-search");
const searchBtn = $("search-btn");
const searchNotice = $("search-notice");
const itemEmpty = $("item-empty");
const searchResults = $("search-results");
const similarPanel = $("similar-panel");
const historyPanel = $("history-panel");
const historyList = $("history-list");
const footerNote = $("footer-note");

let usersLoaded = false;
let hasTitles = false;

/* Published Recall@20 on Amazon Video Games, from the project README.

   Every entry is 7-layer, because that is the regime the research is about:
   oversmoothing only bites at depth. Charting this model against 3-layer
   numbers would misrepresent it - LightGCN+NLP at 3 layers scores 0.1046,
   higher than any 7-layer variant. REFERENCE_3L keeps that in view rather
   than quietly omitting it. */
const BASELINES = [
  { name: "LightGCN + JK-Net Skip", recall: 0.0616 },
  { name: "LightGCN + Residual", recall: 0.0905 },
  { name: "LightGCN (plain)", recall: 0.0924 },
  { name: "LightGCN + APPNP", recall: 0.0966 },
  { name: "LightGCN + NLP + APPNP", recall: 0.0973, note: "paper" },
];
const REFERENCE_3L = { name: "Best 3-layer (LightGCN + NLP)", recall: 0.1046 };

const fmt = (n) => n.toLocaleString();

function setLoading(btn, on) {
  btn.classList.toggle("loading", on);
  btn.disabled = on;
}

/* ------------------------------------------------------------ model info */
function statCard(label, value, opts = {}) {
  const el = document.createElement("div");
  el.className = "stat" + (opts.highlight ? " stat-hi" : "");
  el.style.animationDelay = `${(opts.i || 0) * 45}ms`;
  const l = document.createElement("div");
  l.className = "stat-label";
  l.textContent = label;
  const v = document.createElement("div");
  v.className = "stat-value" + (opts.small ? " small" : "");
  v.textContent = value;
  el.append(l, v);
  return el;
}

let lastInfoSignature = null;

function renderModelInfo(info) {
  // The health poll runs on a timer. Without this guard it would rebuild these
  // cards every tick, restarting their entrance animation and making the whole
  // header visibly flicker every few seconds.
  const signature = info ? JSON.stringify(info) : null;
  if (signature === lastInfoSignature) return;
  lastInfoSignature = signature;

  modelInfo.innerHTML = "";
  if (!info) { modelInfo.classList.add("hidden"); return; }
  const m = info.metrics || {};
  const cards = [
    ["Users", fmt(info.n_users)],
    ["Items", fmt(info.n_items)],
    ["Embedding dim", String(info.emb_dim)],
  ];
  if (m.layers) cards.push(["Layers", String(m.layers)]);
  if (m.epochs) cards.push(["Epochs", String(m.epochs)]);
  cards.forEach(([l, v], i) => modelInfo.appendChild(statCard(l, v, { i })));

  if (m.dataset) {
    modelInfo.appendChild(statCard("Dataset", m.dataset, { i: cards.length, small: true }));
  }
  if (typeof m.best_recall === "number") {
    const k = (m.topks && m.topks[0]) || 20;
    modelInfo.appendChild(statCard(`Recall@${k}`, m.best_recall.toFixed(4),
      { i: cards.length + 1, highlight: true }));
  }
  modelInfo.classList.remove("hidden");
  renderBenchmark(m);
}

function renderBenchmark(m) {
  if (m.dataset !== "amazon-video-games" || typeof m.best_recall !== "number") {
    benchmarkCard.classList.add("hidden");
    return;
  }
  const rows = [
    ...BASELINES,
    { name: "This model (live)", recall: m.best_recall, ours: true },
    { ...REFERENCE_3L, reference: true },
  ].sort((a, b) => a.recall - b.recall);

  const max = Math.max(...rows.map((r) => r.recall));
  benchmarkChart.innerHTML = "";
  rows.forEach((r, i) => {
    const row = document.createElement("div");
    row.className = "bar-row" + (r.ours ? " is-ours" : "") +
                    (r.reference ? " is-reference" : "");
    const name = document.createElement("div");
    name.className = "bar-name";
    name.textContent = r.note ? `${r.name} (${r.note})` : r.name;
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    track.appendChild(fill);
    const val = document.createElement("div");
    val.className = "bar-val";
    val.textContent = r.recall.toFixed(4);
    row.append(name, track, val);
    benchmarkChart.appendChild(row);
    // next frame so the width transition actually animates
    requestAnimationFrame(() =>
      setTimeout(() => { fill.style.width = `${(r.recall / max) * 100}%`; }, i * 80));
  });

  const paper = BASELINES.find((b) => b.note === "paper");
  const delta = m.best_recall - paper.recall;
  const pct = ((delta / paper.recall) * 100).toFixed(1);
  benchmarkBadge.textContent =
    `${delta >= 0 ? "+" : ""}${pct}% vs paper (${paper.recall.toFixed(4)})`;
  benchmarkCard.classList.remove("hidden");
}

/* ---------------------------------------------------------------- health */
async function checkHealth() {
  try {
    const data = await (await fetch("/api/health")).json();
    if (data.model_loaded) {
      statusEl.className = "status status-live";
      statusText.textContent = "Model live";
      recommendBtn.disabled = false;
      renderModelInfo(data.info);
      hasTitles = !!(data.info && data.info.has_titles);
      if (!hasTitles) {
        notice.innerHTML =
          "<strong>Product names unavailable.</strong> The dataset stores items as " +
          "numeric indices only — the original ID→title mapping was never saved. " +
          "Rankings and scores are genuine model output; only the labels are missing.";
        notice.classList.remove("hidden");
        itemSearch.placeholder = "Enter an item index (0–" +
          ((data.info.n_items || 1) - 1) + ")…";
      } else {
        notice.classList.add("hidden");
        itemSearch.placeholder = "Search by product name…";
      }
      footerNote.textContent =
        `${fmt(data.info.n_users)} users · ${fmt(data.info.n_items)} items · ` +
        `${data.info.emb_dim}-dim embeddings · ${data.info.layout} bundle`;
      return true;
    }
    statusEl.className = "status status-down";
    statusText.textContent = "No model loaded";
    recommendBtn.disabled = true;
    renderModelInfo(null);
    benchmarkCard.classList.add("hidden");
    return false;
  } catch {
    statusEl.className = "status status-down";
    statusText.textContent = "Backend unreachable";
    recommendBtn.disabled = true;
    return false;
  }
}

/* ----------------------------------------------------------------- users */
async function loadUsers() {
  try {
    const users = await (await fetch("/api/users?limit=100")).json();
    userSelect.innerHTML = "";
    for (const u of users) {
      const opt = document.createElement("option");
      opt.value = u.user_idx;
      opt.textContent = `${u.user_id} — ${u.n_interactions} interactions`;
      userSelect.appendChild(opt);
    }
    usersLoaded = true;
  } catch {
    userSelect.innerHTML = '<option value="">No model loaded</option>';
    usersLoaded = false;
  }
}

/* ------------------------------------------------------------- rendering */
function resultRow(opts) {
  const { rank, title, sub, value, ratio, actionLabel, onAction, delay } = opts;
  const li = document.createElement("li");
  li.className = "row";
  li.style.animationDelay = `${delay}ms`;

  const r = document.createElement("div");
  r.className = "rank";
  r.textContent = rank;

  const main = document.createElement("div");
  main.className = "row-main";
  const t = document.createElement("div");
  t.className = "row-title";
  t.textContent = title;
  const s = document.createElement("div");
  s.className = "row-sub";
  s.textContent = sub;
  if (typeof ratio === "number") {
    const track = document.createElement("div");
    track.className = "score-track";
    const fill = document.createElement("div");
    fill.className = "score-fill";
    track.appendChild(fill);
    s.appendChild(track);
    requestAnimationFrame(() =>
      setTimeout(() => { fill.style.width = `${Math.max(2, ratio * 100)}%`; }, delay + 40));
  }
  main.append(t, s);

  const right = document.createElement("div");
  if (value !== undefined) {
    const v = document.createElement("div");
    v.className = "row-score";
    v.textContent = value;
    right.appendChild(v);
  }
  if (onAction) {
    const b = document.createElement("button");
    b.className = "row-action";
    b.textContent = actionLabel;
    b.addEventListener("click", onAction);
    right.appendChild(b);
  }

  li.append(r, main, right);
  return li;
}

/* ------------------------------------------------------- recommendations */
async function getRecommendations(userIdx) {
  const idx = userIdx !== undefined ? userIdx : userSelect.value;
  if (idx === "" || idx === null) return;
  const k = topkInput.value || 10;

  setLoading(recommendBtn, true);
  try {
    const res = await fetch(`/api/recommend/${idx}?k=${k}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "request failed");

    const scores = data.items.map((i) => i.score);
    const lo = Math.min(...scores), hi = Math.max(...scores);
    const span = hi - lo || 1;

    results.innerHTML = "";
    data.items.forEach((item, i) => {
      results.appendChild(resultRow({
        rank: i + 1,
        title: item.title,
        sub: `id ${item.asin}`,
        value: item.score.toFixed(3),
        ratio: 0.25 + 0.75 * ((item.score - lo) / span),
        actionLabel: "Similar",
        onAction: () => showSimilar(item.item_idx),
        delay: i * 35,
      }));
    });

    recMeta.innerHTML = "";
    [["User", `#${data.user_idx}`], ["History", `${data.n_seen} items`],
     ["Returned", `${data.items.length}`]].forEach(([l, v]) => {
      const c = document.createElement("span");
      c.className = "chip";
      c.innerHTML = `${l} <strong>${v}</strong>`;
      recMeta.appendChild(c);
    });
    recMeta.classList.remove("hidden");
    emptyState.classList.add("hidden");
    results.classList.remove("hidden");
    loadHistory(data.user_idx);
  } catch (e) {
    emptyState.innerHTML = `<p>Error: ${e.message}</p>`;
    emptyState.classList.remove("hidden");
    results.classList.add("hidden");
    recMeta.classList.add("hidden");
  } finally {
    setLoading(recommendBtn, false);
  }
}

/* Showing the user's existing library next to the predictions is what makes the
   demo legible: you can see the taste the model picked up on, and confirm it
   never recommends something already owned. */
async function loadHistory(userIdx) {
  try {
    const data = await (await fetch(`/api/user/${userIdx}/history?limit=12`)).json();
    historyList.innerHTML = "";
    if (!data.items.length) { historyPanel.classList.add("hidden"); return; }
    data.items.forEach((it) => {
      const li = document.createElement("li");
      li.className = "tag";
      li.textContent = it.title;
      li.title = `${it.asin} · ${it.popularity} interactions`;
      historyList.appendChild(li);
    });
    if (data.n_seen > data.items.length) {
      const more = document.createElement("li");
      more.className = "tag tag-more";
      more.textContent = `+${data.n_seen - data.items.length} more`;
      historyList.appendChild(more);
    }
    historyPanel.classList.remove("hidden");
  } catch {
    historyPanel.classList.add("hidden");
  }
}

/* --------------------------------------------------------- item explorer */
async function runSearch() {
  const q = itemSearch.value.trim();
  if (!q) return;
  setLoading(searchBtn, true);
  similarPanel.classList.add("hidden");
  try {
    const data = await (await fetch(`/api/search?q=${encodeURIComponent(q)}&limit=20`)).json();

    if (data.mode === "unavailable") {
      searchNotice.textContent =
        "Text search needs product names, which this dataset doesn't include. " +
        "Enter a numeric item index instead — or use the Similar button on any " +
        "recommendation to explore the embedding space.";
      searchNotice.classList.remove("hidden");
      searchResults.classList.add("hidden");
      itemEmpty.classList.add("hidden");
      return;
    }
    searchNotice.classList.add("hidden");

    if (!data.results.length) {
      itemEmpty.innerHTML = `<p>No item matched “${q}”.</p>`;
      itemEmpty.classList.remove("hidden");
      searchResults.classList.add("hidden");
      return;
    }

    const maxPop = Math.max(...data.results.map((r) => r.popularity), 1);
    searchResults.innerHTML = "";
    data.results.forEach((item, i) => {
      searchResults.appendChild(resultRow({
        rank: i + 1,
        title: item.title,
        sub: `id ${item.asin} · ${item.popularity} interactions`,
        ratio: item.popularity / maxPop,
        actionLabel: "Similar",
        onAction: () => showSimilar(item.item_idx),
        delay: i * 35,
      }));
    });
    itemEmpty.classList.add("hidden");
    searchResults.classList.remove("hidden");
  } catch (e) {
    searchNotice.textContent = `Error: ${e.message}`;
    searchNotice.classList.remove("hidden");
  } finally {
    setLoading(searchBtn, false);
  }
}

async function showSimilar(itemIdx) {
  try {
    const data = await (await fetch(`/api/similar/${itemIdx}?k=8`)).json();
    similarPanel.innerHTML = "";
    const h = document.createElement("h3");
    h.textContent = `Nearest neighbours of ${data.title}`;
    const p = document.createElement("p");
    p.className = "card-sub";
    p.textContent =
      "Cosine similarity in the learned embedding space — these were initialized " +
      "from MiniLM title vectors, then refined by graph propagation.";
    similarPanel.append(h, p);

    const ol = document.createElement("ol");
    ol.className = "results";
    data.neighbours.forEach((n, i) => {
      ol.appendChild(resultRow({
        rank: i + 1,
        title: n.title,
        sub: `id ${n.asin} · ${n.popularity} interactions`,
        value: n.similarity.toFixed(3),
        ratio: Math.max(0, n.similarity),
        actionLabel: "Explore",
        onAction: () => showSimilar(n.item_idx),
        delay: i * 30,
      }));
    });
    similarPanel.appendChild(ol);
    similarPanel.classList.remove("hidden");
    similarPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (e) {
    console.error(e);
  }
}

/* ---------------------------------------------------------------- wiring */
recommendBtn.addEventListener("click", () => getRecommendations());
searchBtn.addEventListener("click", runSearch);
document.querySelectorAll(".pick").forEach((b) =>
  b.addEventListener("click", () => { itemSearch.value = b.dataset.q; runSearch(); }));
itemSearch.addEventListener("keydown", (e) => { if (e.key === "Enter") runSearch(); });
userSearch.addEventListener("keydown", (e) => { if (e.key === "Enter") jumpToUser(); });
userGo.addEventListener("click", jumpToUser);

function jumpToUser() {
  const v = userSearch.value.trim().replace(/^user_/, "");
  if (!v) return;
  getRecommendations(v);
}

(async function init() {
  const live = await checkHealth();
  if (live) await loadUsers();
  setInterval(async () => {
    const ok = await checkHealth();
    if (ok && !usersLoaded) await loadUsers();
  }, 15000);
})();
