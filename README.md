# LightGCN + NLP + APPNP Recommendation System

> Graph-based recommendation system with NLP feature enrichment and APPNP oversmoothing solution on Amazon Reviews 2023

---

## 🚀 Live Demo

An interactive dashboard serving the trained model is in **[`dashboard/`](dashboard/)**.
Pick a user, see what they own, and watch the model recommend real products in
real time.

> ### 👉 **[https://lightgcn-nlp-appnp-recommendation.onrender.com](https://lightgcn-nlp-appnp-recommendation.onrender.com)**
>
> _Hosted on Render's free tier, so the first request after a quiet period takes
> ~50 seconds to wake the service. Everything after that is instant._

```
Sega Dreamcast collector          ->   model recommends
  Jet Grind Radio                      Final Fantasy X          46.44
  Sonic Adventure                      Kingdom Hearts           45.34
  Crazy Taxi                           PlayStation 2 Console    41.88
  Tony Hawk's Pro Skater 2             Final Fantasy IX         39.27
  Marvel vs Capcom                     Grand Theft Auto 3       38.97
```

**Features**
- Live top-K recommendations for any of the 94,762 users, with score bars
- Product search by name across all 25,612 items
- Embedding-space neighbours — click any product to see what the model
  considers similar, and keep walking the graph
- Benchmark chart comparing this run against every 7-layer variant

**Reproduced result:** retraining from scratch reached **Recall@20 = 0.0988**
against the **0.0973** reported below — the pipeline reproduces the paper.

Getting it running takes about five minutes; see
**[`dashboard/STEP_BY_STEP.md`](dashboard/STEP_BY_STEP.md)** for click-by-click
instructions, or [`dashboard/README.md`](dashboard/README.md) for the technical
detail.

### A note on the artifacts

No trained checkpoint survived the original Kaggle sessions, so the model was
retrained from scratch. Two findings came out of that, both now fixed here:

1. `nlp_train.py` and `nlp_appnp_train.py` printed `[SAVED]` without ever
   calling `torch.save()` — the checkpoint was never written. **Fixed.**
2. The dataset is index-only, so the demo initially showed `Item #21736`. The
   index → `parent_asin` mapping was recovered by matching per-item interaction
   counts against the official Amazon Reviews 2023 5-core benchmark
   (25,612/25,612 exact, versus ~4.6% for every other ordering), then joined to
   the category metadata for titles — 100% matched. See
   [`dashboard/training/recover_item_mapping.py`](dashboard/training/recover_item_mapping.py).

---

## 🔍 Overview

This project investigates the **oversmoothing problem** in deep Graph Neural Networks for recommendation and proposes **LightGCN + NLP + APPNP** — a combined model that integrates semantic NLP initialization with oversmoothing-resistant graph propagation.

Conducted as part of **IIT (ISM) Dhanbad Summer Research Internship Programme (SRIP) 2026**.

---

## 📊 Datasets

| Property | Video Games | Software |
|---|---|---|
| Users | 94,762 | 146,396 |
| Items | 25,612 | 17,591 |
| Interactions | 814,586 | 1,130,444 |
| Sparsity | 0.0336% | 0.0496% |

Source: [Amazon Reviews 2023](https://arxiv.org/abs/2403.03952)

---

## 🏆 Results (Recall@20)

| Model | Video Games | Software |
|---|---|---|
| MF | 0.0029 | 0.0432 |
| NGCF (3L) | 0.0800 | 0.1943 |
| LightGCN (3L) | 0.1033 | 0.2081 |
| LightGCN + NLP (3L) | 0.1046 | 0.2081 |
| LightGCN (7L) | 0.0924 | 0.1953 |
| LightGCN + JK-Net Skip (7L) | 0.0616 | 0.1730 |
| LightGCN + Residual (7L) | 0.0905 | 0.1952 |
| LightGCN + APPNP (7L) | 0.0966 | 0.1990 |
| **LightGCN + NLP + APPNP (7L)** | **0.0973** | **0.2047** |

---

## 🧠 Key Findings

- **Graph structure is essential** — LightGCN outperforms MF by ~35x on Video Games
- **Simpler is better** — LightGCN consistently outperforms NGCF
- **Oversmoothing confirmed** — 7 layers drops performance by 10.6% (VG) and 6.1% (SW)
- **APPNP is best fix** — consistent recovery across both datasets
- **NLP helps sparse datasets** — +1.3% on Video Games, neutral on denser Software
- **NLP + APPNP = best deep model** on both datasets

---

## 🛠️ Model Architecture

![Model Architecture](model_architecture.png)

---

## 📈 Results Visualization

![Video Games Results](vg_results.png)
![Software Results](sw_results.png)

---

## 📁 Repository Structure
├── nlp_train.py              # NLP-initialized LightGCN training script

├── nlp_appnp_train.py        # NLP + APPNP training script

├── dataset_analysis.png      # Dataset comparison visualization

├── model_architecture.png    # Proposed model architecture diagram

├── vg_results.png            # Video Games results chart

├── sw_results.png            # Software results chart

└── results_comparison.png    # Combined results comparison

---

## ⚙️ Setup & Usage

```bash
# Clone LightGCN repository
git clone https://github.com/gusye1234/LightGCN-PyTorch.git

# Install dependencies
pip install torch numpy gdown sentence-transformers tensorboardX

# Run NLP + APPNP training
python nlp_appnp_train.py --dataset="amazon-software" --model="lgn" \
  --layer=7 --epochs=70 --topks="[20]" --recdim=64 --tensorboard=0
```

---

## 🔬 Oversmoothing Solutions Compared

| Solution | VG Recall@20 | SW Recall@20 | Verdict |
|---|---|---|---|
| LightGCN 7L (baseline) | 0.0924 | 0.1953 | Reference |
| JK-Net Skip | 0.0616 | 0.1730 | ❌ Worst |
| Residual | 0.0905 | 0.1952 | ⚠️ Marginal |
| **APPNP** | **0.0966** | **0.1990** | ✅ Best |

---

## 🧰 Tech Stack

- **Framework:** PyTorch
- **NLP Model:** all-MiniLM-L6-v2 (Sentence Transformers)
- **Training Platform:** Google Colab + Kaggle (Tesla T4 GPU)
- **Language:** Python

---

## 📚 References

1. He et al. LightGCN SIGIR'20 — https://doi.org/10.1145/3397271.3401063
2. Wang et al. NGCF SIGIR'19 — https://doi.org/10.1145/3331184.3331267
3. Klicpera et al. APPNP ICLR'19 — https://arxiv.org/abs/1810.05997
4. Hou et al. Amazon Reviews 2023 — https://arxiv.org/abs/2403.03952

---

## 👤 Author

**Harsh Kumar Singh**
NIAMT Ranchi | IIT (ISM) Dhanbad SRIP 2026
