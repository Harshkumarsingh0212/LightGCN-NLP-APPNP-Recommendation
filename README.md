# LightGCN + NLP + APPNP Recommendation System

> Graph-based recommendation system with NLP feature enrichment and APPNP oversmoothing solution on Amazon Reviews 2023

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
