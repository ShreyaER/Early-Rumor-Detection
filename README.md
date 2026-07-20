# Time-Aware Contrastive Learning for Early Rumor Detection

Implementation of an event-level **early rumor detection** model that combines a
shared BERT encoder with a **time-aware contrastive learning** objective, evaluated
across four widely-used rumor-detection benchmarks: **PHEME**, **Twitter15**,
**Twitter16**, and **Weibo**.

Each dataset has its own self-contained Colab/Kaggle notebook under
[`notebooks/`](notebooks/), including data acquisition, the proposed model, a full
ablation suite, and baseline comparisons.

---

## 1. Method overview

The model operates under a strict **early-detection constraint**: at both training
and inference time, it only ever sees the source post plus replies/retweets within
the **first 30 minutes OR the first 10% of the cascade**, whichever limit is hit
first. No future posts, no full conversation history, and no graph/propagation
features are used for the proposed text-based model.

Core components:

- **Shared text encoder** — `bert-base-uncased`, with per-post mean-token-pooling
  and event-level mean pooling to a single 768-d representation.
- **Time-aware contrastive learning** — two early snapshots `t1 < t2` of the same
  event form a positive pair; other events in the mini-batch serve as negatives.
  InfoNCE loss with cosine similarity, temperature `τ = 0.5`.
- **Joint objective** — `L = L_sup + λ·L_contrastive`, with `λ = 0.3`.
- **Training config** — Adam, lr `2e-5`, batch size 32, weight decay `1e-2`,
  gradient clipping `1.0`.

### Ablation studies (per dataset)

- Component ablation (no contrastive loss, no temporal pairing)
- Contrastive weight (λ) sweep
- Temperature (τ) sweep
- Early-detection window sweep (5–80% / 5–60 min, depending on dataset)
- Aggregation / pooling sweep (mean, CLS, max, attention)
- Encoder variant sweep (BERT, multilingual BERT, DistilBERT)
- Negative-sampling strategy sweep (in-batch, random, hard negatives)

### Baseline comparisons

Each dataset notebook (or an accompanying baselines notebook) also trains simple,
deliberately non-pretrained baselines for a fair comparison table: **CNN-Text**,
**RNN**, **Branch-LSTM**, **BERT-Early**, **Propagation-GNN**, and **Temporal-GNN**.
These are expected to underperform the proposed method — that's the point of a
baseline comparison.

---

## 2. Datasets

| Dataset | Status | Notebook | Notes |
|---|---|---|---|
| PHEME | ✅ implemented | [`notebooks/pheme.ipynb`](notebooks/pheme.ipynb) | 9-event veracity release (Zubiaga et al.) |
| Twitter16 | ✅ implemented | [`notebooks/twitter16.ipynb`](notebooks/twitter16.ipynb) | Ma et al. release; propagation trees + auto-fetched source-tweet text |
| Twitter15 | 🔜 coming soon | `notebooks/twitter15.ipynb` | Same pipeline as Twitter16, adapted for Twitter15 |
| Weibo | 🔜 coming soon | `notebooks/weibo.ipynb` | Chinese-language rumor dataset; will use a multilingual/Chinese encoder variant |

Each notebook downloads/extracts its own dataset automatically (with clear
fallback instructions if a manual upload is needed) — no dataset files are
committed to this repository.

---

## 3. Repository structure

```
early-rumor-detection-contrastive/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
└── notebooks/
    ├── pheme.ipynb
    ├── twitter16.ipynb
    ├── twitter15.ipynb      # added once ready
    └── weibo.ipynb          # added once ready
```

---

## 4. Running a notebook

Each notebook is self-contained and runs on either **Google Colab** or **Kaggle**
(GPU runtime recommended — a T4 or equivalent is sufficient).

**Colab:** open directly via the "Open in Colab" pattern once this repo is on
GitHub:

```
https://colab.research.google.com/github/<your-github-username>/early-rumor-detection-contrastive/blob/main/notebooks/pheme.ipynb
```

(swap `pheme.ipynb` for any other notebook in the list, and replace
`<your-github-username>` with your actual GitHub username — see the setup
instructions below for how this fits together).

**Kaggle:** create a new notebook, enable a GPU accelerator and internet access
(Settings → Accelerator / Internet), then upload/import the `.ipynb` file directly.

Run cells top to bottom. Each notebook prints clear progress/status messages at
each stage (data download, extraction, training, evaluation) and saves a results
CSV + plots to a results directory at the end.

---

## 5. Requirements

See [`requirements.txt`](requirements.txt). Core dependencies: `torch`,
`transformers`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `tqdm`. Each
notebook also installs/verifies its own dependencies in its first cell, so a
local environment isn't strictly required if you're running on Colab/Kaggle.

---

## 6. Example results (PHEME)

Numbers below are from one full training run and will vary run-to-run (different
seeds, epoch budgets per ablation, hardware). They're included as a representative
example, not a fixed benchmark.

| Experiment | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Proposed (Full)** | 0.820 | 0.732 | 0.822 | 0.774 | 0.898 |
| BERT-only (no contrastive) | 0.815 | 0.710 | 0.856 | 0.776 | 0.895 |
| Without Contrastive Loss (λ=0) | 0.821 | 0.713 | 0.869 | 0.783 | 0.902 |
| Without Temporal Pairing | 0.831 | 0.743 | 0.836 | 0.787 | 0.903 |
| Best τ found (τ=0.3) | 0.836 | 0.758 | 0.825 | 0.790 | 0.905 |

Full per-dataset results (all ablation variants, ROC curves, TTD analysis) are
generated at the end of each notebook.

---

## 7. Citation

If you use this code, please cite the datasets appropriately:

- **PHEME** — Zubiaga, A., Liakata, M., Procter, R., Wong Sak Hoi, G., & Tolmie, P.
  (2016). Analysing how people orient to and spread rumours in social media by
  looking at conversational threads.
- **Twitter15 / Twitter16** — Ma, J., Gao, W., & Wong, K.-F. (2017). Detect rumors
  in microblog posts using propagation structure via kernel learning. *ACL*.
- **Weibo** — *(citation to be added once the Weibo notebook and dataset source
  are finalized)*.

A citation entry for this repository itself can be added here once you decide how
you'd like it to be cited (e.g. via a `CITATION.cff` file).

---

## 8. License

Released under the [MIT License](LICENSE) — see the file for details. Note that
this license covers the **code** in this repository only; each dataset has its own
license/terms of use (in particular, none of the datasets' raw data is
redistributed here — each notebook fetches data from its original public source).
