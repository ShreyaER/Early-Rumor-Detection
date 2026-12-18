# Time-Aware Contrastive Learning for Early Rumor Detection

Code, notebooks, result tables and figures for the manuscript
*"Aligning Early and Late Representations: A Contrastive Approach to Early Rumor Detection"*
(Nair L.S. et al., revised version).

The model is an event-level text classifier: a shared BERT encoder embeds the source post and the
replies or retweets observed so far, and a time-aware contrastive (InfoNCE) term pulls together two
observations of the same event taken at different times. It is evaluated on **Twitter15**,
**Twitter16**, **PHEME** and **Weibo** under one strictly causal protocol.

> The first submission used a "first 30 minutes or first 10% of replies" rule. That rule needs the
> final reply count, so it is not causal; it has been removed, every dataset has been rerun, and the
> first-submission notebooks are kept only for reference in [`archive/first_submission/`](archive/first_submission/).

---

## 1. Evaluation protocol (all datasets, all methods)

| Item | Setting |
|---|---|
| Observation at time *t* | source post + every reply/retweet with timestamp ≤ *t*; the final reply count is never used |
| Window / checkpoints | *W* = 30 min; predictions at 1, 2, 5, 10, 15, 20 and 30 min |
| Reply cap | at most 30 replies read (Weibo also with 10) |
| Time to detection (TTD) | first TTD: first checkpoint with a correct prediction; stable TTD: first checkpoint from which the prediction stays correct until 30 min; undetected events get 30 min; detection coverage is reported alongside |
| Fixed-*k* rule | robustness check with only the first *k* replies |
| Stability | prediction flip rate and representation drift between 5, 10, 20 and 30 min |
| Label-free commitment | commit at the first checkpoint with confidence ≥ 0.90 |
| Statistics | three training seeds; paired permutation (or bootstrap) tests over test events, Holm-corrected; seed-level paired *t* tests |

Compared variants: source-only BERT, BERT-Early, λ = 0 (no contrastive term), the model without
temporal pairing, and the proposed model (λ = 0.3, τ = 0.5); baselines trained from scratch:
CNN-Text, RNN (GRU), Branch-LSTM, Propagation-GNN, Temporal-GNN.

## 2. Main results (rumor-class F1, mean of three seeds, 30 min)

| | Twitter15 | Twitter16 | PHEME | Weibo (30 replies) |
|---|---|---|---|---|
| BERT (source only) | 0.919 | 0.932 | 0.819 | 0.901 |
| BERT-Early | 0.928 | 0.924 | 0.784 | 0.903 |
| λ = 0 | 0.924 | 0.924 | 0.786 | 0.921 |
| Without temporal pairing | 0.919 | 0.943 | 0.799 | 0.930 |
| Proposed | 0.925 | 0.938 | 0.783 | 0.933 |

In short:

- **Weibo:** the proposed model is better than source-only BERT and BERT-Early. Most of that gain
  comes from training on several observation times (λ = 0). The extra gain from the contrastive
  term (+0.012) is not significant after correction.
- **Twitter15 and Twitter16** (no reply text in the public releases): no BERT variant differs
  significantly from source-only BERT.
- **PHEME:** source-only BERT is numerically the most accurate model. The models that read replies
  detect events earlier, but they become less accurate as replies arrive.
- **The contrastive term:** it gives no significant gain in F1 or detection time on any dataset.

Full tables, tests and discussion are in the manuscript and in
[`REVISION_EXPERIMENTS.md`](REVISION_EXPERIMENTS.md).

## 3. Repository structure

```
README.md
REVISION_EXPERIMENTS.md        how every reported number was produced, file by file
requirements.txt
code/
  revision_experiments.py      Twitter15 pipeline (causal protocol, all BERT variants)
  analyze_results.py           aggregates the Twitter15 JSON/NPZ outputs
  audit_csv.py                 checks for duplicated rows / constant TTDs (used on the first-submission tables)
  pheme_analysis.py            PHEME tables and tests from the per-run .npz files
  make_figs.py                 Figures 1-3 of the manuscript (all four datasets)
  colab_verify_and_package.py  re-checks the Twitter15/Weibo values against the saved results
notebooks/
  twitter15_baselines_and_tests.py         source-only BERT, baselines, tests, sensitivity (Colab cells)
  weibo_pipeline.py, weibo_recompute.py    Weibo training (30 and 10 replies) and evaluation
  twitter16_pipeline.ipynb                 Twitter16, all variants, baselines and sensitivity
  pheme_part1 ... pheme_part4 (.ipynb)     PHEME, run in four parts
  pheme_twitter16_visualisation.ipynb      recomputes all Twitter16/PHEME metrics and draws figures
results/
  twitter15/  weibo/  twitter16/  pheme/  combined/
figures/                       fig_ttd_decomposition, fig_f1_vs_time, fig_forest (PDF and PNG)
archive/first_submission/      notebooks of the first submission (not used in the revised paper)
```

Per-run predictions: Twitter15 in `results/twitter15/` (`.npz`); Twitter16 and PHEME
(`raw_predictions_twitter16_pheme.zip`, `.npz`) and Weibo (`raw_predictions_weibo.zip`, `.pkl`) attached to
the GitHub release **revision-1**.

## 4. Data

The datasets are not redistributed; download them from their original releases:

- **Twitter15 / Twitter16**: Ma, Gao & Wong (2017), *Detect rumors in microblog posts using propagation structure via kernel learning*, ACL (`label.txt`, `source_tweets.txt`, `tree/`).
- **PHEME**: Zubiaga et al. (2016), *Analysing how people orient to and spread rumours in social media by looking at conversational threads*, PLoS ONE (`all-rnr-annotated-threads`).
- **Weibo**: Ma et al. (2016), *Detecting rumors from microblogs with recurrent neural networks*, IJCAI.

Label mapping: Twitter15/16 true, false and unverified → rumor, non-rumor → non-rumor; PHEME
rumours / non-rumours; Weibo binary labels as released.

## 5. Running

All experiments were run on Google Colab with a single GPU (T4 or better). Install the
requirements, set the data paths at the top of each notebook or script, and run the cells in order.
[`REVISION_EXPERIMENTS.md`](REVISION_EXPERIMENTS.md) gives the exact commands, settings, seeds and
the output file behind each table.

## 6. License

Code released under the [MIT License](LICENSE). The license covers the code only; each dataset has
its own terms of use.
