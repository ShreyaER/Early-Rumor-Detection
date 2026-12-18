# Experiments for the revision (causal protocol): Twitter15, Weibo, Twitter16, PHEME

This document describes how the results in the revised manuscript *"Aligning Early and Late Representations: A Contrastive Approach to Early Rumor Detection"* were produced, and which file holds each reported number. Sections 1–7 cover Twitter15 and Weibo; section 8 covers Twitter16 and PHEME, which were rerun under the same causal protocol.

Weibo is reported in **one** configuration. Runs made with any other Weibo schedule are not used in the paper (see [Files not used in the paper](#files-not-used-in-the-paper)).

---

## 1. Evaluation protocol (both datasets)

| Item | Setting |
|---|---|
| Observation at time *t* | source post + every reply/retweet with timestamp ≤ *t*; the final reply count is never used |
| Window | *W* = 30 min |
| Checkpoints | 1, 2, 5, 10, 15, 20, 30 min (no *t* = 0) |
| Reply cap | first 30 replies with text (Weibo also reported with 10); Twitter15: retweets up to *t* summarised in a descriptor |
| First TTD | earliest checkpoint with a correct prediction; undetected events get 30 min |
| Stable TTD | earliest checkpoint from which the prediction stays correct until 30 min; undetected events get 30 min |
| Coverage | fraction of test events detected (first / stable) |
| Fixed-*k* rule | first *k* replies, *k* ∈ {1, 3, 5, 10}; events with fewer replies use their last prediction |
| Stability | flip rate and representation drift between 5, 10, 20 and 30 min; drift normalised by the mean distance between different events |
| Label-free commitment | commit at the first checkpoint with confidence max(p, 1−p) ≥ 0.90, otherwise at 30 min |
| Test events | identical for every method on a dataset (Twitter15: 298; Weibo: 932) |

## 2. Data

| Dataset | Source release | Layout expected by the code | Labels |
|---|---|---|---|
| Twitter15 | Ma et al. (2017) release | `label.txt`, `source_tweets.txt`, `tree/` | true, false, unverified → rumor (1,116); non-rumor (374) |
| Weibo | Ma et al. (2016) | `events.txt` (tokens `eid:<id>`, `label:<0/1>`) + one zip of `<eid>.json` | binary (2,313 rumor, 2,351 non-rumor) |

Notes:
- The public Twitter15 trees contain retweet users, delays and tree structure but **no reply text**. The Twitter15 observation is the source text followed by a `[structure]` descriptor (number of retweets, mean/max delay, mean/max depth) built only from retweets observed up to *t*.
- On Weibo, bare reposts without text (27.3% of replies, e.g. "转发微博") are skipped; one record with a negative delay is dropped.
- The datasets are not redistributed here; download them from their original releases.

## 3. Splits and seeds

| Dataset | Split | Train / Val / Test | Test rumor / non-rumor | Training seeds |
|---|---|---|---|---|
| Twitter15 | seeded shuffle (`random.Random(42)`), 70/10/20 | 1043 / 149 / 298 | 223 / 75 | 42, 43, 44 |
| Weibo | stratified (`train_test_split`, `random_state=42`), 70/10/20 | 3266 / 466 / 932 | 462 / 470 | 42, 123, 2024 |

The split is fixed; only the training seed changes. The Twitter15 test IDs are in `results/twitter15/twitter15_test_ids.txt` and the Weibo split in `results/weibo/split_ids.json`.

## 4. Training settings

| | Twitter15 | Weibo |
|---|---|---|
| Encoder | `bert-base-uncased` | `bert-base-multilingual-cased` |
| Input | one text (source + descriptor), ≤ 256 tokens, token mean pooling | each post ≤ 64 tokens, token mean pooling per post, then mean over posts |
| Optimiser | AdamW, lr 2e-5, wd 1e-2, grad clip 1.0, linear schedule with 6% warm-up | AdamW, lr 2e-5, wd 1e-2, grad clip 1.0 |
| Batch / epochs | 32 / 20, best epoch by validation rumor-class F1 at 30 min | 16 / ≤ 5, early stopping on validation macro-F1 at 30 min (patience 2) |
| Loss weighting | rumor-class BCE term × N₀/N₁ (263/780 ≈ 0.34) | none |
| λ, τ | 0.3, 0.5 | 0.3, 0.5 |
| Training observation times | anchor *s* ∈ {5, 10, 15, 20, 30} min; supervised loss on *s* | two times *t₁* < *t₂* from {5, 10, 20, 30} min; supervised loss on *t₁* |
| Positive of the contrastive term | snapshot at 2*s* (≤ 60 min, training only) | snapshot at *t₂* |

### Variants

| Variant | Twitter15 | Weibo |
|---|---|---|
| BERT (source only) | source post only, no descriptor | source post only |
| BERT-Early | supervised loss, random observation times | supervised loss, 30-min snapshot only |
| λ = 0 | proposed sampling, contrastive weight 0 (same objective as BERT-Early here: seed-noise control) | proposed sampling and schedule, contrastive weight 0 |
| Without temporal pairing | positive = random half of the retweets of the same snapshot | positive = same snapshot encoded again (dropout views only) |
| Proposed | supervised + 0.3 × InfoNCE(anchor, later snapshot) | supervised + 0.3 × InfoNCE(*t₁*, *t₂*) |

### Baselines trained from scratch

- **Twitter15**: CNN-Text, LSTM, Branch-LSTM, Propagation-GNN, Temporal-GNN; 20 epochs, same class weighting, all 1,192 non-test events, final epoch, seeds 42/43/44, evaluated once at 30 min (TTD not defined; coverage = accuracy at 30 min). Graph models also receive the source-post embedding at every node.
- **Weibo**: CNN-Text, GRU, Branch-LSTM, Propagation-GNN, Temporal-GNN; Adam (lr 1e-3, wd 1e-4), batch 32, ≤ 30 epochs, patience 5; same split and seeds as the BERT variants; evaluated at every checkpoint.

## 5. How to reproduce

Install: `pip install torch transformers scikit-learn scipy numpy pandas`. All runs were made on a single Colab GPU.

### Twitter15

```bash
# BERT-Early, proposed, without temporal pairing, lambda=0 (three seeds each)
python code/revision_experiments.py --dataset twitter15 --data-dir DATA/twitter15 --out-dir runs \
       --methods bert_early proposed no_temporal_pairing lambda0 --seeds 42 43 44

# sensitivity (one folder per setting)
python code/revision_experiments.py --dataset twitter15 --data-dir DATA/twitter15 \
       --out-dir runs_sens/lam0.1 --methods proposed --lam 0.1 --seeds 42 43 44
#   repeat with --lam 0.5, --lam 1.0, --tau 0.1, --tau 0.3, --tau 1.0

# aggregate
python code/analyze_results.py --runs runs --out analysis
```

Source-only BERT is the `bert_early` method with the retweet descriptor switched off (block 2 of `notebooks/twitter15_baselines_and_tests.py`):

```python
import revision_experiments as rx
rx.descriptor = lambda times, depths: ''      # observation = source post only
sys.argv = ['rx', '--dataset', 'twitter15', '--data-dir', T15, '--out-dir', 'runs_sourceonly',
            '--methods', 'bert_early', '--seeds', '42', '43', '44']
rx.main()
```

The from-scratch baselines, the paired permutation tests (5,000 resamples, Holm within each family) and the sensitivity/observation-time tables are produced by `notebooks/twitter15_baselines_and_tests.py` (one block per Colab cell, run in order).

Each run writes `<out-dir>/twitter15/<method>_seed<S>.json` (metrics) and `.npz` (`P`: probabilities per test event and checkpoint, `y`: labels, `NOBS`: observed replies, `PK`: fixed-*k* probabilities).

### Weibo

Weibo is run with `notebooks/weibo_pipeline.py` and evaluated with `notebooks/weibo_recompute.py`:

1. Set `DATA_DIR`, keep the settings cell as is (`MAX_LEN=64, BATCH=16, EPOCHS=5, PATIENCE=2, SEEDS=[42,123,2024], SPLIT_SEED=42, W=30, OBS_TIMES=[5,10,20,30]`).
2. Run with `MAX_REPLIES = 30` (writes `runs_<hash>/` with one `.pkl` per method and seed, plus `report.txt` and `split_ids.json`).
3. Run again with `MAX_REPLIES = 10`.
4. Run `notebooks/weibo_recompute.py`, which re-evaluates every saved model on the common checkpoints 1–30 min and writes `weiboA_30.csv`, `weiboA_10.csv` and `weiboA_tests.csv` (paired bootstrap, 1,000 resamples, Holm over 46 comparisons). In this repository they are stored as `results/weibo/weibo_30.csv`, `weibo_10.csv` and `weibo_tests.csv`; these are the only Weibo results used in the paper.

Each `.pkl` holds `probs` (one array per test event with the probability after each visible post), `reps` (event representation at 5/10/20/30 min) and `val_f1`.

## 6. Where each reported number comes from

| Manuscript table | Twitter15 | Weibo |
|---|---|---|
| Data split | `results/twitter15/runs/twitter15/run_log.txt` (`SPLIT` lines) | `results/weibo/reply30/report.txt` |
| Performance / mean ± std | `results/twitter15/runs/twitter15/*_seed*.json` | `results/weibo/reply30/report.txt`, `weibo_30.csv` |
| Baseline comparison | `results/twitter15/twitter15_baselines_matched.json`, `results/twitter15/analysis/twitter15_baseline_tests.csv` | `weibo_30.csv` |
| Component ablation | `results/twitter15/runs/` + `results/twitter15/runs_sourceonly/` | `weibo_30.csv` |
| Paired tests | `results/twitter15/analysis/twitter15_tests.csv`, `.../twitter15_vs_sourceonly.csv` | `weibo_tests.csv` |
| Fixed-*k* | `count_rule_f1` in the JSONs | `reply30/report.txt` |
| F1 by observation time | `by_checkpoint` in the JSONs | – |
| 30 / 10 replies | – | `weibo_30.csv`, `weibo_10.csv` |
| Stability | `stability` in the JSONs | `weibo_30.csv`, `weibo_10.csv`, `reply30/report.txt` (drift columns) |
| Label-free commitment | `commit` in the JSONs | `weibo_30.csv` |
| Sensitivity (λ, τ) | `results/twitter15/runs_sens/*/twitter15/` | not run on Weibo |

### Headline results

| | Twitter15 rumor-F1 / macro-F1 | Weibo F1 (30 replies) | Weibo F1 (10 replies) |
|---|---|---|---|
| BERT (source only) | 0.919 / 0.810 | 0.901 | 0.901 |
| BERT-Early | 0.928 / 0.844 | 0.903 | 0.911 |
| λ = 0 | 0.924 / 0.845 | 0.921 | 0.909 |
| Without temporal pairing | 0.919 / 0.833 | 0.930 | 0.909 |
| Proposed | 0.925 / 0.843 | 0.933 | 0.909 |

Twitter15: no BERT variant differs significantly from another or from source-only BERT (Holm-adjusted p ≥ 0.68). Weibo, 30 replies: the proposed model exceeds source-only BERT and BERT-Early (Holm-adjusted p < 0.05); its gain over λ = 0 (+0.012, p = 0.010) is not significant after correction; no difference from the variant without temporal pairing.

## 7. Repository layout

```
code/        revision_experiments.py, analyze_results.py, audit_csv.py, pheme_analysis.py, make_figs.py, colab_verify_and_package.py
notebooks/   twitter15_baselines_and_tests.py, weibo_pipeline.py, weibo_recompute.py,
             twitter16_pipeline.ipynb, pheme_part1..part4 (.ipynb), pheme_twitter16_visualisation.ipynb
results/
  twitter15/  runs/ runs_sourceonly/ runs_sens/ (JSON + NPZ per run), twitter15_baselines_matched.json,
              twitter15_test_ids.txt, analysis/ (twitter15_tests.csv, twitter15_baseline_tests.csv, twitter15_vs_sourceonly.csv)
  weibo/      reply30/report.txt, reply10/report.txt, split_ids.json (identical for both budgets),
              weibo_30.csv, weibo_10.csv, weibo_tests.csv
  twitter16/  report.txt, table*.csv, latex_tables.tex
  pheme/      pheme_all_metrics.csv, pheme_event_tests.csv, pheme_seed_ttests.csv
  combined/   all_runs_combined.csv, summary_table.csv (Twitter16 + PHEME, every run)
figures/     Figures 1-3 of the manuscript (PDF, PNG 300 dpi)
archive/first_submission/   notebooks of the first submission, not used in the revised paper
```

The Colab cells exported as `.py` files keep the Google Drive paths that were used; set them to your own folders before running.

---

## 8. Twitter16 and PHEME

Both datasets use the protocol of section 1 (observation = source + every response with timestamp ≤ t; checkpoints 1, 2, 5, 10, 15, 20, 30 min; cap 30 min; first/stable TTD with coverage; label-free commitment; flips and drift between 5, 10, 20, 30 min).

| | Twitter16 | PHEME |
|---|---|---|
| Notebook | `notebooks/twitter16_pipeline.ipynb` (Colab "Twitter16_revision_pipeline_v2") | `notebooks/pheme_part1_proposed_vs_bert_early.ipynb`, `..._part2_component_ablation`, `..._part3a_lambda_sweep`, `..._part3b1_tau_0.1_0.3`, `..._part3b2_tau_0.7_1.0`, `..._part4_design_choices_and_baselines` |
| Data | `rumdetect2017.zip` (`twitter16/label.txt`, `source_tweets.txt`, `tree/`) | `PHEME_veracity.tar.bz2` (`all-rnr-annotated-threads`) |
| Labels | true/false/unverified → rumor (613), non-rumor (205) | rumours (2,402) / non-rumours (4,023) |
| Split | stratified 70/15/15, seed 42: 572/123/123 (test 92 rumor / 31 non-rumor) | stratified 70/15/15, seed 42: 4,497/964/964 (test 360 / 604) |
| Input | 2 posts: source tweet + retweet descriptor (count, mean/max delay, mean/max depth), 64 tokens each | source + up to 30 replies published so far, 64 tokens per post |
| Optimiser | AdamW, lr 2e-5, wd 1e-2, warm-up 6%, clip 1.0, batch 16, 20 epochs | Adam (L2 1e-2), lr 2e-5, warm-up 6%, clip 1.0, batch 32, 20 epochs |
| Epoch selection | best val rumor-F1 at 30 min | best mean val rumor-F1 at 5/10/20/30 min |
| Class weight | N0/N1 = 143/429 | N0/N1 = 2816/1681 |
| Training times | t1 ~ U(0.3,0.6)·W, t2 ~ U(0.6,1.0)·W; loss on t1 | t1 < t2 from {1,2,5,10,15,20,30}; loss on both views |
| Seeds | 42, 43, 44 (all variants, baselines and λ/τ sweep) | 42, 43, 44 (component ablation, baselines); 42 only (λ/τ sweep, design choices) |
| Outputs | `results.zip`: `report.txt`, `table*.csv`, `latex_tables.tex`, `runs/*.npz` | one zip per part with `*_s<seed>.npz` (`P`: 9 times 1–60 min, `Pk`: k = 0,1,3,5,10,20,30, `H`: representations at 5/10/20/30 min) |

The PHEME tables in the manuscript were computed from the `.npz` files with `code/pheme_analysis.py` (same metric function as the notebooks; paired permutation tests, 5,000 resamples, Holm within each family; bootstrap intervals with labels resampled).

Headline results (rumor-class F1 / macro-F1, mean of three seeds):

| | Twitter16 | PHEME |
|---|---|---|
| Source-only BERT | 0.932 / 0.861 | 0.819 / 0.849 |
| BERT-Early | 0.924 / 0.837 | 0.784 / 0.816 |
| λ = 0 | 0.924 / 0.848 | 0.786 / 0.822 |
| Without temporal pairing | 0.943 / 0.893 | 0.799 / 0.833 |
| Proposed | 0.938 / 0.879 | 0.783 / 0.818 |

No difference among the BERT variants, or between any of them and source-only BERT, is significant after Holm correction on either dataset. The first-submission Twitter16/PHEME rows (window sweep, encoders, aggregation, negative sampling under the 10% rule) are withdrawn; move those files to `archive/`.

## 9. Figures in the manuscript

All three figures cover the four datasets and are drawn only from files in `results/`, so every value in them is also in a manuscript table.

| Figure | File | Drawn from |
|---|---|---|
| Figure 1: decomposition of the mean first TTD | `figures/fig_ttd_decomposition.pdf` | Twitter15 run JSONs (`ttd`), `results/combined/all_runs_combined.csv` (Twitter16, PHEME), `results/weibo/weibo_30.csv` |
| Figure 2: rumor-class F1 as more of the event is observed | `figures/fig_f1_vs_time.pdf` | Twitter15 run JSONs (`by_checkpoint`), `all_runs_combined.csv` (Twitter16, PHEME), Weibo first-*k* table in `results/weibo/reply30/report.txt` |
| Figure 3: paired differences in rumor-class F1 | `figures/fig_forest.pdf` | `results/twitter15/analysis/twitter15_tests.csv` and `twitter15_vs_sourceonly.csv`, `results/twitter16/table_event_level_tests.csv`, `results/pheme/pheme_event_tests.csv`, `results/weibo/weibo_tests.csv` |

Regenerate all three with:

```
python code/make_figs.py results figures
```

`results/combined/all_runs_combined.csv` is exported by `notebooks/pheme_twitter16_visualisation.ipynb`, which recomputes every Twitter16/PHEME metric from the `.npz` prediction files with the same metric function as the experiment notebooks. `results/twitter15/analysis/twitter15_vs_sourceonly.csv` is produced by block 6 of `notebooks/twitter15_baselines_and_tests.py`.

## Raw prediction files

The per-run `.npz` files (Twitter16 `runs/*.npz`; PHEME `*_s<seed>.npz` from parts 1–4) are attached to the GitHub release `revision-1` as `raw_predictions_twitter16_pheme.zip`. The Twitter15 `.npz` files are in `results/twitter15/`. The Weibo `.pkl` files (60 files: 10 methods x 3 seeds x 2 reply budgets) are attached to the same release as `raw_predictions_weibo.zip` (folders `reply30/` and `reply10/`); `notebooks/weibo_recompute.py` reads them. `code/pheme_analysis.py` and the visualisation notebook read them directly.

## Files not used in the paper

`archive/first_submission/` holds the notebooks of the first submission (PHEME, Twitter16, and the Twitter15/Weibo ablation scripts). They use the non-causal "first 30 minutes or first 10% of replies" rule and produced the tables that the reviewers questioned; none of their numbers appear in the revised manuscript. Weibo runs made with any schedule other than the one in section 4 are not included.

## Known limitations

- Twitter15 has no reply text and only 75 non-rumor test events.
- Three training seeds; event-level tests capture test-set sampling, not seed variability.
- On Weibo, BERT-Early is trained on the 30-minute snapshot only; the effect of the contrastive term is measured against λ = 0.
- Sensitivity to λ and τ was measured on Twitter15 and Twitter16 (three seeds per setting) and on PHEME (one seed per setting, descriptive); it was not run on Weibo.
