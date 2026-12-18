"""Draw the three manuscript figures from the files the reported numbers come from.

Fig. A  F1 vs observation time      <- all_runs_combined.csv (visualisation notebook; matches tab:t16_pheme_time)
Fig. B  paired-difference forest     <- Twitter16 table_event_level_tests.csv, PHEME pheme_event_tests.csv
Fig. C  first-TTD decomposition      <- all_runs_combined.csv (ttd_first, cov_first; cap W = 30 min)
"""
import re, sys, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt

RUNS, T16T, PHT, OUT = sys.argv[1:5]
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.linewidth": 0.6,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#191919",
                     "text.color": "#191919", "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "pdf.fonttype": 42})
INK, MUTED = "#191919", "#666666"
K = ["source_only", "bert_early", "no_contrastive", "no_pairing", "proposed"]
LAB = {"source_only": "BERT (source only)", "bert_early": "BERT-Early", "no_contrastive": "λ = 0",
       "no_pairing": "Without temporal pairing", "proposed": "Proposed",
       "cnn_text": "CNN-Text", "rnn": "RNN (GRU)", "branch_lstm": "Branch-LSTM", "prop_gnn": "Propagation-GNN", "temp_gnn": "Temporal-GNN"}
STY = {"source_only": dict(color="#9c9c9c", ls="--", marker="", lw=1.6),
       "bert_early": dict(color="#257de0", ls="-", marker="o", lw=1.6),
       "no_contrastive": dict(color="#00b894", ls="-", marker="s", lw=1.6),
       "no_pairing": dict(color="#f47230", ls="-", marker="^", lw=1.6),
       "proposed": dict(color=INK, ls="-", marker="D", lw=2.0)}
DS = {"t16": "Twitter16 (123 test events)", "ph": "PHEME (964 test events)"}
m = pd.read_csv(RUNS)

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---------------- Fig. A ----------------
T = [1, 2, 5, 10, 15, 20, 30]; xs = np.arange(len(T))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
for ax, ds in zip(axs, ("t16", "ph")):
    for k in K:
        d = m[(m.ds == ds) & (m.key == k)]; mu = d[[f"f1_t{t}" for t in T]].mean().values
        s = STY[k]; ax.plot(xs, mu, color=s["color"], ls=s["ls"], lw=s["lw"], marker=s["marker"], ms=4.5,
                            markeredgecolor="white", markeredgewidth=0.6, label=LAB[k], zorder=3 if k == "proposed" else 2)
    ax.set_xticks(xs); ax.set_xticklabels(T); ax.set_xlabel("observation time (min)"); ax.set_title(DS[ds], loc="left")
    ax.grid(axis="y"); ax.set_axisbelow(True)
axs[0].set_ylabel("rumor-class F1 (mean of 3 seeds)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.07), handlelength=2.2, columnspacing=1.2)
fig.tight_layout(); save(fig, "fig_f1_vs_time")

# ---------------- Fig. B ----------------
NAME = {"proposed": "Proposed", "bert_early": "BERT-Early", "no_contrastive": "λ = 0", "no_pairing": "Without temporal pairing",
        "source_only": "BERT (source only)", "lambda=0": "λ = 0", "No temporal pairing": "Without temporal pairing",
        "Source-only BERT": "BERT (source only)", "Proposed": "Proposed", "BERT-Early": "BERT-Early"}
ORDER = [("proposed", "bert_early"), ("proposed", "no_contrastive"), ("proposed", "no_pairing"), ("no_contrastive", "bert_early"),
         ("no_pairing", "bert_early"), ("no_pairing", "no_contrastive"), ("bert_early", "source_only"), ("no_contrastive", "source_only"),
         ("no_pairing", "source_only"), ("proposed", "source_only")]
def ci(s): a, b = re.findall(r"[-+]?\d*\.\d+", s); return float(a), float(b)
def norm(x): return {"lambda=0": "no_contrastive", "No temporal pairing": "no_pairing", "Source-only BERT": "source_only",
                     "Proposed": "proposed", "BERT-Early": "bert_early"}.get(x.strip(), x.strip())
t16 = pd.read_csv(T16T); ph = pd.read_csv(PHT); R = {}
for _, r in t16.iterrows():
    a, b = [x.strip() for x in r.comparison.split(" - ")]
    R[("t16", a, b)] = dict(f1=(r.dF1, *ci(r.dF1_CI), r.dF1_p_holm), mf1=(r.dMacroF1, *ci(r.dMacroF1_CI), r.dMacroF1_p_holm))
for _, r in ph.iterrows():
    if "Baseline" in r.comparison: continue
    a, b = [norm(x) for x in r.comparison.split(" - ")]
    R[("ph", a, b)] = dict(f1=(r.d_f1, *ci(r.ci_f1), r.p_f1_holm), mf1=(r.d_macro, *ci(r.ci_macro), r.p_macro_holm))
fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.4), sharey=True)
ys = np.arange(len(ORDER))[::-1].astype(float); ys[6:] -= 0.6
for j, ds in enumerate(("t16", "ph")):
    for i, (met, mname) in enumerate((("f1", "Δ rumor-class F1"), ("mf1", "Δ macro-F1"))):
        ax = axs[i, j]; vals = [R[(ds, a, b)][met] for a, b in ORDER]
        for y, (d, lo, hi, p) in zip(ys, vals):
            sig = p < 0.05; c = "#ec4647" if sig else INK
            ax.plot([lo, hi], [y, y], color=c, lw=1.2, solid_capstyle="round"); ax.plot(d, y, "o", color=c, ms=4.5, markeredgecolor="white", markeredgewidth=0.6)
        ax.axvline(0, color=MUTED, lw=0.8); ax.axhline(ys[5] - 0.8, color="#d0d0d0", lw=0.6)
        lim = max(max(abs(v[1]), abs(v[2])) for v in vals) * 1.15; ax.set_xlim(-lim, lim * 1.55)
        for y, (d, lo, hi, p) in zip(ys, vals):
            ax.text(lim * 1.55, y, f"p = {p:.2f}" if p < 0.995 else "p = 1.00", fontsize=6.8, color=MUTED, va="center", ha="right")
        ax.set_title(f"{DS[ds].split(' (')[0]}: {mname}", loc="left"); ax.grid(axis="x"); ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
axs[0, 0].set_yticks(ys); axs[0, 0].set_yticklabels([f"{NAME[a]} − {NAME[b]}" for a, b in ORDER], fontsize=7)
fig.supxlabel("difference with 95% bootstrap CI (positive: first model better); p: paired permutation test, Holm-adjusted within each group", fontsize=7.5, y=0.0)
fig.tight_layout(rect=(0, 0.02, 1, 1)); save(fig, "fig_forest")

# ---------------- Fig. C ----------------
KC = K + ["cnn_text", "rnn", "branch_lstm", "prop_gnn", "temp_gnn"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, ds in zip(axs, ("t16", "ph")):
    d = m[(m.ds == ds) & m.key.isin(KC)].copy(); d["und"] = 30 * (1 - d.cov_first); d["det"] = d.ttd_first - d.und
    g = d.groupby("key")[["det", "und", "ttd_first"]].mean().loc[KC]; x = np.arange(len(KC))
    ax.bar(x, g.det, 0.68, color="#257de0", label="detected events (time of first correct prediction)")
    ax.bar(x, g.und, 0.68, bottom=g.det + 0.06, color="#e3e3e3", edgecolor="#9c9c9c", hatch="////", lw=0.5,
           label="undetected events counted at the 30-min cap")
    for xi, t in zip(x, g.ttd_first): ax.text(xi, t + 0.15, f"{t:.2f}", ha="center", fontsize=6.6, color=INK)
    ax.axvline(4.5, color="#d0d0d0", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([LAB[k] for k in KC], rotation=40, ha="right", fontsize=7)
    ax.set_title(DS[ds], loc="left"); ax.grid(axis="y"); ax.set_axisbelow(True)
axs[0].set_ylabel("mean first TTD (min)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(); save(fig, "fig_ttd_decomposition")
for ds in ("t16", "ph"):
    d = m[(m.ds == ds) & m.key.isin(KC)].copy(); d["und"] = 30 * (1 - d.cov_first)
    print(ds, d.groupby("key")[["ttd_first", "und"]].mean().round(2).loc[KC].T.to_string())
