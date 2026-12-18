"""Draw Figures 1-3 of the manuscript for all four datasets from the result files in this repository.

usage: python code/make_figs.py results figures

Inputs (relative to the results folder):
  combined/all_runs_combined.csv            Twitter16 and PHEME, every run (from the visualisation notebook)
  twitter15/runs*/twitter15/*_seed*.json    Twitter15 BERT variants and source-only BERT
  twitter15/analysis/*.csv                  Twitter15 paired tests
  twitter16/table_event_level_tests.csv     Twitter16 paired tests
  pheme/pheme_event_tests.csv               PHEME paired tests
  weibo/weibo_30.csv, weibo/weibo_tests.csv, weibo/reply30/report.txt   Weibo (up to 30 replies)
"""
import glob, json, re, sys
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt

RES, OUT = sys.argv[1], sys.argv[2]
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.linewidth": 0.6,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#191919",
                     "text.color": "#191919", "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "pdf.fonttype": 42})
INK, MUTED, SIG = "#191919", "#666666", "#ec4647"
K = ["source_only", "bert_early", "no_contrastive", "no_pairing", "proposed"]
BASE = ["cnn_text", "rnn", "branch_lstm", "prop_gnn", "temp_gnn"]
LAB = {"source_only": "BERT (source only)", "bert_early": "BERT-Early", "no_contrastive": "λ = 0",
       "no_pairing": "Without temporal pairing", "proposed": "Proposed", "cnn_text": "CNN-Text", "rnn": "RNN (GRU)",
       "branch_lstm": "Branch-LSTM", "prop_gnn": "Propagation-GNN", "temp_gnn": "Temporal-GNN"}
STY = {"source_only": dict(color="#9c9c9c", ls="--", marker="", lw=1.6),
       "bert_early": dict(color="#257de0", ls="-", marker="o", lw=1.6),
       "no_contrastive": dict(color="#00b894", ls="-", marker="s", lw=1.6),
       "no_pairing": dict(color="#f47230", ls="-", marker="^", lw=1.6),
       "proposed": dict(color=INK, ls="-", marker="D", lw=2.0)}
TITLE = {"t15": "Twitter15 (298 test events)", "t16": "Twitter16 (123 test events)",
         "ph": "PHEME (964 test events)", "wb": "Weibo, up to 30 replies (932 test events)"}
CK = [1, 2, 5, 10, 15, 20, 30]

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ load
m = pd.read_csv(f"{RES}/combined/all_runs_combined.csv")
def t15_runs(folder, meth):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{RES}/twitter15/{folder}/twitter15/{meth}_seed*.json"))]
T15 = {"source_only": t15_runs("runs_sourceonly", "bert_early"), "bert_early": t15_runs("runs", "bert_early"),
       "no_contrastive": t15_runs("runs", "lambda0"), "no_pairing": t15_runs("runs", "no_temporal_pairing"),
       "proposed": t15_runs("runs", "proposed")}
assert all(len(v) == 3 for v in T15.values())
WB_KEY = {"bert_source": "source_only", "bert_early": "bert_early", "lambda0": "no_contrastive", "no_pair": "no_pairing",
          "proposed": "proposed", "cnn": "cnn_text", "rnn": "rnn", "branch": "branch_lstm", "pgnn": "prop_gnn", "tgnn": "temp_gnn"}
wb = pd.read_csv(f"{RES}/weibo/weibo_30.csv", index_col=0).rename(index=WB_KEY)
rep = open(f"{RES}/weibo/reply30/report.txt", encoding="utf-8").read()
blk = rep[rep.index("[TABLE: F1 using first k replies]"):].split("\n\n")[0].splitlines()[2:]
WB_ROW = {"BERT (source text)": "source_only", "BERT-Early (30-min snapshot)": "bert_early", "lambda=0 (random horizons)": "no_contrastive",
          "Without temporal pairing": "no_pairing", "Proposed": "proposed"}
WBK = {}
for line in blk:
    name = re.split(r"\s{2,}", line.strip())[0]
    if name in WB_ROW: WBK[WB_ROW[name]] = [float(v) for v in re.findall(r"(\d\.\d+)±", line)]
assert len(WBK) == 5 and all(len(v) == 4 for v in WBK.values())

# ------------------------------------------------------------------ Figure 1: TTD decomposition
def decomp(ds):
    if ds == "t15":
        keys = K
        rows = [(k, np.mean([r["ttd"]["ttd_first"] for r in T15[k]]), np.mean([r["ttd"]["coverage_first"] for r in T15[k]])) for k in keys]
    elif ds == "wb":
        keys = K + BASE; rows = [(k, wb.loc[k, "ttd_first"], wb.loc[k, "cov_first"]) for k in keys]
    else:
        keys = K + BASE; g = m[(m.ds == ds) & m.key.isin(keys)].groupby("key")[["ttd_first", "cov_first"]].mean()
        rows = [(k, g.loc[k, "ttd_first"], g.loc[k, "cov_first"]) for k in keys]
    return [(k, t, t - 30 * (1 - c), 30 * (1 - c)) for k, t, c in rows]
fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.2), sharey=True)
for ax, ds in zip(axs.flat, ("t15", "t16", "ph", "wb")):
    R = decomp(ds); x = np.arange(len(R))
    ax.bar(x, [r[2] for r in R], 0.68, color="#257de0", label="detected events (time of first correct prediction)")
    ax.bar(x, [r[3] for r in R], 0.68, bottom=[r[2] + 0.06 for r in R], color="#e3e3e3", edgecolor="#9c9c9c", hatch="////",
           lw=0.5, label="undetected events counted at the 30-min cap")
    for xi, r in zip(x, R): ax.text(xi, r[1] + 0.15, f"{r[1]:.2f}", ha="center", fontsize=6.4)
    if len(R) > 5: ax.axvline(4.5, color="#d0d0d0", lw=0.6)
    else: ax.text(7.0, 4.0, "baselines evaluated only at\n30 min: TTD not defined", ha="center", va="center", fontsize=7, color=MUTED)
    ax.set_xticks(x); ax.set_xticklabels([LAB[r[0]] for r in R], rotation=40, ha="right", fontsize=6.8)
    ax.set_xlim(-0.6, 9.6); ax.set_title(TITLE[ds], loc="left"); ax.grid(axis="y"); ax.set_axisbelow(True)
for a in axs[:, 0]: a.set_ylabel("mean first TTD (min)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.035))
fig.tight_layout(); save(fig, "fig_ttd_decomposition")

# ------------------------------------------------------------------ Figure 2: F1 as information arrives
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
for ax, ds in zip(axs.flat, ("t15", "t16", "ph", "wb")):
    if ds == "wb":
        xs_lab, xlabel = [1, 3, 5, 10], "first k replies read"
        series = {k: WBK[k] for k in K}
    else:
        xs_lab, xlabel = CK, "observation time (min)"
        if ds == "t15":
            series = {k: [np.mean([r["by_checkpoint"][str(t)] for r in T15[k]]) for t in CK] for k in K}
        else:
            series = {k: m[(m.ds == ds) & (m.key == k)][[f"f1_t{t}" for t in CK]].mean().tolist() for k in K}
    xs = np.arange(len(xs_lab))
    for k in K:
        s = STY[k]; ax.plot(xs, series[k], color=s["color"], ls=s["ls"], lw=s["lw"], marker=s["marker"], ms=4.5,
                            markeredgecolor="white", markeredgewidth=0.6, label=LAB[k], zorder=3 if k == "proposed" else 2)
    ax.set_xticks(xs); ax.set_xticklabels(xs_lab); ax.set_xlabel(xlabel); ax.set_title(TITLE[ds], loc="left")
    ax.grid(axis="y"); ax.set_axisbelow(True)
for a in axs[:, 0]: a.set_ylabel("rumor-class F1 (mean of 3 seeds)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.04), handlelength=2.2, columnspacing=1.2)
fig.tight_layout(); save(fig, "fig_f1_vs_time")

# ------------------------------------------------------------------ Figure 3: paired differences in rumor-class F1
NM = {"proposed": "Proposed", "bert_early": "BERT-Early", "no_contrastive": "λ = 0", "lambda0": "λ = 0", "no_pairing": "Without temporal pairing",
      "no_temporal_pairing": "Without temporal pairing", "no_pair": "Without temporal pairing", "source_only": "BERT (source only)",
      "bert_source": "BERT (source only)", "Proposed": "Proposed", "BERT-Early": "BERT-Early", "lambda=0": "λ = 0",
      "No temporal pairing": "Without temporal pairing", "Source-only BERT": "BERT (source only)"}
def ci(s): a, b = re.findall(r"[-+]?\d*\.\d+", s); return float(a), float(b)
F = {}
t = pd.concat([pd.read_csv(f"{RES}/twitter15/analysis/twitter15_tests.csv").assign(grp=0),
               pd.read_csv(f"{RES}/twitter15/analysis/twitter15_vs_sourceonly.csv").assign(grp=1)])
t = t[t.metric == "rumorF1"]
F["t15"] = [(NM[r.comparison.split(" - ")[0]] + " − " + NM[r.comparison.split(" - ")[1]], r["diff"], r.ci_lo, r.ci_hi, r.p_holm, r.grp) for _, r in t.iterrows()]
t = pd.read_csv(f"{RES}/twitter16/table_event_level_tests.csv"); t = t[t.family != "vs baselines"]
F["t16"] = [(" − ".join(NM[x.strip()] for x in r.comparison.split(" - ")), r.dF1, *ci(r.dF1_CI), r.dF1_p_holm, int(r.family != "among BERT-based variants")) for _, r in t.iterrows()]
t = pd.read_csv(f"{RES}/pheme/pheme_event_tests.csv"); t = t[~t.comparison.str.contains("Baseline")]
F["ph"] = [(" − ".join(NM[x.strip()] for x in r.comparison.split(" - ")), r.d_f1, *ci(r.ci_f1), r.p_f1_holm, int("Source-only" in r.comparison)) for _, r in t.iterrows()]
t = pd.read_csv(f"{RES}/weibo/weibo_tests.csv"); t = t[(t.replies == 30) & (t.metric == "f1")]
F["wb"] = [(f"{NM[r.A]} − {NM[r.B]}", r["diff"], np.nan, np.nan, r.p_holm, int(r.B == "bert_source")) for _, r in t.iterrows()]
ORD = ["Proposed − BERT-Early", "Proposed − λ = 0", "Proposed − Without temporal pairing", "λ = 0 − BERT-Early",
       "Without temporal pairing − BERT-Early", "Without temporal pairing − λ = 0", "BERT-Early − BERT (source only)",
       "λ = 0 − BERT (source only)", "Without temporal pairing − BERT (source only)", "Proposed − BERT (source only)"]
for v in F.values(): v.sort(key=lambda r: ORD.index(r[0]))
n = [len(F[d]) for d in ("t15", "t16", "ph", "wb")]
fig, axs = plt.subplots(4, 1, figsize=(7.2, 9.6), gridspec_kw=dict(height_ratios=[x + 1.2 for x in n]))
for ax, ds in zip(axs, ("t15", "t16", "ph", "wb")):
    R = F[ds]; ys = np.arange(len(R))[::-1].astype(float); g = np.array([r[5] for r in R])
    if (g == 1).any() and (g == 0).any(): ys[g == 1] -= 0.6; ax.axhline(ys[g == 0].min() - 0.8, color="#d0d0d0", lw=0.6)
    for y, (lab, d, lo, hi, p, _) in zip(ys, R):
        c = SIG if p < 0.05 else INK
        if not np.isnan(lo): ax.plot([lo, hi], [y, y], color=c, lw=1.2, solid_capstyle="round")
        ax.plot(d, y, "o", color=c, ms=4.5, markeredgecolor="white", markeredgewidth=0.6)
    ax.axvline(0, color=MUTED, lw=0.8); ax.set_xlim(-0.075, 0.105)
    for y, r in zip(ys, R): ax.text(0.103, y, f"p = {r[4]:.3f}" if r[4] < 0.05 else f"p = {min(r[4], 1):.2f}",
                                    fontsize=6.8, color=SIG if r[4] < 0.05 else MUTED, va="center", ha="right")
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in R], fontsize=7); ax.set_title(TITLE[ds], loc="left")
    ax.grid(axis="x"); ax.set_axisbelow(True); ax.set_ylim(ys.min() - 0.7, ys.max() + 0.7)
axs[-1].set_xlabel("difference in rumor-class F1 (positive: first model better)")
fig.tight_layout(h_pad=1.2); save(fig, "fig_forest")
print("written to", OUT)
