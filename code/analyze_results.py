#!/usr/bin/env python3
"""
analyze_results.py  --  aggregate the outputs of revision_experiments.py

    python analyze_results.py --runs runs --out analysis

Writes  analysis/report.md  (all tables, mean +- std over seeds)
        analysis/latex_rows.tex  (rows for the \\tbd tables: causal, stability, t-test, ablation)
        analysis/summary.csv     (every number, one row per dataset x method)
"""
import os, json, glob, argparse, csv
import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

DS_ORDER = ['twitter15', 'twitter16', 'pheme', 'weibo']
DS_NAME = {'twitter15': 'Twitter15', 'twitter16': 'Twitter16', 'pheme': 'PHEME', 'weibo': 'Weibo'}
M_NAME = {'bert_early': 'BERT-Early', 'proposed': 'Proposed', 'no_temporal_pairing': 'Without temporal pairing',
          'lambda0': r'$\lambda=0.0$'}
M_ORDER = ['bert_early', 'lambda0', 'no_temporal_pairing', 'proposed']


def load(runs):
    R = {}
    for jp in sorted(glob.glob(os.path.join(runs, '*', '*_seed*.json'))):
        r = json.load(open(jp))
        r['_npz'] = jp[:-5] + '.npz'
        R.setdefault((r['dataset'], r['method']), []).append(r)
    return R


def ms(vals, nd=4):
    v = np.array(vals, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return 'n/a'
    return f'{v.mean():.{nd}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{nd}f}'


def msl(vals, nd=4):          # latex version
    return ms(vals, nd).replace('±', r'$\pm$')


def get(runs, path):
    out = []
    for r in runs:
        x = r
        for k in path:
            x = x[k]
        out.append(x)
    return out


def paired_boot(R, ds, a, b, B=2000, seed=0):
    """paired bootstrap over test events of  F1(b) - F1(a)  at W (mean over seeds, same events resampled)."""
    ra, rb = R.get((ds, a)), R.get((ds, b))
    if not ra or not rb:
        return None
    sa = {r['seed']: r for r in ra}; sb = {r['seed']: r for r in rb}
    seeds = sorted(set(sa) & set(sb))
    if not seeds:
        return None
    preds_a, preds_b = [], []
    for s in seeds:
        za, zb = np.load(sa[s]['_npz']), np.load(sb[s]['_npz'])
        assert (za['y'] == zb['y']).all()
        y = za['y']
        preds_a.append((za['P'][:, -1] >= sa[s]['threshold']).astype(int))
        preds_b.append((zb['P'][:, -1] >= sb[s]['threshold']).astype(int))
    rng = np.random.RandomState(seed); n = len(y); diffs = []
    for _ in range(B):
        idx = rng.randint(0, n, n)
        fa = np.mean([f1_score(y[idx], p[idx], zero_division=0) for p in preds_a])
        fb = np.mean([f1_score(y[idx], p[idx], zero_division=0) for p in preds_b])
        diffs.append(fb - fa)
    d = np.array(diffs)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    obs = np.mean([f1_score(y, pb, zero_division=0) - f1_score(y, pa, zero_division=0) for pa, pb in zip(preds_a, preds_b)])
    return obs, np.percentile(d, 2.5), np.percentile(d, 97.5), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--out', default='analysis')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = load(a.runs)
    md, tex, rows = [], [], []
    dss = [d for d in DS_ORDER if any(k[0] == d for k in R)]

    def methods(ds):
        return [m for m in M_ORDER if (ds, m) in R]

    md.append('# Revision experiments: aggregated results (mean ± std over seeds)\n')
    md.append('Number of seeds per cell: ' + ', '.join(f'{DS_NAME[d]}/{m}={len(R[(d, m)])}' for d in dss for m in methods(d)) + '\n')

    # ---- data summary
    md.append('\n## Splits and class counts (use these to fix the dataset table)\n')
    for d in dss:
        r = R[(d, methods(d)[0])][0]
        md.append(f'- {DS_NAME[d]}: train={r["n_train"]}, val={r["n_val"]}, test={r["n_test"]} (test rumor={r["n_pos"]}), split={r["split"]}, encoder={r["encoder"]}, epochs={r["epochs"]}')

    # ---- causal table
    md.append('\n## Table: strictly causal evaluation (time rule, W = 30 min)\n')
    md.append('| Dataset | Method | F1 @W | Acc @W | Coverage (first correct) | Coverage (stable) | TTD first (min) | TTD stable (min) |')
    md.append('|---|---|---|---|---|---|---|---|')
    tex.append('% ---- causal table (Table tab:causal) ----')
    for d in dss:
        first = True
        for m in methods(d):
            rr = R[(d, m)]
            f1 = get(rr, ['at_W', 'f1']); ac = get(rr, ['at_W', 'accuracy'])
            cf = get(rr, ['ttd', 'coverage_first']); cs = get(rr, ['ttd', 'coverage_stable'])
            tf = get(rr, ['ttd', 'ttd_first']); ts = get(rr, ['ttd', 'ttd_stable'])
            md.append(f'| {DS_NAME[d]} | {M_NAME[m]} | {ms(f1)} | {ms(ac)} | {ms(cf, 3)} | {ms(cs, 3)} | {ms(tf, 2)} | {ms(ts, 2)} |')
            tex.append(f'{DS_NAME[d] if first else ""} & {M_NAME[m]} & {msl(f1)} & {msl(cf, 3)} & {msl(tf, 2)} \\\\')
            first = False
            rows.append(dict(dataset=d, method=m, n_seeds=len(rr), f1=np.mean(f1), cov_first=np.mean(cf), ttd_first=np.mean(tf),
                             ttd_stable=np.mean(ts), cov_stable=np.mean(cs)))
    md.append('\nTTD uses the ground-truth label (earliest correct prediction); events never detected are assigned the cap W. '
              '"Stable" requires the prediction to stay correct until W. Commit rule (label-free):\n')
    md.append('| Dataset | Method | mean commit time (min) | committed fraction | decision accuracy | decision F1 |')
    md.append('|---|---|---|---|---|---|')
    for d in dss:
        for m in methods(d):
            rr = R[(d, m)]
            md.append(f'| {DS_NAME[d]} | {M_NAME[m]} | {ms(get(rr, ["commit", "mean_commit_time"]), 2)} | '
                      f'{ms(get(rr, ["commit", "committed_fraction"]), 3)} | {ms(get(rr, ["commit", "decision_accuracy"]), 3)} | '
                      f'{ms(get(rr, ["commit", "decision_f1"]), 3)} |')

    # ---- count rule
    md.append('\n## Table: fixed reply-count rule (first k replies), F1\n')
    ks = ['1', '3', '5', '10']
    md.append('| Dataset | Method | ' + ' | '.join(f'k={k}' for k in ks) + ' |')
    md.append('|---|---|' + '---|' * len(ks))
    for d in dss:
        for m in methods(d):
            rr = R[(d, m)]
            md.append(f'| {DS_NAME[d]} | {M_NAME[m]} | ' + ' | '.join(ms(get(rr, ['count_rule_f1', k]), 3) for k in ks) + ' |')

    # ---- stability
    md.append('\n## Table: representation drift and prediction flips (observation times 5, 10, 20, 30 min)\n')
    md.append('Drift = 1 - cosine similarity of the same event\'s representation. "changed" = only pairs where new replies arrived between the two times. '
              'Inter-event = mean distance between different events at the same time (reference scale).\n')
    cols = [('drift_consec_all', 'Drift consec. (all)'), ('drift_consec_changed', 'Drift consec. (changed)'),
            ('drift_final_all', 'Drift to final (all)'), ('inter_event_dist', 'Inter-event dist.'),
            ('flip_rate_all', 'Flip rate (all)'), ('flip_rate_changed', 'Flip rate (changed)'), ('events_with_flip', 'Events with ≥1 flip'),
            ('frac_pairs_changed', 'Frac. pairs changed')]
    md.append('| Dataset | Method | ' + ' | '.join(c[1] for c in cols) + ' |')
    md.append('|---|---|' + '---|' * len(cols))
    tex.append('\n% ---- stability table (Table tab:stability): drift consec., drift to final, inter-event, flip rate, events with >=1 flip ----')
    for d in dss:
        first = True
        for m in methods(d):
            rr = R[(d, m)]
            md.append(f'| {DS_NAME[d]} | {M_NAME[m]} | ' + ' | '.join(ms(get(rr, ['stability', c]), 4) for c, _ in cols) + ' |')
            tex.append(f'{DS_NAME[d] if first else ""} & {M_NAME[m]} & ' + ' & '.join(msl(get(rr, ['stability', c]), 4) for c in
                       ['drift_consec_all', 'drift_final_all', 'inter_event_dist', 'flip_rate_all', 'events_with_flip']) + ' \\\\')
            first = False

    # ---- ablation (multi-seed)
    md.append('\n## Table: ablation under one pipeline, F1 @ W (mean ± std over seeds)\n')
    md.append('| Dataset | ' + ' | '.join(M_NAME[m] for m in M_ORDER) + ' |')
    md.append('|---|' + '---|' * len(M_ORDER))
    for d in dss:
        md.append(f'| {DS_NAME[d]} | ' + ' | '.join(ms(get(R[(d, m)], ['at_W', 'f1'])) if (d, m) in R else '–' for m in M_ORDER) + ' |')

    # ---- tests
    md.append('\n## Significance: Proposed vs BERT-Early (F1 @ W)\n')
    md.append('Paired two-tailed t-test over seeds (low power with 3 seeds) and paired bootstrap over test events '
              '(2000 resamples, same events for both methods, F1 averaged over seeds).\n')
    md.append('| Dataset | BERT-Early F1 | Proposed F1 | t | p (t-test) | ΔF1 (bootstrap) | 95% CI | p (bootstrap) |')
    md.append('|---|---|---|---|---|---|---|---|')
    tex.append('\n% ---- t-test table (Table tab:ttest): Dataset & Proposed & BERT-Early & t & p ----')
    for d in dss:
        if (d, 'proposed') not in R or (d, 'bert_early') not in R:
            continue
        sa = {r['seed']: r['at_W']['f1'] for r in R[(d, 'bert_early')]}
        sb = {r['seed']: r['at_W']['f1'] for r in R[(d, 'proposed')]}
        seeds = sorted(set(sa) & set(sb))
        va, vb = [sa[s] for s in seeds], [sb[s] for s in seeds]
        if len(seeds) >= 2:
            t, p = stats.ttest_rel(vb, va)
        else:
            t = p = float('nan')
        bt = paired_boot(R, d, 'bert_early', 'proposed')
        bs = f'{bt[0]:+.4f} | [{bt[1]:+.4f}, {bt[2]:+.4f}] | {bt[3]:.4f}' if bt else 'n/a | n/a | n/a'
        md.append(f'| {DS_NAME[d]} | {ms(va)} | {ms(vb)} | {t:.3f} | {p:.4f} | {bs} |')
        tex.append(f'{DS_NAME[d]} & {msl(vb)} & {msl(va)} & ${t:.3f}$ & ${p:.4f}$ \\\\')
        if (d, 'no_temporal_pairing') in R:
            sc = {r['seed']: r['at_W']['f1'] for r in R[(d, 'no_temporal_pairing')]}
            sd = sorted(set(sc) & set(sb))
            if len(sd) >= 2:
                t2, p2 = stats.ttest_rel([sb[s] for s in sd], [sc[s] for s in sd])
                md.append(f'|  ↳ vs without temporal pairing | {ms([sc[s] for s in sd])} | {ms([sb[s] for s in sd])} | {t2:.3f} | {p2:.4f} | | | |')

    open(os.path.join(a.out, 'report.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    open(os.path.join(a.out, 'latex_rows.tex'), 'w', encoding='utf-8').write('\n'.join(tex) + '\n')
    with open(os.path.join(a.out, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['none'])
        w.writeheader(); [w.writerow(r) for r in rows]
    print('\n'.join(md))
    print(f'\nWrote {a.out}/report.md, latex_rows.tex, summary.csv')


if __name__ == '__main__':
    main()
