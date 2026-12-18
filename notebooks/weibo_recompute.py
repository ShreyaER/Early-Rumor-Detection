# Weibo: re-evaluates every saved model on the common checkpoints 1-30 min and writes the Weibo tables
# (weiboA_30.csv, weiboA_10.csv, weiboA_tests.csv; renamed weibo_30.csv, weibo_10.csv, weibo_tests.csv in results/weibo/).
# Exported from one Colab cell; no training, no GPU.


# Recomputes time-based results from SAVED runs. No training, no GPU. Run as one Colab cell.
import os, glob, json, pickle
import numpy as np, pandas as pd
from google.colab import drive
drive.mount('/content/drive')
MY = '/content/drive/MyDrive'
OUT = f'{MY}/rumor_recomputed'; os.makedirs(OUT, exist_ok=True)
GRID = np.array([1, 2, 5, 10, 15, 20, 30], float); W = 30.0; OBS = [5, 10, 20, 30]

def f1(y, p, c=1):
    tp = ((p == c) & (y == c)).sum(); d = (p == c).sum() + (y == c).sum()
    return 2 * tp / d if d else 0.0

def score(P, y, thr):
    """P: (events, 7 grid times). Returns summary metrics and per-event values."""
    Z = (P >= thr).astype(int); ok = Z == y[:, None]; last = Z[:, -1]
    first = np.where(ok.any(1), GRID[ok.argmax(1)], W)
    stay = np.logical_and.accumulate(ok[:, ::-1], axis=1)[:, ::-1]
    stable = np.where(stay.any(1), GRID[stay.argmax(1)], W)
    tp = ((last == 1) & (y == 1)).sum()
    m = dict(acc=(last == y).mean(), prec=tp / max(last.sum(), 1), rec=tp / max(y.sum(), 1), f1=f1(y, last),
             macro_f1=(f1(y, last) + f1(y, last, 0)) / 2, ttd_first=first.mean(), cov_first=ok.any(1).mean(),
             ttd_stable=stable.mean(), cov_stable=stay.any(1).mean())
    return m, dict(final=last, first=first, stable=stable)

def commit(P, y):      # label-free rule, confidence >= 0.90
    conf = np.maximum(P, 1 - P) >= 0.90; hit = conf.any(1); k = np.where(hit, conf.argmax(1), 6)
    dec = (P[np.arange(len(y)), k] >= 0.5).astype(int)
    return dict(commit_min=np.where(hit, GRID[k], W).mean(), committed=hit.mean(), dec_acc=(dec == y).mean(), dec_f1=f1(y, dec))

def boot(a, b, fn, BI):
    d = fn(a, BI) - fn(b, BI)
    return min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))

def holm(p):
    o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(run, 1.0)
    return adj

# ================= PART A: Weibo configuration A (30 and 10 replies) =================
A = f'{MY}/paper_final/weibo'
tests = []
for replies, tag in [(30, '055a59e0'), (10, 'fd0c3927')]:
    ev_file, run = f'{A}/events_v2_{replies}_text_1_30.pkl', f'{A}/runs_{tag}'
    if not (os.path.exists(ev_file) and os.path.isdir(run)):
        print(f'PART A {replies} replies: files not in this account'); continue
    by_id = {e['id']: e for e in pickle.load(open(ev_file, 'rb'))}
    E = [by_id[i] for i in json.load(open(f'{run}/split_ids.json'))['test']]
    y = np.array([e['y'] for e in E])
    n_at = lambda e, t: int(np.searchsorted(e['t'], t, side='right'))
    R = {}
    for f in sorted(glob.glob(f'{run}/*_seed*.pkl')):
        m = os.path.basename(f).rsplit('_seed', 1)[0]
        r = pickle.load(open(f, 'rb'))
        bad = sum(len(p) != len(e['t']) for p, e in zip(r['probs'], E))
        if bad:   # file was made with a different reply cap: do not use it
            raise SystemExit(f'STOP: {f}: {bad} events do not match the {replies}-reply cap. Send me this message.')
        P = np.array([[p[n_at(e, t) - 1] for t in GRID] for p, e in zip(r['probs'], E)])
        met, pe = score(P, y, 0.5); met.update(commit(P, y))
        obs = np.array([[p[n_at(e, t) - 1] >= 0.5 for t in OBS] for p, e in zip(r['probs'], E)])
        pe['flip'] = (obs[:, 1:] != obs[:, :-1]).mean(1); met['flip'] = pe['flip'].mean()
        if r.get('reps') is not None:
            z = r['reps'] / np.linalg.norm(r['reps'], axis=2, keepdims=True); n = len(z)
            inter = np.mean([1 - (np.linalg.norm(z[:, s].sum(0)) ** 2 - n) / (n * (n - 1)) for s in range(4)])
            pe['drift'] = (1 - (z[:, 1:] * z[:, :-1]).sum(2)).mean(1) / inter; met['norm_drift'] = pe['drift'].mean()
        R.setdefault(m, []).append((met, pe))
    tab = pd.DataFrame({m: pd.DataFrame([x[0] for x in v]).mean() for m, v in R.items()}).T
    print(f'\n=== Weibo A, {replies} replies (mean over seeds: {sorted(set(len(v) for v in R.values()))})')
    print(tab.round(4).T.to_string()); tab.to_csv(f'{OUT}/weiboA_{replies}.csv')

    BI = np.random.RandomState(0).randint(0, len(y), (1000, len(y)))
    st = lambda m, k: np.stack([x[1][k] for x in R[m]])
    mean_fn = lambda X, I: X.mean(0)[I].mean(1)
    def f1_fn(X, I):
        p = X[:, I] == 1; t = y[I][None] == 1
        return (2 * (p & t).sum(2) / np.maximum(p.sum(2) + t.sum(2), 1)).mean(0)
    for a, b in [('proposed', 'bert_source'), ('proposed', 'bert_early'), ('proposed', 'lambda0'),
                 ('proposed', 'no_pair'), ('lambda0', 'bert_early')]:
        if a not in R or b not in R: print('missing', a, b); continue
        keys = ['final', 'stable', 'first'] + ([] if b == 'bert_source' else ['flip', 'drift'])
        for k in keys:
            fn = f1_fn if k == 'final' else mean_fn
            X, Z = st(a, k), st(b, k)
            diff = (np.mean([f1(y, v) for v in X]) - np.mean([f1(y, v) for v in Z])) if k == 'final' else X.mean() - Z.mean()
            tests.append(dict(replies=replies, A=a, B=b, metric='f1' if k == 'final' else k, diff=diff, p=boot(X, Z, fn, BI)))
if tests:
    T = pd.DataFrame(tests); T['p_holm'] = holm(np.maximum(T.p.values, 0.001))
    print(f'\n=== Weibo A tests ({len(T)} comparisons, expected 46)'); print(T.round(4).to_string(index=False))
    T.to_csv(f'{OUT}/weiboA_tests.csv', index=False)
