# Twitter15: source-only BERT, from-scratch baselines, paired tests, sensitivity and F1 by observation time.
# Exported from the Colab notebook used for the revision; each "# %%" block was one Colab cell, run in this order
# after the BERT runs of code/revision_experiments.py (see REVISION_EXPERIMENTS.md, section 5).


# ============================================================================
# %% Check the test split and write twitter15_test_ids.txt
# ============================================================================
import sys, shutil, numpy as np
from google.colab import drive; drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/rumor_revision'; T15 = '/content/drive/MyDrive/Twitter1516/twitter15'
!sed -n 540,560p {ROOT}/revision_experiments.py
sys.path.insert(0, ROOT); import revision_experiments as rx
ev = rx.load_twitter16(T15, print)
tr, va, te = rx.split_events(ev, 'twitter15', 'legacy')
print(len(tr), len(va), len(te), '| test rumor =', sum(e['label'] for e in te))
y_saved = np.load(f'{ROOT}/runs/twitter15/proposed_seed42.npz')['y'].astype(int)
print('same test sequence as the saved BERT runs:', np.array_equal(np.array([e['label'] for e in te]), y_saved))
ids = [e['id'].split('_', 1)[-1] for e in te]
open(f'{ROOT}/twitter15_test_ids.txt', 'w').write('\n'.join(ids))
shutil.copy(f'{ROOT}/twitter15_test_ids.txt', '/content/proposed_test_ids.txt')


# ============================================================================
# %% Source-only BERT (retweet descriptor switched off)
# ============================================================================
import sys
sys.path.insert(0, ROOT); import revision_experiments as rx
rx.descriptor = lambda times, depths: ''          # observation = source post only, at every time
sys.argv = ['rx', '--dataset', 'twitter15', '--data-dir', T15, '--out-dir', f'{ROOT}/runs_sourceonly',
            '--methods', 'bert_early', '--seeds', '42', '43', '44']
rx.main()


# ============================================================================
# %% Paired permutation tests among the BERT variants (twitter15_tests.csv)
# ============================================================================
import json, glob, numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
ROOT = '/content/drive/MyDrive/rumor_revision'; DATASET = 'twitter15'
CK = np.array([1,2,5,10,15,20,30]); W = 30

R = {}
for jp in sorted(glob.glob(f'{ROOT}/runs/{DATASET}/*_seed*.json')):
    r = json.load(open(jp)); z = np.load(jp.replace('.json','.npz'))
    R.setdefault(r['method'], {})[r['seed']] = (z['y'].astype(int), z['P'], r['threshold'])
ys = [v[0] for m in R.values() for v in m.values()]
assert all(np.array_equal(ys[0], a) for a in ys), 'test labels differ across runs'
y = ys[0]; print('methods/seeds:', {m: sorted(s) for m, s in R.items()}, '| n_test =', len(y))
PR = {m: {s: (P[:, -1] >= t).astype(int) for s, (_, P, t) in d.items()} for m, d in R.items()}

def f1p(y, pr): tp=((pr==1)&(y==1)).sum(-1); fp=((pr==1)&(y==0)).sum(-1); fn=((pr==0)&(y==1)).sum(-1); return 2*tp/np.maximum(2*tp+fp+fn,1)
def macro(y, pr): return (f1p(y,pr) + f1p(1-y,1-pr))/2

rows = []
for m, d in R.items():
    acc, rf, nf, mf, t1, ts, cap, det = [], [], [], [], [], [], [], []
    for s, (_, P, t) in d.items():
        pr = (P >= t).astype(int); C = pr == y[:, None]
        first = np.where(C.any(1), CK[C.argmax(1)], W)
        suf = np.logical_and.accumulate(C[:, ::-1], axis=1)[:, ::-1]
        stab = np.where(suf.any(1), CK[suf.argmax(1)], W)
        p30 = pr[:, -1]
        acc.append((p30 == y).mean()); rf.append(f1p(y, p30)); nf.append(f1p(1-y, 1-p30)); mf.append(macro(y, p30))
        t1.append(first.mean()); ts.append(stab.mean()); cap.append((1 - C.any(1).mean()) * W); det.append(first[C.any(1)].mean())
    f = lambda a: f'{np.mean(a):.4f}±{np.std(a, ddof=1):.4f}' if len(a) > 1 else f'{a[0]:.4f}'
    rows.append(dict(method=m, seeds=len(d), acc=f(acc), rumorF1=f(rf), nonrumorF1=f(nf), macroF1=f(mf),
                     ttd_first=f'{np.mean(t1):.2f}', ttd_stable=f'{np.mean(ts):.2f}',
                     cap_penalty_in_first=f'{np.mean(cap):.2f}', first_ttd_detected_only=f'{np.mean(det):.2f}'))
print(pd.DataFrame(rows).to_string(index=False))

rng = np.random.default_rng(0)
def stack(A, B):
    c = sorted(set(PR[A]) & set(PR[B])); return np.stack([PR[A][s] for s in c]), np.stack([PR[B][s] for s in c])
def test(A, B, metric, nb=5000):
    a, b = stack(A, B); n = len(y); obs = (metric(y, a) - metric(y, b)).mean()
    boots = np.empty(nb); perm = np.empty(nb)
    for k in range(nb):
        i = rng.integers(0, n, n); boots[k] = (metric(y[i], a[:, i]) - metric(y[i], b[:, i])).mean()
        sw = rng.random(n) < .5; a2 = np.where(sw, b, a); b2 = np.where(sw, a, b)
        perm[k] = (metric(y, a2) - metric(y, b2)).mean()
    return obs, np.percentile(boots, [2.5, 97.5]), (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (nb + 1)

pairs = [('proposed','bert_early'), ('proposed','no_temporal_pairing'), ('proposed','lambda0'),
         ('lambda0','bert_early'), ('no_temporal_pairing','bert_early')]
out = []
for A, B in pairs:
    if A in PR and B in PR:
        for name, met in (('macroF1', macro), ('rumorF1', lambda y, p: f1p(y, p))):
            d, ci, p = test(A, B, met); out.append((f'{A} - {B}', name, d, ci[0], ci[1], p))
df = pd.DataFrame(out, columns=['comparison','metric','diff','ci_lo','ci_hi','p_perm'])
df['p_holm'] = multipletests(df.p_perm, method='holm')[1]
print(df.round(4).to_string(index=False))
df.to_csv(f'{ROOT}/analysis/{DATASET}_tests.csv', index=False)


# ============================================================================
# %% Baselines trained from scratch, matched rerun (twitter15_baselines_matched.json)
# ============================================================================
# ===== Twitter15 baselines: matched rerun (CPU is enough, ~16 min) =====
import os, ast, json, time, random, shutil, warnings
from collections import Counter
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from google.colab import drive
drive.mount('/content/drive'); warnings.filterwarnings("ignore")

ROOT     = '/content/drive/MyDrive/rumor_revision'
SRC      = '/content/drive/MyDrive/Twitter1516/twitter15'
DATA_DIR = '/content/twitter15'
IDS_FILE = f'{ROOT}/twitter15_test_ids.txt'                  # the BERT pipeline's 298 test events
OUT_JSON = f'{ROOT}/twitter15_baselines_matched.json'        # new file: does not overwrite earlier results
if not os.path.isdir(DATA_DIR): shutil.copytree(SRC, DATA_DIR)   # local copy: much faster than Drive
assert os.path.isfile(f'{DATA_DIR}/label.txt') and os.path.isdir(f'{DATA_DIR}/tree')
assert os.path.isfile(IDS_FILE), 'run Step 1 (test-id export) first'

SEEDS, EPOCHS, BATCH, LR = [42, 43, 44], 20, 32, 1e-3
EARLY_MIN, MAX_STEPS, MAX_BRANCH, MAX_BLEN, STD_DDOF = 30.0, 100, 64, 20, 1
torch.set_num_threads(max(1, os.cpu_count() or 1))

# ------------------------------------------------------------------ data
def read_tree(path):
    rows = []
    if os.path.isfile(path):
        for ln in open(path, encoding='utf-8', errors='replace'):
            if '->' not in ln: continue
            a, b = ln.strip().split('->', 1)
            try:
                pa, ch = ast.literal_eval(a.strip()), ast.literal_eval(b.strip())
                rows.append((str(pa[0]), str(ch[0]), float(ch[2])))     # key by USER id, as in the BERT loader
            except Exception: continue
    root = next((c for p, c, _ in rows if p == 'ROOT'), None)
    if root is None: return np.zeros(1), np.zeros(1, dtype=int), np.zeros(1, dtype=int)
    idx, par, delay = {root: 0}, {}, [0.0]
    for p, c, d in rows:
        if c == root or c in idx: continue
        idx[c] = len(delay); delay.append(max(d, 0.0)); par[c] = p
    n = len(delay); parent = np.zeros(n, dtype=int)
    for c, i in idx.items():
        if i > 0: parent[i] = idx.get(par[c], 0)
    depth = np.zeros(n, dtype=int)
    for i in range(1, n):
        k, dd = i, 0
        while k != 0 and dd <= n: k = parent[k]; dd += 1
        depth[i] = dd
    return np.array(delay), parent, depth

labels = {}
for ln in open(f'{DATA_DIR}/label.txt'):
    if ':' in ln:
        lab, eid = ln.strip().split(':', 1); labels[eid.strip()] = 0 if lab.strip().lower() == 'non-rumor' else 1
events = []
for ln in open(f'{DATA_DIR}/source_tweets.txt', encoding='utf-8', errors='replace'):
    parts = ln.rstrip('\n').split('\t')
    if len(parts) < 2 or parts[0].strip() not in labels: continue
    eid = parts[0].strip(); d, p, dep = read_tree(f'{DATA_DIR}/tree/{eid}.txt')
    events.append(dict(id=eid, text=parts[1], y=labels[eid], delay=d, parent=p, depth=dep))
Y = np.array([e['y'] for e in events]); N = len(events)

want = set(open(IDS_FILE).read().split())
te_idx = np.array([i for i, e in enumerate(events) if e['id'] in want])
tr_idx = np.array([i for i in range(N) if i not in set(te_idx.tolist())])
print(f'[SPLIT] test events read from {IDS_FILE}: {len(te_idx)} of {len(want)} ids found')
assert len(te_idx) == 298 and int(Y[te_idx].sum()) == 223, 'test set does not match the BERT pipeline: STOP'
TEST_IDS = [events[i]['id'] for i in te_idx]

# ------------------------------------------------------------------ windows and caches
def restrict(ev, w):
    d, p, dep = ev['delay'], ev['parent'], ev['depth']
    if w is None: return d, p, dep
    keep = d <= w; keep[0] = True
    while True:
        new = keep & keep[p]; new[0] = True
        if new.sum() == keep.sum(): break
        keep = new
    newid = np.cumsum(keep) - 1
    return d[keep], newid[p[keep]], dep[keep]

def build_cache(ev, w):
    d, p, dep = restrict(ev, w); n = len(d)
    is_reply = np.ones(n, dtype=np.float32); is_reply[0] = 0.0
    feats = np.stack([np.log1p(d) / 8.0, np.minimum(dep, 10) / 10.0, is_reply], 1).astype(np.float32)
    order = np.argsort(d[1:], kind='stable') + 1
    seq = np.r_[0, order[:MAX_STEPS - 1]].astype(int)
    has_child = np.zeros(n, bool); has_child[p[1:]] = True
    leaves = sorted([i for i in range(1, n) if not has_child[i]] or [0], key=lambda i: d[i])[:MAX_BRANCH]
    paths = []
    for l in leaves:
        path, k = [l], l
        while k != 0 and len(path) <= n: k = int(p[k]); path.append(k)
        paths.append(path[::-1][:MAX_BLEN])
    deg = np.ones(n); np.add.at(deg, np.arange(1, n), 1); np.add.at(deg, p[1:], 1)
    src = np.r_[np.arange(1, n), p[1:], np.arange(n)]; dst = np.r_[p[1:], np.arange(1, n), np.arange(n)]
    return dict(n=n, feats=feats, seq=seq, paths=paths, src=src, dst=dst, w=(1.0 / np.sqrt(deg[src] * deg[dst])).astype(np.float32))

CACHE = {}
def cache_for(setting):
    if setting not in CACHE:
        CACHE[setting] = [build_cache(e, EARLY_MIN if setting == '30 min' else None) for e in events]
    return CACHE[setting]

cnt = Counter()
for i in tr_idx: cnt.update(events[i]['text'].split())          # vocabulary from training posts only
vocab = {w: k + 2 for k, (w, _) in enumerate(cnt.most_common(10000))}; V = len(vocab) + 2
def enc(t, L=50):
    ids = [vocab.get(w, 1) for w in t.split()][:L]; return ids + [0] * (L - len(ids))
IDS = torch.tensor([enc(e['text']) for e in events], dtype=torch.long)

# ------------------------------------------------------------------ models
class TextEnc(nn.Module):
    def __init__(s, V, E=128): super().__init__(); s.emb = nn.Embedding(V, E, padding_idx=0)
    def forward(s, ids):
        m = (ids > 0).float().unsqueeze(-1); return (s.emb(ids) * m).sum(1) / m.sum(1).clamp(min=1)

class CNNText(nn.Module):
    def __init__(s, V, E=128):
        super().__init__(); s.emb = nn.Embedding(V, E); s.conv = nn.Conv1d(E, 100, 3); s.fc = nn.Linear(100, 1)
    def forward(s, ids): return s.fc(F.relu(s.conv(s.emb(ids).permute(0, 2, 1))).max(-1)[0]).squeeze(-1)

class SeqRNN(nn.Module):
    def __init__(s, V, E=128, H=128):
        super().__init__(); s.enc = TextEnc(V, E); s.inp = nn.Linear(E + 3, H); s.lstm = nn.LSTM(H, H, batch_first=True); s.fc = nn.Linear(H, 1)
    def forward(s, ids, X, lens):
        B, T, _ = X.shape; tx = torch.zeros(B, T, s.enc.emb.embedding_dim); tx[:, 0, :] = s.enc(ids)
        z = F.relu(s.inp(torch.cat([tx, X], -1)))
        _, (h, _) = s.lstm(nn.utils.rnn.pack_padded_sequence(z, lens, batch_first=True, enforce_sorted=False))
        return s.fc(h[-1]).squeeze(-1)

class BranchLSTM(nn.Module):
    def __init__(s, V, E=128, H=128):
        super().__init__(); s.enc = TextEnc(V, E); s.inp = nn.Linear(E + 3, H); s.lstm = nn.LSTM(H, H, batch_first=True); s.fc = nn.Linear(H, 1)
    def forward(s, ids, X, lens, ev, B):
        NB, T, _ = X.shape; tx = torch.zeros(NB, T, s.enc.emb.embedding_dim); tx[:, 0, :] = s.enc(ids)[ev]
        z = F.relu(s.inp(torch.cat([tx, X], -1)))
        _, (h, _) = s.lstm(nn.utils.rnn.pack_padded_sequence(z, lens, batch_first=True, enforce_sorted=False))
        pooled = torch.zeros(B, h.size(-1)).index_add_(0, ev, h[-1])
        c = torch.zeros(B).index_add_(0, ev, torch.ones(NB)).clamp(min=1).unsqueeze(1)
        return s.fc(pooled / c).squeeze(-1)

class GCN(nn.Module):                      # 2-layer GCN (32, 16); source-post embedding is added to every node
    def __init__(s, V, E=128):
        super().__init__(); s.enc = TextEnc(V, E)
        s.w1 = nn.Linear(1 + E, 32, bias=False); s.b1 = nn.Parameter(torch.zeros(32))
        s.w2 = nn.Linear(32, 16, bias=False);    s.b2 = nn.Parameter(torch.zeros(16)); s.fc = nn.Linear(16, 1)
    def forward(s, ids, x, A, gid, B):
        x = torch.cat([x, s.enc(ids)[gid]], -1)
        h = F.relu(torch.sparse.mm(A, s.w1(x)) + s.b1); h = F.relu(torch.sparse.mm(A, s.w2(h)) + s.b2)
        pooled = torch.zeros(B, h.size(-1)).index_add_(0, gid, h)
        n = torch.zeros(B).index_add_(0, gid, torch.ones(len(gid))).clamp(min=1).unsqueeze(1)
        return s.fc(pooled / n).squeeze(-1)

def seq_batch(cache, b):
    L = [len(cache[i]['seq']) for i in b]; T = max(L); X = np.zeros((len(b), T, 3), np.float32)
    for k, i in enumerate(b): c = cache[i]; X[k, :L[k]] = c['feats'][c['seq']]
    return IDS[b], torch.tensor(X), torch.tensor(L)

def branch_batch(cache, b):
    paths, evs = [], []
    for k, i in enumerate(b):
        for p in cache[i]['paths']: paths.append((i, p)); evs.append(k)
    L = [len(p) for _, p in paths]; T = max(L); X = np.zeros((len(paths), T, 3), np.float32)
    for r, (i, p) in enumerate(paths): X[r, :len(p)] = cache[i]['feats'][p]
    return IDS[b], torch.tensor(X), torch.tensor(L), torch.tensor(evs), len(b)

def graph_batch(cache, b, temporal):
    xs, rows, cols, vals, gid, off = [], [], [], [], [], 0
    for k, i in enumerate(b):
        c = cache[i]; xs.append(c['feats'][:, :1] if temporal else np.ones((c['n'], 1), np.float32))
        rows.append(c['src'] + off); cols.append(c['dst'] + off); vals.append(c['w']); gid.append(np.full(c['n'], k)); off += c['n']
    idx = torch.tensor(np.stack([np.concatenate(rows), np.concatenate(cols)]), dtype=torch.long)
    A = torch.sparse_coo_tensor(idx, torch.tensor(np.concatenate(vals)), (off, off)).coalesce()
    return torch.tensor(np.concatenate(xs)), A, torch.tensor(np.concatenate(gid)), len(b)

# ------------------------------------------------------------------ train / evaluate
def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average='binary', pos_label=1, zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y, p, average='macro', zero_division=0)
    return dict(acc=accuracy_score(y, p), P=pr, R=rc, F1=f1, mP=pm, mR=rm, mF1=fm, collapsed=int(len(set(p.tolist())) == 1))

PW = torch.tensor(float((Y[tr_idx] == 0).sum() / max(1, (Y[tr_idx] == 1).sum())))   # same weighting as the BERT runs

def run(kind, setting, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    cache = cache_for(setting) if kind != 'CNN-Text' else None
    if kind == 'CNN-Text':      model = CNNText(V);      fwd = lambda m, b: m(IDS[b])
    elif kind == 'RNN':         model = SeqRNN(V);       fwd = lambda m, b: m(*seq_batch(cache, b))
    elif kind == 'Branch-LSTM': model = BranchLSTM(V);   fwd = lambda m, b: m(*branch_batch(cache, b))
    else:
        temporal = kind == 'Temporal-GNN'; model = GCN(V); fwd = lambda m, b: m(IDS[b], *graph_batch(cache, b, temporal))
    opt = torch.optim.Adam(model.parameters(), lr=LR); rng = np.random.RandomState(seed); last = 0.0
    for ep in range(EPOCHS):
        model.train(); perm = rng.permutation(len(tr_idx)); tot = 0.0
        for i in range(0, len(perm), BATCH):
            b = tr_idx[perm[i:i + BATCH]]
            loss = F.binary_cross_entropy_with_logits(fwd(model, b), torch.tensor(Y[b], dtype=torch.float32), pos_weight=PW)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += loss.item() * len(b)
        last = tot / len(tr_idx)
    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(te_idx), 64): preds += (torch.sigmoid(fwd(model, te_idx[i:i + 64])) > 0.5).long().tolist()
    m = metrics(Y[te_idx], preds); m['train_loss'] = last; m['pred'] = [int(p) for p in preds]; return m

# ------------------------------------------------------------------ main
print(f'[DATA] {N} events, rumor={int(Y.sum())}, non-rumor={int((1 - Y).sum())}')
print(f'[SPLIT] train={len(tr_idx)}  test={len(te_idx)}  (test rumor={int(Y[te_idx].sum())})')
for s_ in ('full thread', '30 min'):
    nn_ = [c['n'] for c in cache_for(s_)]; print(f'[THREAD] {s_:12s} mean posts = {np.mean(nn_):.1f}  median = {np.median(nn_):.0f}  max = {max(nn_)}')
maj = metrics(Y[te_idx], np.ones(len(te_idx), int))
print(f"[SANITY] always-rumor: acc={maj['acc']:.4f} F1={maj['F1']:.4f} macro-F1={maj['mF1']:.4f}   pos_weight={float(PW):.3f}\n")

PLAN = [('CNN-Text', 'source post only'), ('RNN', '30 min'), ('Branch-LSTM', '30 min'),
        ('Propagation-GNN', '30 min'), ('Temporal-GNN', '30 min')]
RES, t0 = {}, time.time()
for kind, setting in PLAN:
    runs = []
    for sd in SEEDS:
        m = run(kind, setting, sd); runs.append(m)
        print(f"  {kind:16s} {setting:16s} seed {sd}: acc={m['acc']:.4f} rumor P/R/F1={m['P']:.4f}/{m['R']:.4f}/{m['F1']:.4f} "
              f"macroF1={m['mF1']:.4f} loss={m['train_loss']:.3f}{'  <-- ONE CLASS' if m['collapsed'] else ''} [{(time.time()-t0)/60:.1f} min]")
    RES[f'{kind} | {setting}'] = runs
    json.dump(dict(test_ids=TEST_IDS, seeds=SEEDS, results=RES), open(OUT_JSON, 'w'))     # saved to Drive after every method

def ms(runs, k):
    v = np.array([r[k] for r in runs]); return v.mean(), (v.std(ddof=STD_DDOF) if len(v) > 1 else 0.0)
print('\n' + '=' * 96); print(f'mean +- SD over {len(SEEDS)} seeds (ddof={STD_DDOF}); test = {len(te_idx)} events')
print(f"{'model | setting':34s}{'acc':>16s}{'rumor F1':>16s}{'macro-F1':>16s}{'non-rumor F1 (approx)':>26s}")
for key, runs in RES.items():
    print(f'{key:34s}' + ''.join(f'{ms(runs, k)[0]:9.4f}+-{ms(runs, k)[1]:.4f}' for k in ('acc', 'F1', 'mF1'))
          + f"{2 * ms(runs, 'mF1')[0] - ms(runs, 'F1')[0]:20.4f}")
print(f'\nSaved: {OUT_JSON}')


# ============================================================================
# %% Baseline tests (twitter15_baseline_tests.csv)
# ============================================================================
import json, glob, numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
ROOT = '/content/drive/MyDrive/rumor_revision'; T15 = '/content/drive/MyDrive/Twitter1516/twitter15'

Bj = json.load(open(f'{ROOT}/twitter15_baselines_matched.json'))
order = open(f'{ROOT}/twitter15_test_ids.txt').read().split()          # BERT test order
pos = {i: k for k, i in enumerate(Bj['test_ids'])}; pi = np.array([pos[i] for i in order])
lab = {}
for l in open(f'{T15}/label.txt'):
    if ':' in l: a, b = l.strip().split(':', 1); lab[b.strip()] = 0 if a.strip().lower() == 'non-rumor' else 1
y = np.load(f'{ROOT}/runs/twitter15/proposed_seed42.npz')['y'].astype(int)
assert np.array_equal(np.array([lab[i] for i in order]), y), 'labels do not align: STOP'
print('alignment OK')

PR = {k.split(' | ')[0]: np.stack([np.array(r['pred'])[pi] for r in v]) for k, v in Bj['results'].items()}
for m in ['bert_early', 'proposed']:
    ps = []
    for s in (42, 43, 44):
        z = np.load(f'{ROOT}/runs/twitter15/{m}_seed{s}.npz'); t = json.load(open(f'{ROOT}/runs/twitter15/{m}_seed{s}.json'))['threshold']
        ps.append((z['P'][:, -1] >= t).astype(int))
    PR[m] = np.stack(ps)

def f1p(y, p): tp=((p==1)&(y==1)).sum(-1); fp=((p==1)&(y==0)).sum(-1); fn=((p==0)&(y==1)).sum(-1); return 2*tp/np.maximum(2*tp+fp+fn,1)
def macro(y, p): return (f1p(y, p) + f1p(1-y, 1-p)) / 2
rng = np.random.default_rng(0)
def test(A, B, met, nb=5000):
    a, b = PR[A], PR[B]; n = len(y); obs = (met(y, a) - met(y, b)).mean(); boots = np.empty(nb); perm = np.empty(nb)
    for k in range(nb):
        i = rng.integers(0, n, n); boots[k] = (met(y[i], a[:, i]) - met(y[i], b[:, i])).mean()
        sw = rng.random(n) < .5; perm[k] = (met(y, np.where(sw, b, a)) - met(y, np.where(sw, a, b))).mean()
    return obs, *np.percentile(boots, [2.5, 97.5]), (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (nb + 1)

out = []
for A in ['bert_early', 'proposed']:
    for B in ['CNN-Text', 'RNN', 'Branch-LSTM', 'Propagation-GNN', 'Temporal-GNN']:
        for nm, met in (('macroF1', macro), ('rumorF1', lambda y, p: f1p(y, p))):
            out.append((f'{A} - {B}', nm, *test(A, B, met)))
df = pd.DataFrame(out, columns=['comparison', 'metric', 'diff', 'ci_lo', 'ci_hi', 'p_perm'])
df['p_holm'] = multipletests(df.p_perm, method='holm')[1]
print(df.round(4).to_string(index=False)); df.to_csv(f'{ROOT}/analysis/twitter15_baseline_tests.csv', index=False)


# ============================================================================
# %% BERT variants vs source-only BERT (twitter15_vs_sourceonly.csv)
# ============================================================================
import json, numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
ROOT = '/content/drive/MyDrive/rumor_revision'

def load(folder, m):
    P, y = [], None
    for s in (42, 43, 44):
        z = np.load(f'{ROOT}/{folder}/twitter15/{m}_seed{s}.npz'); t = json.load(open(f'{ROOT}/{folder}/twitter15/{m}_seed{s}.json'))['threshold']
        P.append((z['P'][:, -1] >= t).astype(int)); y = z['y'].astype(int)
    return np.stack(P), y
PR, ys = {}, []
PR['source_only'], y0 = load('runs_sourceonly', 'bert_early'); ys.append(y0)
for m in ['bert_early', 'lambda0', 'no_temporal_pairing', 'proposed']:
    PR[m], y = load('runs', m); ys.append(y)
assert all(np.array_equal(ys[0], a) for a in ys), 'test labels differ: STOP'; y = ys[0]

def f1p(y, p): tp=((p==1)&(y==1)).sum(-1); fp=((p==1)&(y==0)).sum(-1); fn=((p==0)&(y==1)).sum(-1); return 2*tp/np.maximum(2*tp+fp+fn,1)
def macro(y, p): return (f1p(y, p) + f1p(1-y, 1-p)) / 2
p0 = PR['source_only']
print('source-only: acc %.4f | rumor F1 %.4f±%.4f | non-rumor F1 %.4f | macro-F1 %.4f±%.4f' % (
    (p0 == y).mean(), f1p(y, p0).mean(), f1p(y, p0).std(ddof=1), f1p(1-y, 1-p0).mean(), macro(y, p0).mean(), macro(y, p0).std(ddof=1)))

rng = np.random.default_rng(0)
def test(A, B, met, nb=5000):
    a, b = PR[A], PR[B]; n = len(y); obs = (met(y, a) - met(y, b)).mean(); boots = np.empty(nb); perm = np.empty(nb)
    for k in range(nb):
        i = rng.integers(0, n, n); boots[k] = (met(y[i], a[:, i]) - met(y[i], b[:, i])).mean()
        sw = rng.random(n) < .5; perm[k] = (met(y, np.where(sw, b, a)) - met(y, np.where(sw, a, b))).mean()
    return obs, *np.percentile(boots, [2.5, 97.5]), (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (nb + 1)
out = [(f'{A} - source_only', nm, *test(A, 'source_only', met))
       for A in ['bert_early', 'lambda0', 'no_temporal_pairing', 'proposed']
       for nm, met in (('macroF1', macro), ('rumorF1', f1p))]
df = pd.DataFrame(out, columns=['comparison', 'metric', 'diff', 'ci_lo', 'ci_hi', 'p_perm'])
df['p_holm'] = multipletests(df.p_perm, method='holm')[1]
print(df.round(4).to_string(index=False)); df.to_csv(f'{ROOT}/analysis/twitter15_vs_sourceonly.csv', index=False)


# ============================================================================
# %% Sensitivity to lambda / tau and F1 by observation time
# ============================================================================
# ===== Twitter15: lambda / tau sensitivity + performance by observation time =====
from google.colab import drive; drive.mount('/content/drive')
import os, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score

ROOT = '/content/drive/MyDrive/rumor_revision'
DATA = '/content/drive/MyDrive/Twitter1516/twitter15'
DS, SEEDS, RUN_TRAINING = 'twitter15', [42, 43, 44], True
GRID = {'lam0.1': (0.1, 0.5), 'lam0.5': (0.5, 0.5), 'lam1.0': (1.0, 0.5),     # (lambda, tau); defaults are 0.3 and 0.5
        'tau0.1': (0.3, 0.1), 'tau0.3': (0.3, 0.3), 'tau1.0': (0.3, 1.0)}
assert os.path.exists(f'{ROOT}/revision_experiments.py')

if RUN_TRAINING:                                    # finished runs are skipped, so a disconnect only costs the run in progress
    for tag, (lam, tau) in GRID.items():
        cmd = (f"python {ROOT}/revision_experiments.py --dataset {DS} --data-dir {DATA} "
               f"--out-dir {ROOT}/runs_sens/{tag} --methods proposed --seeds {' '.join(map(str, SEEDS))} "
               f"--lam {lam} --tau {tau}")
        print('>>>', tag)
        !{cmd}

def load(folder, m, seeds):
    out = {}
    for s in seeds:
        jp = f'{folder}/{m}_seed{s}.json'
        if not os.path.exists(jp): continue
        r = json.load(open(jp)); z = np.load(jp.replace('.json', '.npz'))
        y = z['y'].astype(int); pred = (z['P'][:, -1] >= r['threshold']).astype(int); st = r['stability']
        out[s] = dict(lam=r['lam'], tau=r['tau'], rumorF1=f1_score(y, pred), macroF1=f1_score(y, pred, average='macro'),
                      ttd_first=r['ttd']['ttd_first'], ttd_stable=r['ttd']['ttd_stable'], flip=st['flip_rate_all'],
                      ndrift=st['drift_consec_all'] / st['inter_event_dist'], by_ck=r['by_checkpoint'])
    return out

rows = []
def add(label, folder, m):
    d = load(folder, m, SEEDS)
    if not d: print('missing:', label); return
    ss = sorted(d); f = lambda k: np.mean([d[s][k] for s in ss])
    rows.append(dict(setting=label, seeds=len(ss), lam=d[ss[0]]['lam'] if m != 'lambda0' else 0.0, tau=d[ss[0]]['tau'],
                     rumorF1=f('rumorF1'), macroF1=f('macroF1'), ttd_first=f('ttd_first'), ttd_stable=f('ttd_stable'),
                     flip=f('flip'), norm_drift=f('ndrift')))
add('lambda=0 (existing)', f'{ROOT}/runs/{DS}', 'lambda0')
for tag in GRID: add(tag, f'{ROOT}/runs_sens/{tag}/{DS}', 'proposed')
add('lambda=0.3, tau=0.5 (Proposed)', f'{ROOT}/runs/{DS}', 'proposed')
df = pd.DataFrame(rows); print(df.round(4).to_string(index=False)); df.to_csv(f'{ROOT}/analysis/{DS}_sensitivity.csv', index=False)

ck = ['1', '2', '5', '10', '15', '20', '30']; tab = []
for m in ['bert_early', 'lambda0', 'no_temporal_pairing', 'proposed']:
    d = load(f'{ROOT}/runs/{DS}', m, SEEDS)
    if d: tab.append([m] + [np.mean([d[s]['by_ck'][c] for s in d]) for c in ck])
print('\nrumor F1 by observation time (min):')
print(pd.DataFrame(tab, columns=['method'] + [f'{c} min' for c in ck]).round(4).to_string(index=False))
