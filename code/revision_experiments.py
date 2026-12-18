#!/usr/bin/env python3
"""
revision_experiments.py
=======================
Experiments needed for the MDPI revision of "time-aware contrastive learning for
early rumor detection".  ONE pipeline, applied identically to all four datasets and
to every method, so that the new tables are directly comparable.

What it produces (per dataset x method x seed) -> <out-dir>/<dataset>/<method>_seed<S>.json (+ .npz)
  1. STRICTLY CAUSAL evaluation (Reviewers I.3, III.1)
       * observation at time t = source post + every reply with timestamp <= t
         (no use of the final reply count; the "first 10 % of replies" cap is NOT used)
       * F1 etc. at the fixed limit W = 30 min
       * fixed-reply-count rule as a robustness check (first k replies, k = 1,3,5,10)
  2. TTD with ONE definition, ONE cap W, for every method (Reviewers I.1, II.3, III.4)
       * ttd_first   : earliest checkpoint whose prediction is correct   (events never correct -> W)
       * ttd_stable  : earliest checkpoint from which the prediction stays correct until W
       * coverage_first / coverage_stable : fraction of test events detected within W
       * label-free commit rule: first checkpoint with confidence >= --commit-conf
         (commit time, committed fraction, accuracy/F1 of the committed decisions)
  3. Temporal stability (Reviewers I.2, III.3)
       * within-event representation drift (cosine distance) between consecutive observation
         times (5,10,20,30 min) and to the final observation, plus the mean distance between
         DIFFERENT events (reference scale); reported over all pairs and over pairs where the
         observed content actually changed
       * prediction flip rate between consecutive observation times; fraction of events that flip
  4. Multi-seed ablations under the same pipeline (Reviewer II.2, II.4, II.5, III.2)
       methods:
         bert_early            supervised loss only (the BERT-Early baseline, same pipeline)
         proposed              supervised + lambda * InfoNCE(early snapshot, LATER snapshot of same event)
         no_temporal_pairing   supervised + lambda * InfoNCE(snapshot, random half of the SAME snapshot)
                               -> contrastive term still present, but the pair is NOT temporal
         lambda0               like 'proposed' but weight 0 (explains the lambda=0 vs "no contrastive" gap)

Datasets / expected layout (same loaders as in your repository notebooks):
  twitter15, weibo : <data-dir>/events.txt  (tokens 'eid:<id>' and 'label:<0|1>')  + one *.zip of <eid>.json
  twitter16        : <data-dir> is the folder that contains label.txt, source_tweets.txt, tree/
  pheme            : <data-dir> is the folder that contains the *-all-rnr-threads directories

Splits: --split legacy (default) reproduces the splits of your original runs
  (twitter15/weibo: seed-42 shuffle, 70/10/20; twitter16/pheme: stratified 70/15/15, random_state=42)
  --split stratified uses a stratified 70/15/15 split for every dataset.

Example:
  python revision_experiments.py --dataset pheme --data-dir /data/pheme --out-dir runs
  python revision_experiments.py --dataset twitter15 --data-dir /data/twitter15 --out-dir runs \
         --methods bert_early proposed --seeds 42 43 44
Resumable: finished (dataset, method, seed) runs are skipped.
"""
import os, re, sys, json, math, time, glob, random, zipfile, argparse, traceback
from bisect import bisect_right
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, f1_score

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'

W = 30                                   # maximum observation window (min) for every method
CKPTS = [1, 2, 5, 10, 15, 20, 30]        # observation times at which predictions are made
STAB = [5, 10, 20, 30]                   # observation times used for drift / flips
COUNT_K = [1, 3, 5, 10]                  # fixed-reply-count rule
TRAIN_TIMES = [5, 10, 15, 20, 30]        # observation times sampled during training (same for all methods)

# dataset specific settings = what your original notebooks used
DATASET_CFG = {
    'twitter15': dict(encoder='bert-base-uncased',             pos_weight=False, tune_threshold=False),
    'twitter16': dict(encoder='bert-base-uncased',             pos_weight=True,  tune_threshold=False),
    'pheme':     dict(encoder='bert-base-uncased',             pos_weight=True,  tune_threshold=True),
    'weibo':     dict(encoder='bert-base-multilingual-cased',  pos_weight=False, tune_threshold=False),
}
METHODS_ALL = ['bert_early', 'proposed', 'no_temporal_pairing', 'lambda0']


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def make_log(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'run_log.txt')

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    return log


# ----------------------------------------------------------------------------------
# Event = {'id','label','source','times':[min,...] sorted,'texts':[...] | None,'depths':[...] | None}
# ----------------------------------------------------------------------------------
def _parse_time_field(post):
    for key in ('t', 'time', 'created_at', 'timestamp'):
        if key in post:
            try:
                return float(post[key])
            except (TypeError, ValueError):
                continue
    raise KeyError('no time field')


def load_twitter15_weibo(data_dir, log):
    """Same parsing as twitter15_ablation.py / weibo_ablation.py (event order preserved)."""
    events_txt = os.path.join(data_dir, 'events.txt')
    zips = [f for f in os.listdir(data_dir) if f.lower().endswith('.zip')]
    assert os.path.exists(events_txt) and zips, f'need events.txt and a zip in {data_dir}'
    extract_dir = os.path.join(data_dir, 'posts_extracted')
    if not os.path.isdir(extract_dir):
        with zipfile.ZipFile(os.path.join(data_dir, zips[0])) as zf:
            zf.extractall(extract_dir)
    index = {}
    for root, _, files in os.walk(extract_dir):
        for fn in files:
            if fn.lower().endswith('.json'):
                index[os.path.splitext(fn)[0]] = os.path.join(root, fn)
    events = []
    with open(events_txt, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t') if '\t' in line else line.split()
            eid = label = None
            for tok in parts:
                if tok.startswith('eid:'):
                    eid = tok.split(':', 1)[1]
                elif tok.startswith('label:'):
                    label = int(tok.split(':', 1)[1])
            if eid is None or label is None or eid not in index:
                continue
            content = open(index[eid], encoding='utf-8').read().strip()
            try:
                raw = json.loads(content)
                if isinstance(raw, dict):
                    raw = [raw]
            except json.JSONDecodeError:
                raw = [json.loads(l) for l in content.splitlines() if l.strip()]
            timed = []
            for rp in raw:
                text = rp.get('text') or rp.get('content') or ''
                if not text:
                    continue
                try:
                    t = _parse_time_field(rp)
                except KeyError:
                    continue
                timed.append((t, text))
            if not timed:
                continue
            timed.sort(key=lambda x: x[0])
            t0 = timed[0][0]
            events.append({'id': eid, 'label': label, 'source': timed[0][1],
                           'times': [max(0.0, (t - t0) / 60.0) for t, _ in timed[1:]],
                           'texts': [tx for _, tx in timed[1:]], 'depths': None})
    return events


def load_pheme(root, log):
    fmt = "%a %b %d %H:%M:%S %z %Y"
    events = []
    dirs = (glob.glob(os.path.join(root, '*-all-rnr-threads', 'rumours', '*')) +
            glob.glob(os.path.join(root, '*-all-rnr-threads', 'non-rumours', '*')))
    for d in dirs:
        if not os.path.isdir(d):
            continue
        label = 1 if os.path.basename(os.path.dirname(d)) == 'rumours' else 0
        tid = os.path.basename(d)
        src_files = glob.glob(os.path.join(d, 'source-tweets', '*.json'))
        if not src_files:
            continue
        try:
            src = json.load(open(src_files[0], encoding='utf-8'))
            src_text, src_time = src['text'], datetime.strptime(src['created_at'], fmt)
        except Exception:
            continue
        reps = []
        rd = os.path.join(d, 'reactions')
        if os.path.isdir(rd):
            for rp in glob.glob(os.path.join(rd, '*.json')):
                try:
                    r = json.load(open(rp, encoding='utf-8'))
                    if str(r.get('id')) == str(tid):
                        continue
                    reps.append((datetime.strptime(r['created_at'], fmt), r['text']))
                except Exception:
                    continue
        reps.sort(key=lambda x: x[0])
        events.append({'id': tid, 'label': label, 'source': src_text,
                       'times': [max(0.0, (t - src_time).total_seconds() / 60.0) for t, _ in reps],
                       'texts': [tx for _, tx in reps], 'depths': None})
    return events


_TREE_EDGE_RE = re.compile(
    r"\['([^']*)',\s*'([^']*)',\s*'([^']*)'\]\s*->\s*\['([^']*)',\s*'([^']*)',\s*'([^']*)'\]")
_LABEL_MAP16 = {"non-rumor": 0, "false": 1, "true": 1, "unverified": 1}


def _parse_tree_file(path):
    parent_of, order = {}, []
    with open(path, encoding='utf-8') as f:
        for line in f:
            m = _TREE_EDGE_RE.match(line.strip())
            if not m:
                continue
            p_uid, _, _, c_uid, _, c_delay = m.groups()
            try:
                delay = float(c_delay)
            except ValueError:
                continue
            if c_uid not in parent_of:
                parent_of[c_uid] = (p_uid, delay)
                order.append(c_uid)

    def depth_of(uid, seen=None):
        seen = seen or set()
        if uid == 'ROOT' or uid not in parent_of or uid in seen:
            return 0
        seen.add(uid)
        return 1 + depth_of(parent_of[uid][0], seen)

    rts = []
    for uid in order:
        p, delay = parent_of[uid]
        if p == 'ROOT':
            continue
        rts.append((max(0.0, delay), depth_of(uid) - 1))
    rts.sort(key=lambda x: x[0])
    return rts


def load_twitter16(root, log, prefix='twitter16'):
    """Same parsing as the twitter16 notebook. NOTE: this dataset has NO reply text; replies are
    retweets (delay, depth) only -> the observation is source text + a '[structure]' descriptor."""
    labels = {}
    for line in open(os.path.join(root, 'label.txt'), encoding='utf-8'):
        line = line.strip()
        if line:
            lab, tid = line.split(':')
            labels[tid] = _LABEL_MAP16[lab]
    src = {}
    for line in open(os.path.join(root, 'source_tweets.txt'), encoding='utf-8'):
        line = line.rstrip('\n').rstrip('\r')
        if line:
            tid, text = line.split('\t', 1)
            src[tid] = text
    events = []
    for tid, label in labels.items():
        p = os.path.join(root, 'tree', f'{tid}.txt')
        if tid not in src or not os.path.exists(p):
            continue
        rts = _parse_tree_file(p)
        events.append({'id': f'{prefix}_{tid}', 'label': label, 'source': src[tid],
                       'times': [d for d, _ in rts], 'texts': None, 'depths': [x for _, x in rts]})
    return events


def split_events(events, dataset, mode, seed=42):
    labels = np.array([e['label'] for e in events])
    idx = np.arange(len(events))
    if mode == 'legacy' and dataset in ('twitter15', 'weibo'):
        ev = list(events)
        random.Random(42).shuffle(ev)       # identical to random.seed(42); random.shuffle(events)
        n = len(ev); n_test, n_val = int(n * 0.2), int(n * 0.1)
        return ev[n_test + n_val:], ev[n_test:n_test + n_val], ev[:n_test]
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=labels, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=labels[tmp], random_state=seed)
    return [events[i] for i in tr], [events[i] for i in va], [events[i] for i in te]


# ----------------------------------------------------------------------------------
# Causal observations
# ----------------------------------------------------------------------------------
def n_obs(ev, t=None, k=None):
    """number of replies observed: all replies with timestamp <= t (time rule) or the first k (count rule)"""
    return min(k, len(ev['times'])) if k is not None else bisect_right(ev['times'], t)


def eff_n(ev, n, max_replies):
    return n if ev['texts'] is None else min(n, max_replies)


def descriptor(times, depths):
    n = len(times)
    if n == 0:
        return '[structure] retweets=0'
    return (f'[structure] retweets={n} mean_delay={sum(times)/n:.2f}min max_delay={max(times):.2f}min '
            f'max_depth={max(depths)} mean_depth={sum(depths)/n:.2f}')


def obs_text(ev, n, max_replies, subset_rng=None):
    """text of the observation containing the first n replies (only information up to that point).
    subset_rng -> a random half of those replies (the NON-temporal view used by 'no_temporal_pairing')."""
    n = eff_n(ev, n, max_replies)
    ids = list(range(n))
    if subset_rng is not None and n > 1:
        keep = sorted(subset_rng.sample(ids, max(1, n // 2)))
    else:
        keep = ids
    if ev['texts'] is None:
        return ev['source'] + ' [SEP] ' + descriptor([ev['times'][i] for i in keep], [ev['depths'][i] for i in keep])
    return ev['source'] + ''.join(' [SEP] ' + ev['texts'][i] for i in keep)


# ----------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------
class RumorModel(nn.Module):
    def __init__(self, encoder_name):
        super().__init__()
        self.bert = AutoModel.from_pretrained(encoder_name)
        self.classifier = nn.Linear(self.bert.config.hidden_size, 1)

    def forward(self, enc):
        out = self.bert(**{k: v.to(DEVICE) for k, v in enc.items() if k in ('input_ids', 'attention_mask', 'token_type_ids')})
        mask = enc['attention_mask'].to(DEVICE).unsqueeze(-1).to(out.last_hidden_state.dtype)
        h = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-6)   # mean pooling
        return self.classifier(h).squeeze(-1), h


def info_nce(h1, h2, tau):
    a, b = F.normalize(h1.float(), dim=-1), F.normalize(h2.float(), dim=-1)
    return F.cross_entropy(a @ b.t() / tau, torch.arange(a.size(0), device=a.device))


@torch.no_grad()
def predict(model, tok, texts, bs, max_len):
    model.eval()
    probs, hs = [], []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors='pt')
        with torch.amp.autocast('cuda', enabled=USE_AMP):
            logit, h = model(enc)
        probs.append(torch.sigmoid(logit.float()).cpu())
        hs.append(h.float().cpu())
    return torch.cat(probs).numpy(), torch.cat(hs)


def best_threshold(y, p):
    best_t, best_f = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def cls_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
    try:
        auc = float(roc_auc_score(y, p))
    except ValueError:
        auc = float('nan')
    return dict(accuracy=float(accuracy_score(y, pred)), precision=float(pr), recall=float(rc), f1=float(f1), auc=auc)


# ----------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------
def train_model(method, train, val, args, dcfg, seed, log):
    set_seed(seed)
    enc_name = args.encoder or dcfg['encoder']
    tok = AutoTokenizer.from_pretrained(enc_name)
    model = RumorModel(enc_name).to(DEVICE)
    lam = args.lam if method in ('proposed', 'no_temporal_pairing') else 0.0
    paired = method in ('proposed', 'no_temporal_pairing', 'lambda0')
    ytr = np.array([e['label'] for e in train])
    pw = torch.tensor(max(1, (ytr == 0).sum()) / max(1, (ytr == 1).sum()), device=DEVICE) if dcfg['pos_weight'] else None
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = max(1, math.ceil(len(train) / args.batch_size) * args.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    yval = np.array([e['label'] for e in val])
    val_texts = [obs_text(e, n_obs(e, t=W), args.max_replies) for e in val]
    best_score, best_state, best_ep = -1, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        rng = random.Random(f'{seed}-{ep}')
        order = list(range(len(train))); rng.shuffle(order)
        tot, nb = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            batch = [train[j] for j in order[i:i + args.batch_size]]
            if len(batch) < 2:
                continue
            anchors, positives = [], []
            for e in batch:
                s = rng.choice(TRAIN_TIMES)
                n1 = n_obs(e, t=s)
                anchors.append(obs_text(e, n1, args.max_replies))
                if method in ('proposed', 'lambda0'):
                    positives.append(obs_text(e, n_obs(e, t=min(2 * s, 2 * W)), args.max_replies))   # LATER snapshot (training only)
                elif method == 'no_temporal_pairing':
                    positives.append(obs_text(e, n1, args.max_replies, subset_rng=rng))           # same time, random subset
            labels = torch.tensor([e['label'] for e in batch], dtype=torch.float, device=DEVICE)
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                logit, h1 = model(tok(anchors, padding=True, truncation=True, max_length=args.max_len, return_tensors='pt'))
                loss = bce(logit.float(), labels)
                if paired:
                    _, h2 = model(tok(positives, padding=True, truncation=True, max_length=args.max_len, return_tensors='pt'))
                    loss = loss + lam * info_nce(h1, h2, args.tau)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss.detach()); nb += 1
        pv, _ = predict(model, tok, val_texts, args.eval_batch_size, args.max_len)
        thr = best_threshold(yval, pv) if dcfg['tune_threshold'] else 0.5
        score = f1_score(yval, (pv >= thr).astype(int), zero_division=0)
        log(f'{method} seed{seed} epoch {ep}/{args.epochs} loss={tot/max(nb,1):.4f} val_f1@{W}min={score:.4f}')
        if score > best_score:
            best_score, best_ep = score, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    pv, _ = predict(model, tok, val_texts, args.eval_batch_size, args.max_len)
    thr = best_threshold(yval, pv) if dcfg['tune_threshold'] else 0.5
    return model, tok, thr, best_ep, best_score


# ----------------------------------------------------------------------------------
# Evaluation: causal protocol, TTD, stability
# ----------------------------------------------------------------------------------
def cosdist(a, b):
    return 1.0 - (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1).numpy()


def evaluate_all(model, tok, thr, test, args):
    y = np.array([e['label'] for e in test])
    n = len(test)
    P = np.zeros((n, len(CKPTS))); NOBS = np.zeros((n, len(CKPTS)), dtype=int); H = {}
    for ci, t in enumerate(CKPTS):
        texts = [obs_text(e, n_obs(e, t=t), args.max_replies) for e in test]
        NOBS[:, ci] = [eff_n(e, n_obs(e, t=t), args.max_replies) for e in test]
        P[:, ci], h = predict(model, tok, texts, args.eval_batch_size, args.max_len)
        if t in STAB:
            H[t] = h
    ci_of = {t: i for i, t in enumerate(CKPTS)}
    out = {'n_test': int(n), 'n_pos': int(y.sum()), 'threshold': thr}

    # 1) causal, fixed time limit W
    out['at_W'] = cls_metrics(y, P[:, ci_of[W]], thr)
    out['by_checkpoint'] = {str(t): cls_metrics(y, P[:, ci_of[t]], thr)['f1'] for t in CKPTS}

    # 1b) fixed reply-count rule
    PK = {}
    for k in COUNT_K:
        texts = [obs_text(e, n_obs(e, k=k), args.max_replies) for e in test]
        PK[k], _ = predict(model, tok, texts, args.eval_batch_size, args.max_len)
    out['count_rule_f1'] = {str(k): cls_metrics(y, PK[k], thr)['f1'] for k in COUNT_K}

    # 2) TTD (same cap W for every method)
    pred = (P >= thr).astype(int)
    C = (pred == y[:, None])
    first = np.array([CKPTS[int(np.argmax(r))] if r.any() else W for r in C])
    stable = []
    for r in C:
        ok = [i for i in range(len(CKPTS)) if r[i:].all()]
        stable.append(CKPTS[ok[0]] if ok else W)
    stable = np.array(stable)
    out['ttd'] = dict(ttd_first=float(first.mean()), coverage_first=float(C.any(1).mean()),
                      ttd_stable=float(stable.mean()), coverage_stable=float(C[:, -1].mean()),
                      cap=W, checkpoints=CKPTS)
    conf = np.maximum(P, 1 - P)
    commit_idx = np.array([int(np.argmax(r >= args.commit_conf)) if (r >= args.commit_conf).any() else len(CKPTS) - 1 for r in conf])
    committed = np.array([(r >= args.commit_conf).any() for r in conf])
    dec = pred[np.arange(n), commit_idx]
    out['commit'] = dict(conf=args.commit_conf, mean_commit_time=float(np.mean([CKPTS[i] for i in commit_idx])),
                         committed_fraction=float(committed.mean()), decision_accuracy=float((dec == y).mean()),
                         decision_f1=float(f1_score(y, dec, zero_division=0)))

    # 3) stability
    si = [ci_of[t] for t in STAB]
    consec = list(zip(STAB[:-1], STAB[1:]))
    tofinal = [(t, STAB[-1]) for t in STAB[:-1]]

    def drift(pairs):
        d, ch = [], []
        for a, b in pairs:
            d.append(cosdist(H[a], H[b])); ch.append(NOBS[:, ci_of[a]] != NOBS[:, ci_of[b]])
        d, ch = np.concatenate(d), np.concatenate(ch)
        return float(d.mean()), (float(d[ch].mean()) if ch.any() else float('nan')), float(ch.mean())

    rs = np.random.RandomState(0)
    inter = []
    for t in STAB:
        i, j = rs.randint(0, n, 20000), rs.randint(0, n, 20000)
        m = i != j
        inter.append(cosdist(H[t][i[m]], H[t][j[m]]).mean())
    dc = drift(consec); df = drift(tofinal)

    def flips(pairs):
        f, ch = [], []
        for a, b in pairs:
            f.append(pred[:, ci_of[a]] != pred[:, ci_of[b]]); ch.append(NOBS[:, ci_of[a]] != NOBS[:, ci_of[b]])
        f, ch = np.concatenate(f), np.concatenate(ch)
        return float(f.mean()), (float(f[ch].mean()) if ch.any() else float('nan'))

    fl = flips(consec)
    anyflip = np.zeros(n, dtype=bool)
    for a, b in consec:
        anyflip |= pred[:, ci_of[a]] != pred[:, ci_of[b]]
    out['stability'] = dict(drift_consec_all=dc[0], drift_consec_changed=dc[1], frac_pairs_changed=dc[2],
                            drift_final_all=df[0], drift_final_changed=df[1],
                            inter_event_dist=float(np.mean(inter)),
                            flip_rate_all=fl[0], flip_rate_changed=fl[1], events_with_flip=float(anyflip.mean()))
    return out, dict(P=P, y=y, NOBS=NOBS, PK=np.stack([PK[k] for k in COUNT_K], 1))


# ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=list(DATASET_CFG))
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out-dir', default='runs')
    ap.add_argument('--methods', nargs='+', default=['bert_early', 'proposed', 'no_temporal_pairing'], choices=METHODS_ALL)
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--eval-batch-size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--lam', type=float, default=0.3)
    ap.add_argument('--tau', type=float, default=0.5)
    ap.add_argument('--max-len', type=int, default=256)
    ap.add_argument('--max-replies', type=int, default=30, help='memory cap on replies concatenated per observation')
    ap.add_argument('--commit-conf', type=float, default=0.9)
    ap.add_argument('--encoder', default=None)
    ap.add_argument('--split', choices=['legacy', 'stratified'], default='legacy')
    ap.add_argument('--limit-events', type=int, default=0, help='debug: keep only N events')
    args = ap.parse_args()

    out_dir = os.path.join(args.out_dir, args.dataset)
    log = make_log(out_dir)
    dcfg = dict(DATASET_CFG[args.dataset])
    log(f'device={DEVICE} dataset={args.dataset} args={vars(args)}')
    loader = {'twitter15': load_twitter15_weibo, 'weibo': load_twitter15_weibo,
              'twitter16': load_twitter16, 'pheme': load_pheme}[args.dataset]
    if args.dataset in ('twitter15', 'twitter16') and os.path.exists(os.path.join(args.data_dir, 'label.txt')):
        # ACL2017 release (label.txt, source_tweets.txt, tree/): retweet timings only, NO reply text
        ds_name = args.dataset
        loader = lambda d, l: load_twitter16(d, l, ds_name)
        if args.dataset == 'twitter15':
            dcfg['pos_weight'] = True      # ~3:1 rumor imbalance, handled exactly as for twitter16
        log(f'FORMAT: ACL2017 label.txt/tree layout detected for {args.dataset} -> observation = source text + '
            f'[structure] retweet descriptor (no reply text); pos_weight={dcfg["pos_weight"]}')
    events = loader(args.data_dir, log)
    if args.limit_events:
        events = events[:args.limit_events]
    assert events, 'no events parsed'
    y_all = np.array([e['label'] for e in events])
    log(f'LOADED {len(events)} events: rumor(1)={int(y_all.sum())} non-rumor(0)={int((1-y_all).sum())} '
        f'| mean #replies={np.mean([len(e["times"]) for e in events]):.1f} '
        f'| replies within {W} min: mean={np.mean([n_obs(e, t=W) for e in events]):.1f}')
    train, val, test = split_events(events, args.dataset, args.split)
    for nm, s in (('train', train), ('val', val), ('test', test)):
        ys = np.array([e['label'] for e in s])
        log(f'SPLIT {nm}: {len(s)} events, rumor={int(ys.sum())}, non-rumor={int((1-ys).sum())}')
    assert not ({e['id'] for e in train} & {e['id'] for e in test}), 'leakage'

    for seed in args.seeds:
        for method in args.methods:
            tag = f'{method}_seed{seed}'
            jpath = os.path.join(out_dir, tag + '.json')
            if os.path.exists(jpath):
                log(f'SKIP {tag} (done)'); continue
            t0 = time.time()
            try:
                model, tok, thr, best_ep, best_val = train_model(method, train, val, args, dcfg, seed, log)
                res, arrays = evaluate_all(model, tok, thr, test, args)
            except Exception:
                log(f'FAILED {tag}\n{traceback.format_exc()}'); continue
            res.update(dict(dataset=args.dataset, method=method, seed=seed, epochs=args.epochs, best_epoch=best_ep,
                            best_val_f1=best_val, encoder=args.encoder or dcfg['encoder'], split=args.split,
                            lam=args.lam, tau=args.tau, max_replies=args.max_replies, max_len=args.max_len,
                            n_train=len(train), n_val=len(val), runtime_s=time.time() - t0))
            np.savez_compressed(os.path.join(out_dir, tag + '.npz'), **arrays)
            json.dump(res, open(jpath, 'w'), indent=1)
            log(f'DONE {tag}: F1@{W}min={res["at_W"]["f1"]:.4f} TTD_first={res["ttd"]["ttd_first"]:.2f} '
                f'cov_first={res["ttd"]["coverage_first"]:.3f} drift={res["stability"]["drift_consec_all"]:.4f} '
                f'flip={res["stability"]["flip_rate_all"]:.4f} ({res["runtime_s"]/60:.1f} min)')
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    log('ALL DONE')


if __name__ == '__main__':
    main()
