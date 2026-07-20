"""
twitter15_ablation.py
======================
Time-Aware Contrastive Early Rumor Detection — Twitter15 ablation study.
Fully self-contained (no local imports) so it can be dropped into its own
repo/notebook as-is.

This is the Twitter15 counterpart of weibo_ablation.py. The pipeline,
snapshot construction, model, and ablation grid are identical to the paper's
methodology (Sec. III) and to the Weibo script; the only dataset-specific
differences are:
  - DATASET_NAME / output filenames -> 'twitter15'
  - default text encoder -> 'bert-base-uncased' (Twitter15 is English-only,
    so the paper's ablation uses BERT-base rather than multilingual BERT;
    see Table "Encoder" row in the Twitter15/Weibo ablation table)
  - MIN_EXPECTED_EVENTS sanity check lowered to match the known Twitter15
    release size (1,490 events: 753 rumor / 737 non-rumor)

Implements, following the paper:
  - Early-stage event snapshot: source post + replies within a time window,
    capped at a fraction of total replies (Sec. III-B, Definition 3).
  - Transformer text encoder + permutation-invariant aggregation
    (mean / cls / max / attention) over the snapshot (Sec. III-D, Eq. 10).
  - Hybrid objective: supervised BCE + time-aware InfoNCE contrastive loss
    between an early snapshot (t1) and a later snapshot (t2) of the same
    event (Sec. III-D, Eq. 13; Algorithm 1).
  - Time-to-Detection (TTD): earliest cutoff at which the model is both
    confident and correct for each test event.
  - Full ablation grid: component ablations, lambda sweep, tau sweep,
    window sweep, aggregation sweep (Sec. IV-F).

Expected data layout (under --data-dir):
    events.txt        one event per line containing 'eid:<id>' and
                       'label:<0|1>' tokens (whitespace/tab separated;
                       extra tokens are ignored)
    <name>.zip         zip of per-event JSON files named '<eid>.json',
                       each a JSON list of posts:
                       [{"text": "...", "t"/"time"/"created_at"/"timestamp": <unix_ts>}, ...]
                       (the earliest post by timestamp is treated as the
                       source post)

Usage:
    python twitter15_ablation.py --data-dir ./data/twitter15 --out-dir ./runs/twitter15 --inspect
    python twitter15_ablation.py --data-dir ./data/twitter15 --out-dir ./runs/twitter15
    python twitter15_ablation.py --data-dir ./data/twitter15 --out-dir ./runs/twitter15 \
        --shard-tags agg_attention tau_0.1 tau_0.3

Resumable: re-running skips any variant_tag already present in
results_twitter15.csv under --out-dir; nothing is ever rerun or overwritten.
"""

import os
import csv
import json
import math
import time
import random
import zipfile
import argparse
import traceback

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'
torch.backends.cudnn.benchmark = True
if DEVICE.type == 'cuda':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# Known-good Twitter15 release used in the paper: 1,490 events
# (753 rumor / 737 non-rumor). Guard against a corrupted/mismatched
# events.txt <-> zip pairing silently training on a tiny subset for hours.
MIN_EXPECTED_EVENTS = 1000

DATASET_NAME = 'twitter15'


def make_log(out_dir):
    log_path = os.path.join(out_dir, 'run_log.txt')
    os.makedirs(out_dir, exist_ok=True)

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line)
        with open(log_path, 'a') as f:
            f.write(line + "\n")
    return log


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------
def inspect_files(data_dir):
    """Run this before the full grid to sanity-check the assumed file format."""
    events_txt = os.path.join(data_dir, 'events.txt')
    print("=== events.txt (first 3 lines) ===")
    if os.path.exists(events_txt):
        with open(events_txt, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= 3:
                    break
                print(repr(line))
    else:
        print(f"NOT FOUND: {events_txt}")

    zips = [f for f in os.listdir(data_dir) if f.lower().endswith('.zip')] if os.path.isdir(data_dir) else []
    print("\n=== zip files found ===", zips)
    if zips:
        with zipfile.ZipFile(os.path.join(data_dir, zips[0]), 'r') as zf:
            names = zf.namelist()[:5]
            print("First 5 entries in zip:", names)
            if names:
                with zf.open(names[0]) as fh:
                    sample = fh.read(500).decode('utf-8', errors='replace')
                    print(f"\n=== sample content of {names[0]} (first 500 chars) ===")
                    print(sample)


def _parse_time_field(post):
    for key in ('t', 'time', 'created_at', 'timestamp'):
        if key in post:
            v = post[key]
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    raise KeyError(f"no recognizable time field in post: {list(post.keys())}")


def load_dataset(data_dir, log, val_frac=0.1, test_frac=0.2):
    events_txt = os.path.join(data_dir, 'events.txt')
    zip_candidates = [f for f in os.listdir(data_dir) if f.lower().endswith('.zip')] \
        if os.path.isdir(data_dir) else []
    if not os.path.exists(events_txt) or not zip_candidates:
        raise FileNotFoundError(
            f"Expected {events_txt} and a posts zip in {data_dir}. Run with --inspect first."
        )
    posts_zip = os.path.join(data_dir, zip_candidates[0])

    extract_dir = os.path.join(data_dir, 'posts_extracted')
    if not os.path.isdir(extract_dir):
        with zipfile.ZipFile(posts_zip, 'r') as zf:
            zf.extractall(extract_dir)

    json_index = {}
    for root, _, files in os.walk(extract_dir):
        for fn in files:
            if fn.lower().endswith('.json'):
                json_index[os.path.splitext(fn)[0]] = os.path.join(root, fn)

    events = []
    with open(events_txt, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t') if '\t' in line else line.split()
            eid, label = None, None
            for tok in parts:
                if tok.startswith('eid:'):
                    eid = tok.split(':', 1)[1]
                elif tok.startswith('label:'):
                    label = int(tok.split(':', 1)[1])
            if eid is None or label is None:
                log(f"WARNING: could not parse eid/label from line: {line[:80]}")
                continue
            if eid not in json_index:
                log(f"WARNING: no post json found for eid {eid}, skipping")
                continue

            with open(json_index[eid], 'r', encoding='utf-8') as pf:
                content = pf.read().strip()
            try:
                raw_posts = json.loads(content)
                if isinstance(raw_posts, dict):
                    raw_posts = [raw_posts]
            except json.JSONDecodeError:
                raw_posts = [json.loads(l) for l in content.splitlines() if l.strip()]

            timed = []
            for rp in raw_posts:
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
            posts = [{'text': text, 't_min': (t - t0) / 60.0} for t, text in timed]
            events.append({'event_id': eid, 'label': label, 'posts': posts})

    if not events:
        raise RuntimeError("Parsed 0 events — check events.txt / post-json format with --inspect.")

    random.shuffle(events)
    n = len(events)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    return {
        'test': events[:n_test],
        'val': events[n_test:n_test + n_val],
        'train': events[n_test + n_val:],
    }


# ---------------------------------------------------------------------------
# 2. Early-stage snapshot construction (Definition 3)
# ---------------------------------------------------------------------------
def make_snapshot(event, window_min, max_reply_frac=0.10):
    posts = event['posts']
    source = posts[0]
    replies = [p for p in posts[1:] if p['t_min'] <= window_min]
    cap = max(0, math.floor((len(posts) - 1) * max_reply_frac))
    replies = replies[:cap] if cap > 0 else replies[:0]
    return [source] + replies


_SNAPSHOT_TEXT_CACHE = {}
_TOKEN_CACHE = {}


def cached_snapshot_text(event, window_min, max_reply_frac):
    key = (event['event_id'], window_min, max_reply_frac)
    cached = _SNAPSHOT_TEXT_CACHE.get(key)
    if cached is not None:
        return cached
    snap = make_snapshot(event, window_min, max_reply_frac)
    text = " [SEP] ".join(p['text'] for p in snap if p['text'])
    _SNAPSHOT_TEXT_CACHE[key] = text
    return text


def get_cached_encoding(tokenizer, event, window_min, max_reply_frac, max_len):
    key = (id(tokenizer), event['event_id'], window_min, max_reply_frac, max_len)
    cached = _TOKEN_CACHE.get(key)
    if cached is not None:
        return cached
    text = cached_snapshot_text(event, window_min, max_reply_frac)
    enc = tokenizer(text, truncation=True, max_length=max_len)
    _TOKEN_CACHE[key] = enc
    return enc


def warm_token_cache(tokenizer, all_events, window_min, max_reply_frac, max_len):
    for e in all_events:
        get_cached_encoding(tokenizer, e, window_min, max_reply_frac, max_len)


class RumorDataset(Dataset):
    def __init__(self, events, window_min):
        self.events = events
        self.window_min = window_min

    def __len__(self):
        return len(self.events)

    def __getitem__(self, idx):
        return self.events[idx]


def collate_builder(tokenizer, window_min, use_temporal_pairs, max_len=256):
    def collate(batch):
        labels = torch.tensor([e['label'] for e in batch], dtype=torch.float)
        t1_encs = [get_cached_encoding(tokenizer, e, window_min, 0.10, max_len) for e in batch]
        enc_t1 = tokenizer.pad(t1_encs, padding=True, return_tensors='pt')

        enc_t2 = None
        if use_temporal_pairs:
            t2_encs = [get_cached_encoding(tokenizer, e, window_min * 2, 0.30, max_len) for e in batch]
            enc_t2 = tokenizer.pad(t2_encs, padding=True, return_tensors='pt')
        return enc_t1, enc_t2, labels
    return collate


# ---------------------------------------------------------------------------
# 3. Model (Sec. III-D)
# ---------------------------------------------------------------------------
class EventEncoder(nn.Module):
    def __init__(self, encoder_name='bert-base-uncased', agg='mean'):
        super().__init__()
        self.bert = AutoModel.from_pretrained(encoder_name)
        self.agg = agg
        hidden = self.bert.config.hidden_size
        if agg == 'attention':
            self.attn_w = nn.Linear(hidden, 1)
        self.hidden = hidden

    def forward(self, enc):
        out = self.bert(**{k: v.to(DEVICE, non_blocking=True) for k, v in enc.items()})
        tok = out.last_hidden_state
        mask = enc['attention_mask'].to(DEVICE, non_blocking=True).unsqueeze(-1)

        if self.agg == 'cls':
            h = tok[:, 0, :]
        elif self.agg == 'mean':
            summed = (tok * mask).sum(1)
            h = summed / mask.sum(1).clamp(min=1e-6)
        elif self.agg == 'max':
            tok_masked = tok.masked_fill(mask == 0, -1e9)
            h = tok_masked.max(1).values
        elif self.agg == 'attention':
            scores = self.attn_w(tok)
            scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)
            w = torch.softmax(scores, dim=1)
            h = (tok * w).sum(1)
        else:
            raise ValueError(f"unknown agg {self.agg}")
        return h


class RumorModel(nn.Module):
    def __init__(self, encoder_name='bert-base-uncased', agg='mean'):
        super().__init__()
        self.encoder = EventEncoder(encoder_name, agg)
        self.classifier = nn.Linear(self.encoder.hidden, 1)

    def forward(self, enc):
        h = self.encoder(enc)
        logit = self.classifier(h).squeeze(-1)
        return logit, h


def info_nce(h1, h2, tau=0.5):
    h1 = F.normalize(h1, dim=-1)
    h2 = F.normalize(h2, dim=-1)
    logits = h1 @ h2.t() / tau
    targets = torch.arange(h1.size(0), device=h1.device)
    return F.cross_entropy(logits, targets)


_TOKENIZER_CACHE = {}
_STATE_DICT_CACHE = {}


def get_tokenizer(encoder_name):
    if encoder_name not in _TOKENIZER_CACHE:
        _TOKENIZER_CACHE[encoder_name] = AutoTokenizer.from_pretrained(encoder_name)
    return _TOKENIZER_CACHE[encoder_name]


def build_model(encoder_name, agg):
    model = RumorModel(encoder_name, agg).to(DEVICE)
    if encoder_name not in _STATE_DICT_CACHE:
        _STATE_DICT_CACHE[encoder_name] = {k: v.clone() for k, v in model.encoder.bert.state_dict().items()}
    else:
        model.encoder.bert.load_state_dict(_STATE_DICT_CACHE[encoder_name])
    return model


# ---------------------------------------------------------------------------
# 4. Train / eval for one ablation configuration
# ---------------------------------------------------------------------------
def run_experiment(data, tag, log, ckpt_dir, encoder_name='bert-base-uncased',
                    agg='mean', window_min=30, lam=0.3, tau=0.5,
                    use_contrastive=True, use_temporal_pairs=True,
                    epochs=20, batch_size=32, lr=2e-5, weight_decay=1e-2):
    log(f"START {tag} (encoder={encoder_name}, agg={agg}, window={window_min}, "
        f"lam={lam}, tau={tau}, contrastive={use_contrastive}, temporal_pairs={use_temporal_pairs})")

    tokenizer = get_tokenizer(encoder_name)
    model = build_model(encoder_name, agg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

    use_pairs = use_temporal_pairs and use_contrastive
    collate = collate_builder(tokenizer, window_min, use_pairs)

    all_events = data['train'] + data['val'] + data['test']
    warm_token_cache(tokenizer, all_events, window_min, 0.10, 256)
    if use_pairs:
        warm_token_cache(tokenizer, all_events, window_min * 2, 0.30, 256)

    pin = (DEVICE.type == 'cuda')
    train_loader = DataLoader(
        RumorDataset(data['train'], window_min), shuffle=True, batch_size=batch_size,
        collate_fn=collate, pin_memory=pin, num_workers=2, persistent_workers=True, prefetch_factor=4,
    )
    eval_batch_size = max(batch_size * 4, batch_size)
    eval_kwargs = dict(batch_size=eval_batch_size, collate_fn=collate, pin_memory=pin,
                        num_workers=2, persistent_workers=True, prefetch_factor=4, shuffle=False)
    val_loader = DataLoader(RumorDataset(data['val'], window_min), **eval_kwargs)
    test_loader = DataLoader(RumorDataset(data['test'], window_min), **eval_kwargs)

    best_val_f1, best_state = -1, None
    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()
        for enc_t1, enc_t2, labels in train_loader:
            labels = labels.to(DEVICE, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                logit, h1 = model(enc_t1)
                loss = F.binary_cross_entropy_with_logits(logit, labels)
                if use_contrastive and enc_t2 is not None:
                    _, h2 = model(enc_t2)
                    loss = loss + lam * info_nce(h1, h2, tau=tau)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        val_metrics = evaluate(model, val_loader)
        log(f"{tag} epoch {epoch + 1}/{epochs} val_f1={val_metrics['f1']:.4f} "
            f"epoch_time={time.time() - epoch_start:.1f}s")
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, f'ckpt_{DATASET_NAME}_{tag}.pt'))

    test_metrics = evaluate(model, test_loader)
    ttd = compute_ttd(model, tokenizer, data['test'])

    row = {
        'dataset': DATASET_NAME, 'variant_tag': tag, 'encoder': encoder_name,
        'aggregation': agg, 'window_min': window_min, 'lambda': lam, 'tau': tau,
        'use_contrastive': use_contrastive, 'use_temporal_pairs': use_temporal_pairs,
        'accuracy': test_metrics['acc'], 'precision': test_metrics['prec'],
        'recall': test_metrics['rec'], 'f1': test_metrics['f1'], 'ttd_min': ttd,
    }
    log(f"DONE {tag} -> {row}")
    return row


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_logits, all_labels = [], []
    for enc_t1, _, labels in loader:
        with torch.amp.autocast('cuda', enabled=USE_AMP):
            logit, _ = model(enc_t1)
        all_logits.append(logit.float().cpu())
        all_labels.append(labels)
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels).numpy()
    preds = (torch.sigmoid(logits) > 0.5).numpy().astype(int)
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
    return {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1}


@torch.no_grad()
def compute_ttd(model, tokenizer, test_events, cutoffs=(1, 2, 5, 10, 15, 20, 30, 45, 60),
                 max_len=256, threshold=0.5):
    model.eval()
    per_event_ttd = []
    for e in test_events:
        detected_at = cutoffs[-1]
        for c in cutoffs:
            text = cached_snapshot_text(e, c, 0.10)
            enc = tokenizer([text], padding=True, truncation=True, max_length=max_len, return_tensors='pt')
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                logit, _ = model(enc)
            prob = torch.sigmoid(logit.float()).item()
            pred = int(prob > threshold)
            confident = abs(prob - 0.5) > 0.15
            if confident and pred == e['label']:
                detected_at = c
                break
        per_event_ttd.append(detected_at)
    return float(np.mean(per_event_ttd))


# ---------------------------------------------------------------------------
# 5. Ablation grid (Sec. IV-F)
# ---------------------------------------------------------------------------
def build_experiment_list(default_encoder, epochs, batch_size):
    D = dict(encoder_name=default_encoder, agg='mean', window_min=30, lam=0.3, tau=0.5,
              use_contrastive=True, use_temporal_pairs=True, epochs=epochs, batch_size=batch_size)
    exps = [
        dict(tag='full_model', **D),
        dict(tag='bert_only', **{**D, 'use_contrastive': False, 'use_temporal_pairs': False, 'lam': 0.0}),
        dict(tag='plus_contrastive', **D),
        dict(tag='no_temporal_pairing', **{**D, 'use_temporal_pairs': False}),
    ]
    for lam in [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]:
        exps.append(dict(tag=f'lambda_{lam}', **{**D, 'lam': lam}))
    for tau in [0.1, 0.3, 0.5, 0.7, 1.0]:
        exps.append(dict(tag=f'tau_{tau}', **{**D, 'tau': tau}))
    for w in [5, 10, 15, 20, 30, 45, 60]:
        exps.append(dict(tag=f'window_{w}min', **{**D, 'window_min': w}))
    for agg in ['mean', 'cls', 'max', 'attention']:
        exps.append(dict(tag=f'agg_{agg}', **{**D, 'agg': agg}))
    # Encoder sweep: the paper's Twitter15/Weibo ablation table compares
    # BERT-base against RoBERTa-base and DistilBERT for Twitter15.
    for enc in ['bert-base-uncased', 'roberta-base', 'distilbert-base-uncased']:
        if enc != default_encoder:
            exps.append(dict(tag=f'encoder_{enc.split("-")[0]}', **{**D, 'encoder_name': enc}))
    return exps


TABLE_ORDER = [
    'full_model', 'bert_only', 'plus_contrastive', 'no_temporal_pairing',
    'lambda_0.0', 'lambda_0.1', 'lambda_0.3', 'lambda_0.5', 'lambda_0.7', 'lambda_1.0',
    'tau_0.1', 'tau_0.3', 'tau_0.5', 'tau_0.7', 'tau_1.0',
    'window_5min', 'window_10min', 'window_15min', 'window_20min',
    'window_30min', 'window_45min', 'window_60min',
    'agg_mean', 'agg_cls', 'agg_max', 'agg_attention',
    'encoder_roberta', 'encoder_distilbert',
]
FIELDNAMES = ['dataset', 'variant_tag', 'encoder', 'aggregation', 'window_min',
              'lambda', 'tau', 'use_contrastive', 'use_temporal_pairs',
              'accuracy', 'precision', 'recall', 'f1', 'ttd_min']


def csv_path(out_dir):
    return os.path.join(out_dir, f'results_{DATASET_NAME}.csv')


def init_or_load_csv(out_dir):
    path = csv_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(path):
        with open(path, 'w', newline='') as f:
            csv.DictWriter(f, fieldnames=FIELDNAMES).writeheader()
    rows = {}
    with open(path, 'r', newline='') as f:
        for r in csv.DictReader(f):
            rows[r['variant_tag']] = r
    return rows


def append_row(out_dir, row):
    path = csv_path(out_dir)
    write_header = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def build_markdown_table(rows_by_tag):
    lines = ["| Variant | Accuracy | Precision | Recall | F1 | TTD |",
             "|---------|----------|-----------|--------|----|----|"]
    for tag in TABLE_ORDER:
        r = rows_by_tag.get(tag)
        if r is None:
            lines.append(f"| {tag} | — | — | — | — | — |")
            continue
        lines.append(f"| {tag} | {float(r['accuracy']):.4f} | {float(r['precision']):.4f} | "
                      f"{float(r['recall']):.4f} | {float(r['f1']):.4f} | {float(r['ttd_min']):.4f} |")
    return "\n".join(lines)


def print_markdown_table(out_dir, rows_by_tag):
    table = build_markdown_table(rows_by_tag)
    print("\n" + table + "\n")
    with open(os.path.join(out_dir, f'results_{DATASET_NAME}_table.md'), 'w') as f:
        f.write(f"# {DATASET_NAME} ablation results (updated {time.strftime('%Y-%m-%d %H:%M:%S')})\n\n")
        f.write(table + "\n")


def format_eta(seconds):
    if seconds is None:
        return "n/a"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--encoder', default='bert-base-uncased',
                     help='Twitter15 is English-language; the paper uses BERT-base by default.')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--shard-tags', nargs='*', default=None,
                     help='Restrict this run to a subset of ablation tags (see TABLE_ORDER above).')
    ap.add_argument('--inspect', action='store_true', help='Print sample file contents and exit.')
    args = ap.parse_args()

    if args.inspect:
        inspect_files(args.data_dir)
        return

    log = make_log(args.out_dir)
    log(f"Using device: {DEVICE}")
    data = load_dataset(args.data_dir, log)
    log(f"Twitter15 loaded: {len(data['train'])} train / {len(data['val'])} val / {len(data['test'])} test events")

    total_events = sum(len(data[s]) for s in ('train', 'val', 'test'))
    if total_events < MIN_EXPECTED_EVENTS:
        raise RuntimeError(
            f"Only {total_events} events loaded (expected >= {MIN_EXPECTED_EVENTS}). "
            f"Check events.txt / the posts zip with --inspect before burning GPU time."
        )

    all_exps = build_experiment_list(args.encoder, args.epochs, args.batch_size)
    exp_by_tag = {e['tag']: e for e in all_exps}
    ordered_tags = [t for t in TABLE_ORDER if t in exp_by_tag]
    ordered_tags += [t for t in exp_by_tag if t not in ordered_tags]

    rows_by_tag = init_or_load_csv(args.out_dir)
    completed = set(rows_by_tag.keys())
    remaining_tags = [t for t in ordered_tags if t not in completed]
    if args.shard_tags:
        shard_set = set(args.shard_tags)
        remaining_tags = [t for t in remaining_tags if t in shard_set]
        log(f"SHARD_TAGS active — this run will only do: {remaining_tags}")

    log(f"Completed: {len(completed)}/{len(ordered_tags)}. Remaining (this run): {len(remaining_tags)}.")
    print_markdown_table(args.out_dir, rows_by_tag)

    exp_durations = []
    grid_total = len(ordered_tags)
    session_total = len(remaining_tags)
    ckpt_dir = os.path.join(args.out_dir, 'checkpoints')

    for i, tag in enumerate(remaining_tags):
        exp_cfg = exp_by_tag[tag]
        avg_dur = np.mean(exp_durations) if exp_durations else None
        eta = avg_dur * (session_total - i) if avg_dur else None
        log(f"Current experiment: {tag} | progress: {i}/{session_total} "
            f"| grid: {len(completed) + i}/{grid_total} | ETA: {format_eta(eta)}")

        t0 = time.time()
        try:
            row = run_experiment(data, log=log, ckpt_dir=ckpt_dir, **exp_cfg)
        except Exception:
            log(f"FAILED {tag}:\n{traceback.format_exc()}")
            continue
        dur = time.time() - t0
        exp_durations.append(dur)

        append_row(args.out_dir, row)
        rows_by_tag[tag] = {k: str(v) for k, v in row.items()}
        log(f"Completed: {len(completed) + i + 1}/{grid_total} (grid) | experiment_time={dur:.1f}s")
        print_markdown_table(args.out_dir, rows_by_tag)

    log(f"Finished. Results at {csv_path(args.out_dir)}")
    print_markdown_table(args.out_dir, rows_by_tag)


if __name__ == '__main__':
    main()
