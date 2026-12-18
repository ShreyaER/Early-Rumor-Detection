# Weibo pipeline used for the revision (one configuration: stratified split, multilingual BERT, <=5 epochs,
# 64 tokens per post, seeds 42/123/2024). Run once with MAX_REPLIES = 30 and once with MAX_REPLIES = 10,
# then run notebooks/weibo_recompute.py. Exported from one Colab cell.

# WEIBO REVISION EXPERIMENTS  -  paste this whole file into ONE Colab cell (Runtime > GPU) and run.
# Reads events.txt + "posts (3).zip" from your Drive folder weibo_ablation (no copy cell needed).
# This takes hours. If Colab disconnects, run the same cell again: finished runs are loaded from Drive.
# RESUME VERSION: the run folder is hardcoded below, and the 6 finished methods are never retrained.

DATA_DIR = "/content/drive/MyDrive/weibo_ablation"
EVENTS_FILE, POSTS_ZIP = "events.txt", "posts (3).zip"
DATASET = "weibo"
ENCODER = "bert-base-multilingual-cased"
SEEDS = [42, 123, 2024]
SPLIT_SEED = 42
W = 30.0                  # observation window, minutes
OBS_TIMES = [5, 10, 20, 30]
FIXED_K = [1, 3, 5, 10]
COMMIT_CONF = 0.9
MAX_REPLIES = 30        # first 10 replies per event are read
MAX_LEN, BATCH, EPOCHS, PATIENCE = 64, 16, 5, 2
LR, WD, LAM, TAU = 2e-5, 1e-2, 0.3, 0.5
TEXT_KEY = "text"         # check the [INPUT CHECK] printout; the other field is "original_text"
SKIP_BARE_REPOSTS = True  # drop replies that are empty or just "转发微博" (Repost Weibo)
EXTRA_LAMBDAS = []        # e.g. [0.1, 0.5, 1.0] to rebuild a small lambda sweep

# ---- RESUME SETTINGS ----
FIXED_RUN_DIR = ""  # folder that holds your finished runs
DONE = ["cnn", "bert_source", "rnn", "branch", "pgnn", "tgnn", "bert_early", "lambda0"]           # finished: stop instead of retraining

MAXN = MAX_REPLIES + 1
EXTRA_CFG = {"TEXT_KEY": TEXT_KEY, "SKIP_BARE_REPOSTS": SKIP_BARE_REPOSTS}
METHODS = [("cnn", "CNN-Text (source text)", "cnn"),
           ("bert_source", "BERT (source text)", "bert_source"),
           ("rnn", "GRU (post sequence)", "rnn"),
           ("branch", "Branch-LSTM", "branch"),
           ("pgnn", "Propagation-GNN", "pgnn"),
           ("tgnn", "Temporal-GNN", "tgnn"),
           ("bert_early", "BERT-Early (30-min snapshot)", "bert_early"),
           ("lambda0", "lambda=0 (random horizons)", "lambda0"),
           ("no_pair", "Without temporal pairing", "no_pair"),
           ("proposed", "Proposed", "proposed")]
LAMBDAS = {}
for l in EXTRA_LAMBDAS:
    METHODS.append((f"proposed_l{l}", f"Proposed lambda={l}", "proposed")); LAMBDAS[f"proposed_l{l}"] = l
TIME_MODELS = {"tgnn"}
DRIFT_KEYS, REF = ["bert_early", "lambda0", "no_pair", "proposed"], "proposed"

def locate(name):
    for folder in [DATA_DIR, "/content"]:
        if os.path.exists(os.path.join(folder, name)):
            return os.path.join(folder, name)
    raise SystemExit(f"Cannot find {name!r} in {DATA_DIR} or /content")

def load_events():
    cache = os.path.join(OUT, f"events_v2_{MAX_REPLIES}_{TEXT_KEY}_{int(SKIP_BARE_REPOSTS)}_{W:g}.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    import re, shutil
    events_path, zip_path = locate(EVENTS_FILE), locate(POSTS_ZIP)
    if zip_path.startswith("/content/drive"):                 # local copy is much faster to read
        local = os.path.join("/content", os.path.basename(zip_path))
        if not os.path.exists(local) or os.path.getsize(local) != os.path.getsize(zip_path):
            shutil.copy(zip_path, local)
        zip_path = local
    zf = zipfile.ZipFile(zip_path)
    names = [n for n in zf.namelist() if not n.endswith("/") and "__MACOSX" not in n
             and not os.path.basename(n).startswith(".")]
    index = {os.path.splitext(os.path.basename(n))[0].strip(): n for n in names}

    lines = [l.rstrip("\n") for l in open(events_path, encoding="utf-8", errors="replace") if l.strip()]
    meta = []
    for l in lines:
        parts = l.split("\t")
        val = lambda x: x.split(":", 1)[-1].strip()
        meta.append((val(parts[0]), int(val(parts[1])), parts[2].split() if len(parts) > 2 else []))

    def stop(reason):                                         # show what is there instead of guessing
        print("\nSTOPPED:", reason)
        print("files in zip:", len(names), "  first ones:", names[:8])
        if names: print("start of first file:", zf.read(names[0])[:600].decode("utf-8", "replace"))
        print("first lines of events.txt:", [l[:200] for l in lines[:2]])
        raise SystemExit("Paste the lines above to Claude.")

    def read_json(key):
        try:
            return json.loads(zf.read(index[key]).decode("utf-8"))
        except Exception:
            return None

    def has_time(p):                                          # real Unix timestamp in seconds
        try:
            return isinstance(p, dict) and float(p["t"]) > 1e8
        except (KeyError, TypeError, ValueError):
            return False

    eid0, _, pids0 = meta[0]
    first = read_json(eid0) if eid0 in index else None
    if isinstance(first, list) and first and has_time(first[0]):
        layout = "one JSON file per event"
    elif pids0 and pids0[0] in index and has_time(read_json(pids0[0])):
        layout = "one JSON file per post"
    else:
        stop("no posts with real timestamps ('t') found, so time-based results cannot be computed")
    print("Zip layout:", layout)

    get = lambda p: str(p.get(TEXT_KEY) or p.get("original_text") or p.get("content") or "").strip()
    bare = lambda s: re.sub(r"[\s。.!！~～]+", "", s) in ("", "转发微博", "轉發微博", "转发")
    pid = lambda p: str(p.get("mid") or p.get("id"))
    events, missing = [], 0
    for c, (eid, y, pids) in enumerate(meta):
        if layout == "one JSON file per event":
            posts = read_json(eid) if eid in index else None
        else:
            posts = []
            for i in pids:
                p = read_json(i) if i in index else None
                if has_time(p):
                    p.setdefault("id", i); posts.append(p)
        posts = [p for p in (posts or []) if has_time(p)]
        if not posts:
            missing += 1; continue
        if not events:
            print("Fields in one post:", list(posts[0].keys()))
        src = next((p for p in posts if eid in (str(p.get("mid")), str(p.get("id")))), None) or min(posts, key=lambda p: float(p["t"]))
        t0 = float(src["t"])
        parent_of = {pid(p): str(p.get("parent")) for p in posts}
        seen, texts, times, par = {pid(src): 0}, [get(src)], [0.0], [0]
        n_all = n_w = n_bare = neg = 0
        for p in sorted((p for p in posts if p is not src), key=lambda p: float(p["t"])):
            d = (float(p["t"]) - t0) / 60
            if d < 0: neg += 1; continue
            s = get(p); n_all += 1; n_w += d <= W
            if bare(s):
                n_bare += 1
                if SKIP_BARE_REPOSTS: continue
            if len(texts) < MAXN:
                a, hops = str(p.get("parent")), 0
                while a not in seen and a in parent_of and hops < 100:
                    a, hops = parent_of[a], hops + 1
                k = seen.get(a, 0)
                seen[pid(p)] = len(texts)
                texts.append(s); times.append(d); par.append(k)
        events.append(dict(id=eid, y=y, text=texts, t=np.array(times), parent=par, rt=[0] * len(texts),
                           n_all=n_all, n_w=n_w, n_bare=n_bare, neg=neg))
        if c % 500 == 0: print(f"  loaded {c}/{len(meta)} events", flush=True)
    if missing > 0.05 * len(meta):
        stop(f"posts missing for {missing} of {len(meta)} events")
    print(f"Events without posts in the zip (left out): {missing}")
    if np.mean([not e["text"][0] for e in events]) > 0.5:
        stop("most source posts have no text; the text field has a different name")
    ones = sum(e["y"] for e in events)
    if ones == 2351 and len(events) == 4664:          # label file uses the opposite convention
        print("Flipping labels so that 1 = rumor (2,313 events)")
        for e in events: e["y"] = 1 - e["y"]
    pickle.dump(events, open(cache, "wb"))
    return events

def describe(ev):
    g = lambda k: np.array([e[k] for e in ev])
    a, w, b, neg = g("n_all"), g("n_w"), g("n_bare"), g("neg")
    kept = np.array([len(e["t"]) - 1 for e in ev])
    say(f"  events={len(ev)} (expected 4664)   rumor={int(Y.sum())} (expected 2313)   non-rumor={int((1 - Y).sum())} (expected 2351)")
    say(f"  replies per event (all time): mean={a.mean():.1f} median={np.median(a):.0f} max={a.max()}")
    say(f"  replies within {W:g} min: mean={w.mean():.1f} median={np.median(w):.0f}   events with >=1: {(w > 0).mean():.3f}")
    say(f"  bare reposts (no real text): {b.sum() / max(a.sum(), 1):.3f} of all replies; skipped={SKIP_BARE_REPOSTS}")
    say(f"  replies actually read by the model (cap {MAX_REPLIES}): mean={kept.mean():.2f}")
    say(f"  negative-delay records dropped: {neg.sum()} in {(neg > 0).sum()} events")

# ───────────────────────── SHARED CODE (no need to edit) ─────────────────────────
import os, glob, json, time, random, pickle, zipfile, hashlib, warnings
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from scipy import stats
from transformers import AutoTokenizer, AutoModel
warnings.filterwarnings("ignore")

if os.path.isdir("/content"):
    os.chdir("/content")
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as e:
        print("Drive not mounted:", e)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEV == "cuda"
print("Device:", DEV, "" if AMP else "  <-- switch Colab runtime to GPU")
BASE_DIR = "/content/drive/MyDrive/paper_final" if os.path.isdir("/content/drive/MyDrive") else "./paper_final"
OUT = os.path.join(BASE_DIR, DATASET)
CFG = dict(DATASET=DATASET, ENCODER=ENCODER, MAXN=MAXN, MAX_LEN=MAX_LEN, BATCH=BATCH, EPOCHS=EPOCHS,
           PATIENCE=PATIENCE, LR=LR, WD=WD, LAM=LAM, TAU=TAU, W=W, OBS=OBS_TIMES, SPLIT_SEED=SPLIT_SEED, **EXTRA_CFG)
TAG = hashlib.md5(json.dumps(CFG, sort_keys=True).encode()).hexdigest()[:8]

# run folder: hardcoded so a changed setting or stale mount cannot silently start an empty folder
if FIXED_RUN_DIR:
    RUN_DIR = FIXED_RUN_DIR
    if not os.path.isdir(RUN_DIR):
        raise SystemExit(f"STOP: {RUN_DIR} not found. Drive is probably not mounted properly. "
                         "Runtime > Restart session, then run this cell again.")
    if os.path.basename(RUN_DIR) != "runs_" + TAG:
        print(f"NOTE: settings hash is runs_{TAG} but the hardcoded folder is {os.path.basename(RUN_DIR)}. "
              "Fine if you only want to resume; a setting differs from the original run otherwise.")
else:
    RUN_DIR = os.path.join(OUT, "runs_" + TAG)          # changing any setting starts a fresh folder
os.makedirs(RUN_DIR, exist_ok=True)
print("RUN_DIR:", RUN_DIR, "| saved runs found:", len(glob.glob(RUN_DIR + "/*_seed*.pkl")), flush=True)
LOG = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def n_at(ev, t):                                     # posts visible at minute t (source = 1)
    return int(np.searchsorted(ev["t"], t, side="right"))

def macro_f1(y, p):
    return f1_score(y, p, average="macro", zero_division=0)

# ───────── load, split, describe ─────────
events = load_events()
events.sort(key=lambda e: e["id"])
Y = np.array([e["y"] for e in events])
N = len(events)
n_test, n_val = int(0.2 * N), int(0.1 * N)
trva, TE = train_test_split(np.arange(N), test_size=n_test, stratify=Y, random_state=SPLIT_SEED)
TR, VA = train_test_split(trva, test_size=n_val, stratify=Y[trva], random_state=SPLIT_SEED)
json.dump({k: [events[i]["id"] for i in v] for k, v in [("train", TR), ("val", VA), ("test", TE)]},
          open(os.path.join(RUN_DIR, "split_ids.json"), "w"))

say("\n" + "=" * 90 + f"\n{DATASET}  settings: {CFG}\n" + "=" * 90)
say("\n[TABLE: data split]   split | rumor | non-rumor | total")
for name, idx in [("Train", TR), ("Validation", VA), ("Test", TE), ("Total", np.arange(N))]:
    say(f"  {name:<11} {int(Y[idx].sum()):>5} {int((1 - Y[idx]).sum()):>6} {len(idx):>6}")
say("\n[TABLE: dataset statistics]")
describe(events)

ex = max(range(N), key=lambda i: (min(n_at(events[i], W), 4), -i))
say(f"\n[INPUT CHECK] event {events[ex]['id']} label={events[ex]['y']}")
for t in (5, W):
    n = n_at(events[ex], t)
    say(f"  visible at {t:g} min: {n} post(s)")
    for j in range(min(n, 6)):
        say(f"     t={events[ex]['t'][j]:7.2f}  text={events[ex]['text'][j][:70]!r}")

# ───────── tokenise ─────────
tok = AutoTokenizer.from_pretrained(ENCODER)
PAD = tok.pad_token_id
say("\nTokenising ...")
TOK = [tok([x if x else "" for x in e["text"]], truncation=True, max_length=MAX_LEN)["input_ids"] for e in events]

M = MAXN
IDS = torch.full((N, M, MAX_LEN), PAD, dtype=torch.long)
FEAT = torch.zeros(N, M, 4)                          # root, depth, retweet, log-time
PAR = torch.zeros(N, M, dtype=torch.long)
for i, e in enumerate(events):
    depth = []
    for j in range(len(e["t"])):
        p = e["parent"][j]
        depth.append(0 if j == 0 else depth[p] + 1)
        PAR[i, j] = p
        FEAT[i, j] = torch.tensor([float(j == 0), min(depth[j], 10) / 10, float(e["rt"][j]),
                                   np.log1p(e["t"][j]) / np.log1p(W)])
        if e["text"][j].strip():
            IDS[i, j, :len(TOK[i][j])] = torch.tensor(TOK[i][j])

# ───────── small baselines ─────────
class Baseline(nn.Module):
    def __init__(self, kind, vocab):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(vocab, 128, padding_idx=PAD)
        d = 128 + 4
        if kind == "cnn":
            self.convs = nn.ModuleList([nn.Conv1d(128, 64, k) for k in (3, 4, 5)])
        elif kind == "rnn":
            self.gru = nn.GRU(d, 64, batch_first=True)
        elif kind == "branch":
            self.cell = nn.LSTMCell(d, 64)
        else:
            self.g1, self.g2 = nn.Linear(d, 64), nn.Linear(64, 64)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(192, 1)        # non-CNN: 64 (sequence/tree) + 128 (source post)

    def textvec(self, ids):
        B, m, L = ids.shape
        flat = ids.reshape(B * m, L)
        has = (flat != PAD).any(1)
        out = torch.zeros(B * m, 128, device=ids.device)
        if has.any():
            f = flat[has]
            e = self.emb(f); mk = (f != PAD).unsqueeze(-1).float()
            out[has] = (e * mk).sum(1) / mk.sum(1)
        return out.reshape(B, m, 128)

    def forward(self, idx, n):
        m = int(n.max()); B = len(idx)
        ids = IDS[idx, :m].to(DEV); feat = FEAT[idx, :m].to(DEV).clone(); par = PAR[idx, :m].to(DEV)
        n = n.to(DEV)
        mask = torch.arange(m, device=DEV)[None, :] < n[:, None]
        if self.kind == "cnn":                       # source post only
            e = self.emb(ids[:, 0]).transpose(1, 2)
            h = torch.cat([F.relu(c(e)).amax(2) for c in self.convs], 1)
            return self.head(self.drop(h)).squeeze(-1)
        ids = ids.masked_fill(~mask[:, :, None], PAD)
        if self.kind not in TIME_MODELS:
            feat[:, :, 3] = 0
        x = torch.cat([self.textvec(ids), feat], -1) * mask[:, :, None]
        r = torch.arange(B, device=DEV)
        if self.kind == "rnn":
            h = self.gru(x)[0][r, n - 1]
        elif self.kind == "branch":                  # LSTM along root-to-leaf branches, mean over leaves
            H, C = [], []
            for j in range(m):
                if j == 0:
                    h0 = c0 = torch.zeros(B, 64, device=DEV)
                else:
                    p = par[:, j].clamp(max=j - 1)
                    h0 = torch.stack(H, 1)[r, p]; c0 = torch.stack(C, 1)[r, p]
                hj, cj = self.cell(x[:, j], (h0, c0)); H.append(hj); C.append(cj)
            H = torch.stack(H, 1)
            child = torch.zeros(B, m, device=DEV)
            if m > 1:
                child = child.scatter_add(1, par[:, 1:], mask[:, 1:].float())
            leaf = (mask & (child == 0)).float()
            h = (H * leaf[:, :, None]).sum(1) / leaf.sum(1, keepdim=True)
        else:                                        # GCN on the reply tree
            P = F.one_hot(par, m).float(); P[:, 0] = 0
            A = P + P.transpose(1, 2) + torch.eye(m, device=DEV)
            A = A * mask[:, :, None] * mask[:, None, :]
            d = A.sum(-1).clamp(min=1)
            A = A / torch.sqrt(d[:, :, None] * d[:, None, :])
            h = F.relu(self.g1(A @ x)); h = F.relu(self.g2(A @ h))
            h = (h * mask[:, :, None]).sum(1) / n[:, None]
        h = torch.cat([h, x[:, 0, :128]], -1)       # keep the source post visible to the classifier
        return self.head(self.drop(h)).squeeze(-1)

NW = torch.tensor([n_at(e, W) for e in events])

@torch.no_grad()
def base_predict(model, idx):
    model.eval()
    pairs = [(i, n) for i in idx for n in range(1, len(events[i]["t"]) + 1)]
    pairs.sort(key=lambda x: x[1])
    out = {i: np.zeros(len(events[i]["t"])) for i in idx}
    for b in range(0, len(pairs), 256):
        ch = pairs[b:b + 256]
        p = torch.sigmoid(model(np.array([c[0] for c in ch]), torch.tensor([c[1] for c in ch]))).cpu().numpy()
        for (i, n), v in zip(ch, p):
            out[i][n - 1] = v
    return [out[i] for i in idx]

def run_baseline(kind, seed):
    seed_all(seed)
    model = Baseline(kind, len(tok)).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, state, bad = (-1, 0), None, 0
    yv = Y[VA]
    for ep in range(30):
        model.train()
        order = np.random.permutation(TR)
        for b in range(0, len(order), 32):
            idx = order[b:b + 32]
            loss = F.binary_cross_entropy_with_logits(model(idx, NW[idx]), torch.tensor(Y[idx]).float().to(DEV))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            lv = torch.cat([model(VA[b:b + 256], NW[VA[b:b + 256]]) for b in range(0, len(VA), 256)]).cpu()
        vloss = F.binary_cross_entropy_with_logits(lv, torch.tensor(yv).float()).item()
        f = (macro_f1(yv, (lv > 0).numpy()), -vloss)     # ties on F1 are broken by lower val loss
        if f > best:
            best, bad = f, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 5: break
    model.load_state_dict(state)
    return dict(probs=base_predict(model, TE), reps=None, val_f1=best[0])

# ───────── BERT models ─────────
class BertRumor(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(ENCODER)
        self.enc.gradient_checkpointing_enable()
        self.head = nn.Linear(self.enc.config.hidden_size, 1)

    def posts(self, flat):                           # one vector per post (mean over tokens)
        L = max(len(x) for x in flat)
        ids = torch.tensor([x + [PAD] * (L - len(x)) for x in flat], device=DEV)
        mk = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in flat], device=DEV)
        with torch.autocast("cuda", enabled=AMP):
            h = self.enc(input_ids=ids, attention_mask=mk).last_hidden_state
        h = h.float(); m = mk[:, :, None].float()
        return (h * m).sum(1) / m.sum(1)

    def forward(self, batch):                        # event vector = mean over its post vectors
        u = self.posts([p for ev in batch for p in ev])
        return torch.stack([c.mean(0) for c in u.split([len(ev) for ev in batch])])

def info_nce(a, b):
    sim = F.normalize(a, dim=1) @ F.normalize(b, dim=1).T / TAU
    return F.cross_entropy(sim, torch.arange(len(a), device=a.device))

@torch.no_grad()
def bert_predict(model, idx, source_only):
    model.eval()
    probs, reps = [], []
    step = 64 if source_only else BATCH
    for b in range(0, len(idx), step):
        ch = idx[b:b + step]
        toks = [TOK[i][:1] if source_only else TOK[i] for i in ch]
        u = model.posts([p for ev in toks for p in ev])
        for i, c in zip(ch, u.split([len(t) for t in toks])):
            cum = c.cumsum(0) / torch.arange(1, len(c) + 1, device=DEV)[:, None]
            if source_only:
                cum = cum[:1].repeat(len(events[i]["t"]), 1)
            probs.append(torch.sigmoid(model.head(cum).squeeze(-1)).cpu().numpy())
            reps.append(np.stack([cum[n_at(events[i], t) - 1].cpu().numpy() for t in OBS_TIMES]))
    return probs, np.stack(reps)

def run_bert(method, seed, lam):
    seed_all(seed)
    src = method == "bert_source"
    model = BertRumor().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    best, state, bad = (-1, 0), None, 0
    for ep in range(EPOCHS):
        model.train(); t0 = time.time()
        order = np.random.permutation(TR)
        for b in range(0, len(order), BATCH):
            idx = order[b:b + BATCH]
            if len(idx) < 2: continue
            v1, v2 = [], []
            for i in idx:
                if method in ("bert_source", "bert_early"):
                    t1 = t2 = W
                else:
                    t1, t2 = sorted(random.sample(OBS_TIMES, 2))
                    if method == "no_pair": t2 = t1          # same snapshot twice (dropout views only)
                v1.append(TOK[i][:1] if src else TOK[i][:n_at(events[i], t1)])
                v2.append(TOK[i][:n_at(events[i], t2)])
            h1 = model(v1)
            y = torch.tensor(Y[idx]).float().to(DEV)
            loss = F.binary_cross_entropy_with_logits(model.head(h1).squeeze(-1), y)
            if method == "no_pair" or method.startswith("proposed"):
                loss = loss + lam * info_nce(h1, model(v2))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        pv, _ = bert_predict(model, VA, src)
        pw = np.clip([p[n_at(events[i], W) - 1] for i, p in zip(VA, pv)], 1e-6, 1 - 1e-6)
        vloss = -np.mean(Y[VA] * np.log(pw) + (1 - Y[VA]) * np.log(1 - pw))
        f = (macro_f1(Y[VA], (pw >= 0.5).astype(int)), -vloss)
        print(f"    epoch {ep + 1}: val macro-F1={f[0]:.4f} loss={vloss:.4f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if f > best:
            best, bad = f, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
    model.load_state_dict(state)
    probs, reps = bert_predict(model, TE, src)
    del model; torch.cuda.empty_cache()
    return dict(probs=probs, reps=reps, val_f1=best[0])

# ───────── run everything (resumes after a disconnect) ─────────
RES = {}
for key, label, kind in METHODS:
    RES[key] = []
    for seed in SEEDS:
        path = os.path.join(RUN_DIR, f"{key}_seed{seed}.pkl")
        if os.path.exists(path):
            print("  loaded from Drive:", key, seed, flush=True)
            RES[key].append(pickle.load(open(path, "rb"))); continue
        if key in DONE:
            raise SystemExit(f"STOP: {path} is missing. Not retraining a finished method. "
                             "Runtime > Restart session, remount Drive and run again.")
        print(f"Running {label}  seed {seed}", flush=True)
        r = run_baseline(kind, seed) if kind in ("cnn", "rnn", "branch", "pgnn", "tgnn") else \
            run_bert(key if key.startswith("proposed") else kind, seed, LAMBDAS.get(key, LAM))
        pickle.dump(r, open(path + ".tmp", "wb")); os.replace(path + ".tmp", path)
        RES[key].append(r)
        print("  saved:", path, flush=True)

# ───────── evaluation ─────────
yt = Y[TE]
def evaluate(r):
    final, first, stable, cf, cs, ctime, committed, dec, flips, kp = [], [], [], [], [], [], [], [], [], {k: [] for k in FIXED_K}
    for i, p in zip(TE, r["probs"]):
        e = events[i]; t = e["t"]; y = e["y"]; nw = n_at(e, W)
        pred = (p >= 0.5).astype(int)
        final.append(pred[nw - 1])
        ok = pred[:nw] == y
        first.append(t[int(np.argmax(ok))] if ok.any() else W); cf.append(ok.any())
        if ok[-1]:
            wrong = np.where(~ok)[0]
            stable.append(t[wrong[-1] + 1] if len(wrong) else 0.0); cs.append(True)
        else:
            stable.append(W); cs.append(False)
        sure = np.where(np.maximum(p[:nw], 1 - p[:nw]) >= COMMIT_CONF)[0]   # label-free rule
        if len(sure):
            ctime.append(t[sure[0]]); committed.append(True); dec.append(pred[sure[0]])
        else:
            ctime.append(W); committed.append(False); dec.append(pred[nw - 1])
        for k in FIXED_K:
            kp[k].append(pred[min(k + 1, len(p)) - 1])
        obs = [pred[n_at(e, s) - 1] for s in OBS_TIMES]
        flips.append([int(a != b) for a, b in zip(obs, obs[1:])])
    flips = np.array(flips)
    m = {"Acc": accuracy_score(yt, final), "Prec": precision_score(yt, final, zero_division=0),
         "Rec": recall_score(yt, final, zero_division=0), "F1": f1_score(yt, final, zero_division=0),
         "MacroF1": macro_f1(yt, final), "TTD_first": np.mean(first), "TTD_stable": np.mean(stable),
         "Cov_first": np.mean(cf), "Cov_stable": np.mean(cs), "Commit_min": np.mean(ctime),
         "Committed": np.mean(committed), "Dec_Acc": accuracy_score(yt, dec), "Dec_F1": f1_score(yt, dec, zero_division=0),
         "Flip_rate": flips.mean(), "Events_flipped": flips.any(1).mean()}
    for k in FIXED_K:
        m[f"F1@k={k}"] = f1_score(yt, kp[k], zero_division=0)
    pe = {"final": np.array(final), "k3": np.array(kp[3]), "k5": np.array(kp[5]), "flip": flips.mean(1)}
    return m, pe

EV = {key: [evaluate(r) for r in RES[key]] for key, _, _ in METHODS}
sd = lambda x: np.std(x, axis=0, ddof=1 if len(x) > 1 else 0)          # sample std over seeds
ms = lambda key, c: (np.mean([m[c] for m, _ in EV[key]]), sd([m[c] for m, _ in EV[key]]))

def table(title, cols, d=4):
    say(f"\n[TABLE: {title}]")
    say(f"  {'Method':<42}" + "".join(f"{c:>18}" for c in cols))
    for key, label, _ in METHODS:
        say(f"  {label:<42}" + "".join(f"{ms(key, c)[0]:>10.{d}f}±{ms(key, c)[1]:<7.{d}f}" for c in cols))

maj = np.full(len(yt), int(Y[TR].mean() >= 0.5))
say(f"\n[FLOOR] always predict majority class: Acc={accuracy_score(yt, maj):.4f} F1={f1_score(yt, maj, zero_division=0):.4f} "
    f"MacroF1={macro_f1(yt, maj):.4f}")
table(f"classification at W={W:g} min", ["Acc", "Prec", "Rec", "F1", "MacroF1"])
table("time to detection (uses true label) and coverage", ["TTD_first", "TTD_stable", "Cov_first", "Cov_stable"], 3)
table(f"label-free commit rule (confidence >= {COMMIT_CONF})", ["Commit_min", "Committed", "Dec_Acc", "Dec_F1"], 3)
table("F1 using first k replies", [f"F1@k={k}" for k in FIXED_K], 3)
table(f"prediction flips between {OBS_TIMES} min", ["Flip_rate", "Events_flipped"])
for key, label, _ in METHODS:
    if any(len(set(pe["final"])) == 1 for _, pe in EV[key]):
        say(f"  WARNING: {label} predicted a single class in at least one seed - do not report it as a working baseline")

if DRIFT_KEYS:
    say("\n[TABLE: representation drift]  method | consecutive(all) | consecutive(changed) | to final | inter-event | consec/inter")
    labels = {k: l for k, l, _ in METHODS}
    ns = np.array([[n_at(events[i], t) for t in OBS_TIMES] for i in TE])
    changed = ns[:, 1:] != ns[:, :-1]
    for key in DRIFT_KEYS:
        rows = []
        for r in RES[key]:
            z = r["reps"] / np.linalg.norm(r["reps"], axis=2, keepdims=True)
            c = 1 - (z[:, 1:] * z[:, :-1]).sum(2)
            fin = 1 - (z[:, :-1] * z[:, -1:]).sum(2)
            n = len(z)
            inter = np.mean([1 - (np.linalg.norm(z[:, s].sum(0)) ** 2 - n) / (n * (n - 1)) for s in range(z.shape[1])])
            rows.append([c.mean(), c[changed].mean() if changed.any() else 0, fin.mean(), inter, c.mean() / inter])
        a, s = np.mean(rows, 0), sd(rows)
        say(f"  {labels[key]:<42}" + "".join(f"{x:>10.5f}±{y:<9.5f}" for x, y in zip(a, s)))
    say(f"  fraction of consecutive pairs where new posts arrived: {changed.mean():.4f}")

# ───────── significance: paired bootstrap over test events + paired t-test over seeds ─────────
def f1_boot(preds, idx):                             # preds (seeds, N), idx (B, N)
    p = preds[:, idx].astype(bool); t = yt[idx].astype(bool)[None]
    tp = (p & t).sum(2); fp = (p & ~t).sum(2); fn = (~p & t).sum(2)
    return (2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean(0)

BI = np.random.RandomState(0).randint(0, len(yt), (2000, len(yt)))
def boot_line(a, b, what):
    A = np.stack([pe[what] for _, pe in EV[a]]); B = np.stack([pe[what] for _, pe in EV[b]])
    if what == "flip":
        d = A.mean(0)[BI].mean(1) - B.mean(0)[BI].mean(1); point = A.mean() - B.mean()
    else:
        d = f1_boot(A, BI) - f1_boot(B, BI)
        point = np.mean([f1_score(yt, x, zero_division=0) for x in A]) - np.mean([f1_score(yt, x, zero_division=0) for x in B])
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
    return f"diff={point:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}"

say(f"\n[SIGNIFICANCE]  difference = {REF} minus other   (many comparisons: treat borderline p with caution)")
for key, label, _ in METHODS:
    if key == REF: continue
    a = [m["F1"] for m, _ in EV[REF]]; b = [m["F1"] for m, _ in EV[key]]
    tt = stats.ttest_rel(a, b)
    say(f"  vs {label}")
    say(f"      F1@W      {boot_line(REF, key, 'final')}   t={tt.statistic:.3f} p_t={tt.pvalue:.4f}")
    if DRIFT_KEYS:
        say(f"      F1@k=3    {boot_line(REF, key, 'k3')}")
        say(f"      F1@k=5    {boot_line(REF, key, 'k5')}")
        say(f"      flip rate {boot_line(REF, key, 'flip')}")

say("\n[LATEX]  Method & Acc & Precision & Recall & F1 & Macro-F1 & TTD-first")
for key, label, _ in METHODS:
    cells = " & ".join(f"{ms(key, c)[0]:.4f}" for c in ["Acc", "Prec", "Rec", "F1", "MacroF1"])
    say(f"{label} & {cells} & {ms(key, 'TTD_first')[0]:.2f} \\\\")

OLD_BASE = "/content/drive/MyDrive/rumor_revision"
say("\n[PREVIOUS REVISION RUN]  cross-check only: different pipeline, do not mix with the tables above")
for m in ["bert_early", "proposed", "no_temporal_pairing"]:
    try:
        r = [json.load(open(f))["at_W"] for f in sorted(glob.glob(f"{OLD_BASE}/runs/{DATASET}/{m}_seed*.json"))]
        if not r:
            say(f"  {m}: no result files found"); continue
        cells = {k: f"{np.mean([x[k] for x in r]):.4f}±{sd([x[k] for x in r]):.4f}" for k in ("accuracy", "precision", "recall", "f1")}
        say(f"  {m:<22} seeds={len(r)}  " + "  ".join(f"{k}={v}" for k, v in cells.items()))
    except Exception as e:
        say(f"  {m}: could not read ({type(e).__name__}: {e})")
if DATASET == "twitter15":
    say("  Twitter15 has no reply text, so these old numbers are not early-reply results.")

report = os.path.join(RUN_DIR, "report.txt")
open(report, "w").write("\n".join(LOG))
print("\nDONE. Send me this file:", report)
