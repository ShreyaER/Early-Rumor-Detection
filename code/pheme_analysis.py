"""PHEME result tables for the revised manuscript.
Usage: python pheme_analysis.py <folder with all PHEME *.npz files> <output folder>
"""
import numpy as np, glob, json, re, sys, itertools
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_auc_score
from scipy.stats import ttest_rel
D=sys.argv[1]; OUT=sys.argv[2]
W=30.0; CHECK=[1,2,5,10,15,20,30]; STAB=[5,10,20,30]; EVAL_T=CHECK+[45,60]; K_LIST=[0,1,3,5,10,20,30]
STAB_COLS=[EVAL_T.index(s) for s in STAB]
def event_metrics(y, P, H=None, seed=0):   # copied from the PHEME notebooks
    y = np.asarray(y); N = len(y); Pc = P[:, :len(CHECK)]; pred = (Pc >= 0.5).astype(int); ok = pred == y[:, None]
    o = {}; last = pred[:, -1]
    o.update(acc=accuracy_score(y, last), prec=precision_score(y, last, zero_division=0), rec=recall_score(y, last, zero_division=0),
             f1_rumor=f1_score(y, last, pos_label=1), f1_macro=f1_score(y, last, average="macro"))
    o["auc"] = roc_auc_score(y, Pc[:, -1])
    anyc = ok.any(1); first = np.where(anyc, np.array(CHECK)[ok.argmax(1)], W)
    o.update(ttd_first=first.mean(), cov_first=anyc.mean())
    o['ttd_first_detected']=first[anyc].mean(); o['ttd_first_undet_part']=(~anyc).mean()*W
    suf = np.flip(np.cumprod(np.flip(ok, 1), 1), 1).astype(bool); sok = suf.any(1)
    st=np.where(sok, np.array(CHECK)[suf.argmax(1)], W)
    o.update(ttd_stable=st.mean(), cov_stable=sok.mean())
    conf = np.maximum(Pc, 1 - Pc); hit = conf >= 0.90; cm = hit.any(1)
    ci = np.where(cm, hit.argmax(1), len(CHECK) - 1); cp = pred[np.arange(N), ci]
    o.update(commit_time=np.where(cm, np.array(CHECK)[ci], W).mean(), commit_frac=cm.mean(),
             commit_acc=accuracy_score(y, cp), commit_f1=f1_score(y, cp, pos_label=1))
    ps = (P[:, STAB_COLS] >= 0.5).astype(int); fl = ps[:, 1:] != ps[:, :-1]
    o.update(flip_rate=fl.mean(), events_flip=fl.any(1).mean())
    if H is not None and H.size:
        Hn = H.astype(np.float32); Hn = Hn / (np.linalg.norm(Hn, axis=-1, keepdims=True) + 1e-8)
        dr = (1 - (Hn[:, 1:] * Hn[:, :-1]).sum(-1)).mean()
        r = np.random.RandomState(seed); a = r.randint(0, N, 4000); b = r.randint(0, N, 4000); m = a != b
        inter = np.mean([(1 - (Hn[a[m], k] * Hn[b[m], k]).sum(-1)).mean() for k in range(Hn.shape[1])])
        o.update(drift=dr, inter_dist=inter, norm_drift=dr / inter)
    for j,t in enumerate(EVAL_T): o[f'f1_t{t}']=f1_score(y,P[:,j]>=.5,pos_label=1)
    return o
def slug(s): return re.sub(r"[^A-Za-z0-9=.]+", "_", s).strip("_")
def load(name):
    R=[]
    for f in sorted(glob.glob(f"{D}/{slug(name)}_s*.npz")):
        z=np.load(f,allow_pickle=True); s=int(f.rsplit('_s',1)[1][:-4]); H=z['H'] if z['H'].size else None
        R.append(dict(seed=s,P=z['P'],Pk=z['Pk'],H=H,y=z['y'],ids=z['test_ids']))
    return R
MAIN=["Baseline CNN-Text","Baseline RNN (GRU)","Baseline Branch-LSTM","Baseline Propagation-GNN","Baseline Temporal-GNN",
      "Source-only BERT","BERT-Early","lambda=0","No temporal pairing","Proposed"]
SENS=["lambda=0.1","lambda=0.5","lambda=0.7","lambda=1.0","tau=0.1","tau=0.3","tau=0.7","tau=1.0"]
DES=["pool=cls","agg=max","agg=attention","neg=hard","neg=random","enc=roberta-base","enc=distilbert-base-uncased","enc=bert-base-multilingual-cased"]
ref=None; rows=[]; allruns={}
for n in MAIN+SENS+DES:
    R=load(n); assert R, n; allruns[n]=R
    for r in R:
        if ref is None: ref=(r['ids'],r['y'])
        assert (r['ids']==ref[0]).all() and (r['y']==ref[1]).all(), n
    ms=[event_metrics(r['y'],r['P'],r['H'],seed=r['seed']) for r in R]
    d={'method':n,'runs':len(R),'seeds':','.join(str(r['seed']) for r in R)}
    for k in ms[0]:
        a=np.array([m[k] for m in ms]); d[k]=a.mean(); d[k+'_sd']=a.std(ddof=1) if len(a)>1 else np.nan
    for j,k in enumerate(K_LIST): d[f'f1_k{k}']=np.mean([f1_score(r['y'],r['Pk'][:,j]>=.5,pos_label=1) for r in R])
    rows.append(d)
T=pd.DataFrame(rows).set_index('method'); T.to_csv(f'{OUT}/pheme_all_metrics.csv')
y=ref[1]; print('test events',len(y),'rumor',int(y.sum()),'non',int((1-y).sum()))
print('always rumor: F1 %.4f macro %.4f acc %.4f'%(f1_score(y,np.ones_like(y)),f1_score(y,np.ones_like(y),average='macro'),y.mean()))
pd.set_option('display.width',250,'display.max_columns',40,'display.max_rows',200)
cols=['runs','acc','prec','rec','f1_rumor','f1_rumor_sd','f1_macro','f1_macro_sd','auc','ttd_first','ttd_stable','cov_first','cov_stable']
print(T[cols].round(4).to_string())
print(T[['ttd_first','ttd_first_undet_part','ttd_first_detected','commit_time','commit_frac','commit_acc','commit_f1','flip_rate','events_flip','drift','inter_dist','norm_drift']].round(4).to_string())
print(T[[f'f1_t{t}' for t in EVAL_T]].round(3).to_string())
print(T[[f'f1_k{k}' for k in K_LIST]].round(3).to_string())
# ---- event-level tests on seed-averaged predictions (paired permutation, 5000; bootstrap CI)
def avgP(n): return np.mean([r['P'][:,len(CHECK)-1] for r in allruns[n]],0)
def ttdvec(n,kind):
    out=[]
    for r in allruns[n]:
        Pc=r['P'][:,:len(CHECK)]; ok=(Pc>=.5).astype(int)==y[:,None]
        if kind=='first': out.append(np.where(ok.any(1),np.array(CHECK)[ok.argmax(1)],W))
        else:
            suf=np.flip(np.cumprod(np.flip(ok,1),1),1).astype(bool); out.append(np.where(suf.any(1),np.array(CHECK)[suf.argmax(1)],W))
    return np.mean(out,0)
rng=np.random.RandomState(0); B=5000
def perm_f1(pa,pb,metric):
    f=(lambda p:f1_score(y,p,pos_label=1)) if metric=='f1' else (lambda p:f1_score(y,p,average='macro'))
    a=(pa>=.5).astype(int); b=(pb>=.5).astype(int); obs=f(a)-f(b); cnt=0; diff=[]
    for _ in range(B):
        s=rng.rand(len(y))<.5; x=np.where(s,b,a); z=np.where(s,a,b); cnt+= abs(f(x)-f(z))>=abs(obs)-1e-12
    fy=(lambda yy,p:f1_score(yy,p,pos_label=1)) if metric=='f1' else (lambda yy,p:f1_score(yy,p,average='macro'))
    for _ in range(2000):
        i=rng.randint(0,len(y),len(y)); diff.append(fy(y[i],a[i])-fy(y[i],b[i]))   # labels resampled with the predictions
    return obs,(cnt+1)/(B+1),np.percentile(diff,[2.5,97.5])
def perm_mean(va,vb):
    d=va-vb; obs=d.mean(); cnt=0
    for _ in range(B):
        s=np.where(rng.rand(len(d))<.5,-1,1); cnt+= abs((d*s).mean())>=abs(obs)-1e-12
    bs=[d[rng.randint(0,len(d),len(d))].mean() for _ in range(2000)]
    return obs,(cnt+1)/(B+1),np.percentile(bs,[2.5,97.5])
def holm(ps):
    ps=np.asarray(ps); o=np.argsort(ps); m=len(ps); adj=np.empty(m); run=0
    for r,i in enumerate(o): run=max(run,(m-r)*ps[i]); adj[i]=min(1,run)
    return adj
fams={'among BERT-based variants':[('Proposed','BERT-Early'),('Proposed','lambda=0'),('Proposed','No temporal pairing'),('lambda=0','BERT-Early'),('No temporal pairing','BERT-Early'),('No temporal pairing','lambda=0')],
      'vs source-only':[(m,'Source-only BERT') for m in ['BERT-Early','lambda=0','No temporal pairing','Proposed']],
      'vs baselines':[(m,b) for m in ['Proposed','BERT-Early'] for b in MAIN[:5]]}
trows=[]
for fam,pairs in fams.items():
    tmp=[]
    for a,b in pairs:
        r=dict(family=fam,comparison=f'{a} - {b}')
        for met in ['f1','macro']:
            o,p,ci=perm_f1(avgP(a),avgP(b),met); r[f'd_{met}']=o; r[f'p_{met}']=p; r[f'ci_{met}']=f'[{ci[0]:+.3f}, {ci[1]:+.3f}]'
        for kind in ['first','stable']:
            o,p,ci=perm_mean(ttdvec(a,kind),ttdvec(b,kind)); r[f'd_ttd_{kind}']=o; r[f'p_ttd_{kind}']=p
        tmp.append(r)
    for key in ['f1','macro']:
        adj=holm([r[f'p_{key}'] for r in tmp])
        for r,a_ in zip(tmp,adj): r[f'p_{key}_holm']=a_
    for kind in ['first','stable']:
        adj=holm([r[f'p_ttd_{kind}'] for r in tmp])
        for r,a_ in zip(tmp,adj): r[f'p_ttd_{kind}_holm']=a_
    trows+=tmp
TT=pd.DataFrame(trows); TT.to_csv(f'{OUT}/pheme_event_tests.csv',index=False)
print(TT.round(4).to_string())
# seed-level paired t-tests (n=3)
srows=[]
for a,b in [('Proposed',x) for x in ['BERT-Early','lambda=0','No temporal pairing','Source-only BERT']+MAIN[:5]]:
    A=sorted(allruns[a],key=lambda r:r['seed']); Bb=sorted(allruns[b],key=lambda r:r['seed'])
    for met,fn in [('f1',lambda r:f1_score(y,r['P'][:,6]>=.5)),('macro',lambda r:f1_score(y,r['P'][:,6]>=.5,average='macro'))]:
        xa=[fn(r) for r in A]; xb=[fn(r) for r in Bb]; t,p=ttest_rel(xa,xb); srows.append((f'{a} - {b}',met,np.mean(xa)-np.mean(xb),p))
print(pd.DataFrame(srows,columns=['comparison','metric','delta','p']).round(4).to_string())
pd.DataFrame(srows,columns=['comparison','metric','delta','p']).to_csv(f'{OUT}/pheme_seed_ttests.csv',index=False)
# replies within window stats and identical-prediction check
for n in MAIN:
    best=[r for r in allruns[n] if r['seed']==42][0]
print('single-class predictors at W:',[ (n,r['seed']) for n in MAIN for r in allruns[n] if len(set((r['P'][:,6]>=.5).astype(int)))==1])
