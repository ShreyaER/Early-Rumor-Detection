# ============================================================================
# Colab cell: (1) check every Twitter15 / Weibo number in the revised manuscript
#             against the saved result files on Drive, and
#             (2) copy the files used in the paper into a GitHub-ready folder.
# No training is run. Takes about a minute.
# ============================================================================
import os, glob, json, shutil
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass

DRIVE = '/content/drive/MyDrive'
SKIP = {'Twitter1516', 'DPNHRD', 'lexicourt_judipl_artifacts', '.Trash', 'sample_data'}   # big data folders
OUT = f'{DRIVE}/Early-Rumor-Detection-release'                                           # GitHub-ready copy


def find(pattern, must_contain=''):
    """first file under DRIVE whose path matches pattern (and contains must_contain)"""
    for dp, dn, fn in os.walk(DRIVE):
        dn[:] = [d for d in dn if d not in SKIP]
        for f in glob.fnmatch.filter(fn, pattern):
            p = os.path.join(dp, f)
            if must_contain in p:
                return p
    return None


rows = []
def check(table, what, got, expected):
    d = len(repr(float(expected)).split('.')[1].rstrip('0')) if float(expected) % 1 else 0   # decimals shown
    tol = 0.5 * 10 ** (-max(d, 1)) + 1e-9                                                       # rounding tolerance
    ok = got is not None and not np.isnan(got) and abs(got - expected) <= tol
    rows.append((table, what, None if got is None else round(float(got), 4), expected, 'OK' if ok else 'MISMATCH'))


# ---------------------------------------------------------------- Twitter15
T15 = os.path.dirname(os.path.dirname(find('proposed_seed42.json', 'runs/twitter15') or ''))   # .../rumor_revision/runs
REV = os.path.dirname(T15)                                                                    # .../rumor_revision
print('Twitter15 runs folder:', T15)


def t15(folder, method):
    js = sorted(glob.glob(f'{folder}/twitter15/{method}_seed4[234].json'))
    if len(js) != 3:
        print(f'  !! {folder}/{method}: found {len(js)} seeds, expected 3')
    R = [json.load(open(j)) for j in js]
    mf = []
    for j in js:
        z = np.load(j[:-5] + '.npz')
        mf.append(f1_score(z['y'], (z['P'][:, -1] >= 0.5).astype(int), average='macro'))
    m = lambda f: float(np.mean([f(r) for r in R])) if R else np.nan
    return dict(acc=m(lambda r: r['at_W']['accuracy']), f1=m(lambda r: r['at_W']['f1']),
                f1_sd=float(np.std([r['at_W']['f1'] for r in R], ddof=1)) if len(R) > 1 else np.nan,
                mf1=float(np.mean(mf)) if mf else np.nan,
                ttd1=m(lambda r: r['ttd']['ttd_first']), ttd2=m(lambda r: r['ttd']['ttd_stable']),
                cov1=m(lambda r: r['ttd']['coverage_first']), cov2=m(lambda r: r['ttd']['coverage_stable']),
                flip=m(lambda r: r['stability']['flip_rate_all']),
                ndrift=m(lambda r: r['stability']['drift_consec_all'] / r['stability']['inter_event_dist']),
                commit=m(lambda r: r['commit']['mean_commit_time']), committed=m(lambda r: r['commit']['committed_fraction']),
                dacc=m(lambda r: r['commit']['decision_accuracy']), df1=m(lambda r: r['commit']['decision_f1']))

# manuscript values (component ablation, stability and commitment tables)
EXP_T15 = {
    ('runs_sourceonly', 'bert_early'): dict(acc=.8725, f1=.9189, mf1=.8104, ttd1=4.70, ttd2=4.70, commit=8.85, committed=.729, dacc=.872, df1=.919),
    ('runs', 'bert_early'):           dict(acc=.8893, f1=.9281, mf1=.8435, ttd1=3.70, ttd2=4.61, cov1=.923, cov2=.889, flip=.0175, ndrift=.0160, commit=1.28, committed=.996, dacc=.870, df1=.919),
    ('runs', 'lambda0'):              dict(acc=.8859, f1=.9244, mf1=.8447, ttd1=3.54, ttd2=4.84, cov1=.928, cov2=.886, flip=.0194, ndrift=.0172, commit=2.55, committed=.962, dacc=.876, df1=.920),
    ('runs', 'no_temporal_pairing'):  dict(acc=.8770, f1=.9188, mf1=.8325, ttd1=4.43, ttd2=4.74, cov1=.886, cov2=.877, flip=.0041, ndrift=.0014, commit=7.56, committed=.781, dacc=.877, df1=.919),
    ('runs', 'proposed'):             dict(acc=.8859, f1=.9251, mf1=.8430, ttd1=4.06, ttd2=4.44, cov1=.898, cov2=.886, flip=.0041, ndrift=.0011, commit=7.18, committed=.793, dacc=.885, df1=.924),
}
for (sub, meth), exp in EXP_T15.items():
    got = t15(f'{REV}/{sub}', meth)
    for k, v in exp.items():
        check('Twitter15', f'{sub}/{meth} {k}', got[k], v)

# sensitivity table (rumor-F1, macro-F1, stable TTD, flip, norm. drift)
EXP_SENS = {'lam0.1': (.9219, .8277, 4.52, .0041, .0016), 'lam0.5': (.9157, .8311, 4.87, .0063, .0009),
            'lam1.0': (.9175, .8330, 4.67, .0041, .0006), 'tau0.1': (.9316, .8520, 4.20, .0067, .0019),
            'tau0.3': (.9161, .8298, 4.86, .0060, .0011), 'tau1.0': (.9207, .8284, 4.59, .0045, .0014)}
for tag, e in EXP_SENS.items():
    g = t15(f'{REV}/runs_sens/{tag}', 'proposed')
    for k, v in zip(['f1', 'mf1', 'ttd2', 'flip', 'ndrift'], e):
        check('T15 sensitivity', f'{tag} {k}', g[k], v)

# paired tests
tests = find('twitter15_tests.csv')
if tests:
    T = pd.read_csv(tests)
    g = lambda c, m: T[(T.comparison == c) & (T.metric == m)].iloc[0]
    check('T15 tests', 'proposed-bert_early macroF1 p', g('proposed - bert_early', 'macroF1').p_perm, 0.98)
    check('T15 tests', 'proposed-no_pair rumorF1 p', g('proposed - no_temporal_pairing', 'rumorF1').p_perm, 0.084)
    check('T15 tests', 'lambda0-bert_early rumorF1 p', g('lambda0 - bert_early', 'rumorF1').p_perm, 0.50)

# ---------------------------------------------------------------- Weibo
W30, W10, WT = find('weiboA_30.csv'), find('weiboA_10.csv'), find('weiboA_tests.csv')
print('Weibo files:', W30, W10, WT, sep='\n  ')
EXP_W = {  # method: (acc, f1, ttd_first, ttd_stable, cov_first, flip, norm_drift, commit, dec_acc)
    'bert_source': (.9013, .9012, 3.86, 3.86, .901, 0, None, 2.20, .901),
    'bert_early':  (.9016, .9030, 3.08, 5.29, .952, .0385, .0524, 3.47, .848),
    'lambda0':     (.9213, .9209, 2.49, 4.45, .965, .0335, .0524, 2.47, .883),
    'no_pair':     (.9320, .9303, 2.26, 3.96, .968, .0278, .0628, 3.23, .910),
    'proposed':    (.9331, .9328, 2.33, 3.98, .970, .0297, .0545, 4.41, .908),
    'cnn':         (.8637, .8639, 4.95, 4.95, .864, 0, None, 9.69, .864),
    'rnn':         (.9102, .9102, 3.73, 5.31, .952, .0409, None, 7.87, .863),
    'branch':      (.8856, .8832, 3.14, 5.58, .948, .0333, None, 8.23, .853),
    'pgnn':        (.9074, .9053, 3.24, 5.36, .954, .0460, None, 1.74, .775),
    'tgnn':        (.9045, .9014, 3.15, 5.43, .954, .0445, None, 1.92, .804)}
cols = ['acc', 'f1', 'ttd_first', 'ttd_stable', 'cov_first', 'flip', 'norm_drift', 'commit_min', 'dec_acc']
if W30:
    D = pd.read_csv(W30, index_col=0)
    for m, e in EXP_W.items():
        for c, v in zip(cols, e):
            if v is not None:
                check('Weibo 30 replies', f'{m} {c}', D.loc[m, c], v)
EXP_W10 = {'bert_early': (.9105, 2.80, 4.56), 'lambda0': (.9090, 2.74, 4.39),
           'no_pair': (.9090, 2.69, 4.31), 'proposed': (.9091, 2.63, 4.30), 'rnn': (.8796, 3.89, 5.59)}
if W10:
    D = pd.read_csv(W10, index_col=0)
    for m, e in EXP_W10.items():
        for c, v in zip(['f1', 'ttd_first', 'ttd_stable'], e):
            check('Weibo 10 replies', f'{m} {c}', D.loc[m, c], v)
if WT:
    T = pd.read_csv(WT)
    g = lambda r, a, b, met: T[(T.replies == r) & (T.A == a) & (T.B == b) & (T.metric == met)].iloc[0]
    check('Weibo tests', '30 proposed-lambda0 f1 diff', g(30, 'proposed', 'lambda0', 'f1')['diff'], 0.012)
    check('Weibo tests', '30 proposed-lambda0 f1 p', g(30, 'proposed', 'lambda0', 'f1').p, 0.010)
    check('Weibo tests', '30 proposed-lambda0 f1 p_holm', g(30, 'proposed', 'lambda0', 'f1').p_holm, 0.30)
    check('Weibo tests', '30 proposed-bert_early f1 diff', g(30, 'proposed', 'bert_early', 'f1')['diff'], 0.030)
    check('Weibo tests', '30 lambda0-bert_early f1 diff', g(30, 'lambda0', 'bert_early', 'f1')['diff'], 0.018)
    check('Weibo tests', '30 proposed-no_pair f1 p', g(30, 'proposed', 'no_pair', 'f1').p, 0.56)
    check('Weibo tests', '10 proposed-bert_source f1 p', g(10, 'proposed', 'bert_source', 'f1').p, 0.42)

# ---------------------------------------------------------------- report
R = pd.DataFrame(rows, columns=['table', 'value', 'file', 'manuscript', 'status'])
pd.set_option('display.max_rows', 500, 'display.width', 200)
bad = R[R.status != 'OK']
print(f'\n{len(R)} values checked: {len(R) - len(bad)} OK, {len(bad)} mismatch')
print(bad.to_string(index=False) if len(bad) else 'All Twitter15 and Weibo values in the manuscript match the result files.')

# ---------------------------------------------------------------- GitHub-ready copy
def cp(src, dst):
    if src and os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        (shutil.copytree(src, dst, dirs_exist_ok=True) if os.path.isdir(src) else shutil.copy2(src, dst))
        print('  copied', src, '->', dst)
    else:
        print('  !! not found:', src)

print('\nBuilding', OUT)
for f in ['revision_experiments.py', 'analyze_results.py', 'audit_csv.py']:
    cp(os.path.join(REV, f) if os.path.exists(os.path.join(REV, f)) else find(f), f'{OUT}/code/{f}')
cp(f'{REV}/runs/twitter15', f'{OUT}/results/twitter15/runs/twitter15')
cp(f'{REV}/runs_sourceonly/twitter15', f'{OUT}/results/twitter15/runs_sourceonly/twitter15')
for tag in EXP_SENS:
    cp(f'{REV}/runs_sens/{tag}/twitter15', f'{OUT}/results/twitter15/runs_sens/{tag}/twitter15')
for f in ['twitter15_tests.csv', 'twitter15_baseline_tests.csv', 'twitter15_vs_sourceonly.csv']:
    cp(find(f), f'{OUT}/results/twitter15/analysis/{f}')
for f in ['twitter15_baselines_matched.json', 'twitter15_test_ids.txt']:
    cp(find(f), f'{OUT}/results/twitter15/{f}')
for src, dst in [(W30, 'weibo_30.csv'), (W10, 'weibo_10.csv'), (WT, 'weibo_tests.csv')]:
    cp(src, f'{OUT}/results/weibo/{dst}')
for run, sub in [('runs_055a59e0', 'reply30'), ('runs_fd0c3927', 'reply10')]:
    rep = find('report.txt', f'weibo/{run}')
    cp(rep, f'{OUT}/results/weibo/{sub}/report.txt')
    cp(find('split_ids.json', f'weibo/{run}'), f'{OUT}/results/weibo/split_ids.json')
print('\nDone. The Weibo .pkl prediction files are NOT copied (about 0.7 GB); upload them with Git LFS or as a release asset.')
print('Add TWITTER15_WEIBO_EXPERIMENTS.md and the two notebooks (twitter.ipynb -> notebooks/twitter15_baselines_and_tests.ipynb,')
print('Weibo Untitled0.ipynb -> notebooks/weibo_pipeline.ipynb) to the folder, then push it to GitHub.')
