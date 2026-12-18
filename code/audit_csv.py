#!/usr/bin/env python3
"""
audit_csv.py  --  check the ORIGINAL ablation result files for the problems Reviewer II raised
(duplicated rows, TTD that is constant or proportional to the window, TTD above the 30-min cap).

    python audit_csv.py results_twitter15.csv results_weibo.csv results_pheme.csv results_twitter16.csv

Works on any CSV that has a variant column (variant_tag / experiment / variant / Variant) and
accuracy, precision, recall, f1 and (optionally) a ttd column (ttd_min / ttd_minutes / ttd / TTD (min)).
"""
import sys, re, csv
from collections import defaultdict

CAP = 30.0


def pick(cols, names):
    low = {c.lower().strip(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None


def audit(path):
    rows = list(csv.DictReader(open(path, newline='', encoding='utf-8-sig')))
    if not rows:
        print(f'{path}: empty'); return
    cols = rows[0].keys()
    tag = pick(cols, ['variant_tag', 'experiment', 'variant', 'name'])
    mets = [pick(cols, [m]) for m in ('accuracy', 'precision', 'recall', 'f1')]
    ttd = pick(cols, ['ttd_min', 'ttd_minutes', 'ttd', 'ttd (min)'])
    print(f'\n=== {path}  ({len(rows)} rows; tag column={tag}, ttd column={ttd})')
    if tag is None or None in mets:
        print('  could not find the expected columns:', list(cols)); return

    def num(r, c):
        try:
            return float(r[c])
        except (TypeError, ValueError):
            return None

    groups = defaultdict(list)
    for r in rows:
        key = tuple(None if num(r, c) is None else round(num(r, c), 4) for c in mets)
        groups[key].append(r[tag])
    print('\n-- rows identical in accuracy, precision, recall and F1 (4 decimals):')
    dup = [(k, v) for k, v in groups.items() if len(v) > 1 and None not in k]
    for k, v in dup:
        print(f'   {k}: {v}')
    if not dup:
        print('   none')

    if ttd:
        t = defaultdict(list)
        for r in rows:
            v = num(r, ttd)
            if v is not None:
                t[round(v, 2)].append(r[tag])
        print(f'\n-- TTD values shared by several variants (ttd column "{ttd}"):')
        shared = {k: v for k, v in t.items() if len(v) > 1}
        for k, v in sorted(shared.items()):
            print(f'   TTD={k}: {len(v)} variants -> {v}')
        if not shared:
            print('   none')
        over = [(r[tag], num(r, ttd)) for r in rows if num(r, ttd) is not None and num(r, ttd) > CAP and 'window' not in r[tag].lower()]
        print(f'\n-- non-window variants with TTD above the {CAP:.0f}-min cap:', over or 'none')
        print('\n-- window sweep: TTD / window length (a constant ratio means TTD is just a function of the window):')
        for r in rows:
            m = re.search(r'window[_ ]?(\d+)', r[tag].lower())
            v = num(r, ttd)
            if m and v is not None:
                w = float(m.group(1))
                print(f'   {r[tag]:<18} window={w:>5.0f}  TTD={v:>7.2f}  ratio={v / w:.3f}')
    # lambda=0 vs "no contrastive" / bert_only
    names = {r[tag].lower(): r for r in rows}
    l0 = next((r for k, r in names.items() if k in ('lambda_0.0', 'lambda_0', 'λ = 0.0', 'λ=0.0')), None)
    nc = next((r for k, r in names.items() if 'bert_only' in k or 'without contrastive' in k or 'no_contrastive' in k), None)
    if l0 and nc:
        print('\n-- lambda=0 row vs "without contrastive" row:')
        for m in mets:
            print(f'   {m}: lambda0={l0[m]}  without_contrastive={nc[m]}')


if __name__ == '__main__':
    for p in sys.argv[1:] or []:
        audit(p)
    if len(sys.argv) < 2:
        print(__doc__)
