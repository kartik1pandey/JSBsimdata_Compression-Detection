"""Seed table for the supervisor loss + BatchNorm fix group (2026-12-09): mean ± sd (population, ddof 0) over seeds
of MSE, detection rate, median delay, test FAR, for: trained model, F1 (fine-tune, epoch by validation DR),
F2 (F1 + normal-window hinge). Alg. 1 = val normal mean s < 0, counted over seeds. Pooled DR over seeds also with a
95 % Clopper-Pearson interval (seeds x 140 test change flights). Writes results/SEEDS_20261209.md and .csv.
    py make_seed_table.py
"""
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / 'results'
pat = re.compile(r'_k(\d+)_lam([\d.]+)_s(\d)_')


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return 100 * lo, 100 * hi


def load(folder, pick):
    o = {}
    for f in glob.glob(str(R / folder / '*.json')):
        t = Path(f).stem
        if pick(t):
            k, lam, s = pat.search(t).groups()
            o[(int(k), float(lam), int(s))] = json.loads(Path(f).read_text())
    return o


base = load('j0bm_grid', lambda t: 'ft' not in t)
V = {'trained': base,
     'F1': load('ft2_j0bm', lambda t: t.endswith('_kvaldr')),
     'F2': load('ft2_j0bm', lambda t: t.endswith('_kvaldr_p1w200'))}
groups = defaultdict(lambda: defaultdict(list))
for v, runs in V.items():
    for (k, lam, s), m in runs.items():
        if (k, lam, s) not in base:
            continue
        d = m['detect']
        groups[(k, lam)][v].append(dict(seed=s, mse=base[(k, lam, s)]['D_test_normal'], dr=100 * d['DR'],
                                        n=d['n'], det=round(d['DR'] * d['n']), delay=d['ADD_median_s'] or np.nan,
                                        far=100 * m['FA_test_normal'], alg1=m['val']['E0s'] < 0))
ms = lambda a, p=1: f'{np.nanmean(a):.{p}f} ± {np.nanstd(a):.{p}f}' if len(a) > 1 else f'{a[0]:.{p}f}'
lines = ['# Supervisor loss + BatchNorm fix: seeds (2026-12-09)', '',
         'mean ± sd over seeds (sd = population, ddof 0). DR pooled = all seeds together, 95 % Clopper-Pearson. '
         'F1 = q fine-tune, epoch by validation detection rate; F2 = F1 + hinge on the worst 50 s window of each normal '
         'flight. Uncompressed (297 features, seed 0): DR 70.7 %, delay 39.5 s, FAR 2.9 %.', '']
csv = ['d,lambda,version,n_seeds,MSE_mean,MSE_sd,DR_mean,DR_sd,DR_pooled,DR_lo,DR_hi,delay_mean,delay_sd,FAR_mean,FAR_sd,alg1_pass']
for k in (8, 64):
    lines += [f'## d = {k}', '', '| λ | seeds | MSE | trained DR % | F1 DR % | F1 delay s | F1 FAR % | **F2 DR %** | F2 DR pooled [CI] | '
              '**F2 delay s** | F2 FAR % | Alg. 1 (F2) |', '|' + '---|' * 12]
    for (kk, lam) in sorted(g for g in groups if g[0] == k):
        G = groups[(kk, lam)]
        tr, f1, f2 = G.get('trained', []), G.get('F1', []), G.get('F2', [])
        get = lambda L, key: [r[key] for r in L]
        cell = lambda L, key, p=1: ms(get(L, key), p) if L else '–'
        if f2:
            det, n = sum(get(f2, 'det')), sum(get(f2, 'n'))
            lo, hi = cp(det, n)
            pooled = f'{100 * det / n:.1f} [{lo:.1f}, {hi:.1f}]'
        else:
            pooled = '–'
        lines.append(f'| {lam:g} | {len(tr)} | {cell(tr, "mse", 3)} | {cell(tr, "dr")} | {cell(f1, "dr")} | '
                     f'{cell(f1, "delay")} | {cell(f1, "far")} | **{cell(f2, "dr")}** | {pooled} | **{cell(f2, "delay")}** | '
                     f'{cell(f2, "far")} | {sum(get(f2, "alg1"))}/{len(f2)} |')
        for v, L in G.items():
            if not L:
                continue
            det, n = sum(get(L, 'det')), sum(get(L, 'n'))
            lo, hi = cp(det, n)
            csv.append(','.join(str(x) for x in (
                k, lam, v, len(L), round(np.mean(get(L, 'mse')), 4), round(np.std(get(L, 'mse')), 4),
                round(np.mean(get(L, 'dr')), 2), round(np.std(get(L, 'dr')), 2), round(100 * det / n, 2), round(lo, 2),
                round(hi, 2), round(np.nanmean(get(L, 'delay')), 2), round(np.nanstd(get(L, 'delay')), 2),
                round(np.mean(get(L, 'far')), 2), round(np.std(get(L, 'far')), 2), sum(get(L, 'alg1')))))
    lines.append('')
(R / 'SEEDS_20261209.md').write_text('\n'.join(lines), encoding='utf8')
(R / 'SEEDS_20261209.csv').write_text('\n'.join(csv), encoding='utf8')
print('\n'.join(lines))
