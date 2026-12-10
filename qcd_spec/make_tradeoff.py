"""Delay vs MSE (and DR vs MSE) trade-off for the supervisor loss + BatchNorm fix group (2026-12-08).
Reads results/j0bm_grid (MSE of the trained model), results/ft_j0bm (old fine-tune, last epoch) and
results/ft2_j0bm (F1 = epoch by validation DR, F2 = F1 + normal-window hinge). The fine-tune leaves the encoder
and decoder frozen, so MSE is the trained model's. One point per (d, lambda, seed); lines join seed means.
Uncompressed (297 features) = dashed line. Writes figures/tradeoff/T_delay_mse.png.
    py make_tradeoff.py
"""
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / 'results'
OUT = ROOT / 'figures' / 'tradeoff'
OUT.mkdir(parents=True, exist_ok=True)
RAW = dict(DR=70.7, delay=39.5)
pat = re.compile(r'_k(\d+)_lam([\d.]+)_s(\d)_')


def load(folder, pick):
    o = {}
    for f in glob.glob(str(R / folder / '*.json')):
        t = Path(f).stem
        if not pick(t):
            continue
        k, lam, s = pat.search(t).groups()
        m = json.loads(Path(f).read_text())
        o[(int(k), float(lam), int(s))] = m
    return o


base = load('j0bm_grid', lambda t: 'ft' not in t)
mse = {key: m['D_test_normal'] for key, m in base.items()}
VERS = {
    'before fine-tune': base,
    'old fine-tune (last epoch)': load('ft_j0bm', lambda t: t.endswith('_e10_last')),
    'F1: epoch by validation DR': load('ft2_j0bm', lambda t: t.endswith('_kvaldr')),
    'F2: F1 + normal-window hinge': load('ft2_j0bm', lambda t: t.endswith('_kvaldr_p1w200')),
}
STYLE = {'before fine-tune': ('#94a3b8', 'o', ':'), 'old fine-tune (last epoch)': ('#f59e0b', 's', '--'),
         'F1: epoch by validation DR': ('#2563eb', 'D', '-'), 'F2: F1 + normal-window hinge': ('#dc2626', '^', '-')}

fig, axs = plt.subplots(2, 2, figsize=(13, 9.5), dpi=140)
rows = []
for r, k in enumerate((8, 64)):
    for name, runs in VERS.items():
        c, mk, ls = STYLE[name]
        g = defaultdict(list)
        for (kk, lam, s), m in runs.items():
            if kk != k or (kk, lam, s) not in mse or not m['detect']['ADD_median_s']:
                continue
            g[lam].append((mse[(kk, lam, s)], m['detect']['ADD_median_s'], 100 * m['detect']['DR'],
                           100 * m['FA_test_normal'], s))
            rows.append((k, lam, s, name, mse[(kk, lam, s)], m['detect']['ADD_median_s'], 100 * m['detect']['DR'],
                         100 * m['FA_test_normal']))
        if not g:
            continue
        lams = sorted(g)
        for j, (ax, col) in enumerate(((axs[r, 0], 1), (axs[r, 1], 2))):
            pts = np.array([p for lam in lams for p in g[lam]])
            ax.scatter(pts[:, 0], pts[:, col], color=c, marker=mk, s=28, alpha=.45)
            mx = [np.mean([p[0] for p in g[l]]) for l in lams]
            my = [np.mean([p[col] for p in g[l]]) for l in lams]
            ax.plot(mx, my, ls=ls, color=c, marker=mk, ms=7, lw=1.8, label=name)
            if name.startswith('F2'):
                for l, x, y in zip(lams, mx, my):
                    n = len(g[l])
                    ax.annotate(f'λ={l:g}' + (f' ({n} seeds)' if n > 1 else ''), (x, y), xytext=(5, 5),
                                textcoords='offset points', fontsize=8, color='#7f1d1d')
    axs[r, 0].axhline(RAW['delay'], color='k', ls='--', lw=1, label='uncompressed (297 features)')
    axs[r, 1].axhline(RAW['DR'], color='k', ls='--', lw=1, label='uncompressed (297 features)')
    axs[r, 0].set_ylabel(f'd = {k}: median detection delay (s)')
    axs[r, 1].set_ylabel(f'd = {k}: detection rate (%)')
    for ax in axs[r]:
        ax.set_xlabel('reconstruction MSE / σ² (test normal flights)')
        ax.grid(alpha=.3)
axs[0, 0].set_title('Delay vs MSE (lower-left is better)')
axs[0, 1].set_title('Detection rate vs MSE (upper-left is better)')
axs[0, 0].legend(fontsize=8, loc='upper right')
fig.suptitle('Trade-off, supervisor loss + BatchNorm fix: one point per λ and seed, lines = seed mean, α = 0.05',
             fontsize=12)
fig.tight_layout()
fig.savefig(OUT / 'T_delay_mse.png', bbox_inches='tight')
with open(OUT / 'T_delay_mse.csv', 'w') as fh:
    fh.write('d,lambda,seed,version,MSE,median_delay_s,DR_pct,FAR_pct\n')
    for row in sorted(rows):
        fh.write(','.join(str(round(v, 4)) if isinstance(v, float) else str(v) for v in row) + '\n')
print('ok', len(rows))
