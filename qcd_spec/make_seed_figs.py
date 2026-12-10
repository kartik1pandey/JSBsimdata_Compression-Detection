"""Figures from results/SEEDS_20261209.csv (2026-12-09), d = 8, supervisor loss + BatchNorm fix, 3 seeds per lambda.
  figures/seeds/S1_lambda.png    MSE, detection rate, median delay, test FAR vs lambda (mean ± sd over seeds)
  figures/seeds/S2_tradeoff.png  median delay vs MSE and detection rate vs MSE (mean ± sd over seeds, both axes)
    py make_seed_figs.py
"""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'figures' / 'seeds'
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / 'results' / 'SEEDS_20261209.csv')
df = df[(df.d == 8) & (df.n_seeds >= 3)].sort_values('lambda')
RAW = dict(DR=70.7, delay=39.5, FAR=2.9)
ST = {'trained': ('#94a3b8', 'o', 'trained model (no fine-tune)'),
      'F1': ('#2563eb', 'D', 'F1: q fine-tune, epoch by validation DR'),
      'F2': ('#dc2626', '^', 'F2: F1 + hinge on worst 50 s window of normal flights')}

fig, axs = plt.subplots(1, 4, figsize=(19, 4.6), dpi=140)
for v, (c, mk, lab) in ST.items():
    g = df[df.version == v]
    off = {'trained': -0.008, 'F1': 0, 'F2': 0.008}[v]
    for ax, (m, s) in zip(axs[1:], (('DR_mean', 'DR_sd'), ('delay_mean', 'delay_sd'), ('FAR_mean', 'FAR_sd'))):
        ax.errorbar(g['lambda'] + off, g[m], yerr=g[s], color=c, marker=mk, ms=6, lw=1.6, capsize=3, label=lab)
g = df[df.version == 'F2']
axs[0].errorbar(g['lambda'], g['MSE_mean'], yerr=g['MSE_sd'], color='#334155', marker='o', lw=1.6, capsize=3)
axs[0].set_title('Reconstruction MSE / σ² (test normals)')
axs[1].set_title('Detection rate % (test, α = 0.05)')
axs[2].set_title('Median detection delay (s)')
axs[3].set_title('Test false-alarm rate % (target 5)')
axs[1].axhline(RAW['DR'], color='k', ls='--', lw=1, label='uncompressed (297 features, seed 0)')
axs[2].axhline(RAW['delay'], color='k', ls='--', lw=1)
axs[3].axhline(5, color='#16a34a', ls=':', lw=1.2)
axs[3].axhline(RAW['FAR'], color='k', ls='--', lw=1)
for ax in axs:
    ax.set_xlabel('λ')
    ax.grid(alpha=.3)
    ax.set_xticks(sorted(df['lambda'].unique()))
    ax.tick_params(axis='x', labelsize=7)
axs[1].legend(fontsize=7.5, loc='lower right')
fig.suptitle('d = 8, supervisor loss + BatchNorm fix: mean ± sd over 3 seeds per λ', fontsize=12)
fig.tight_layout()
fig.savefig(OUT / 'S1_lambda.png', bbox_inches='tight')

fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=140)
for v, (c, mk, lab) in ST.items():
    g = df[df.version == v]
    for ax, (m, s) in zip(axs, (('delay_mean', 'delay_sd'), ('DR_mean', 'DR_sd'))):
        ax.errorbar(g['MSE_mean'], g[m], xerr=g['MSE_sd'], yerr=g[s], color=c, marker=mk, ms=6, lw=1.4,
                    capsize=2.5, label=lab, alpha=.9)
        if v == 'F2':
            for _, r in g.iterrows():
                ax.annotate(f"λ={r['lambda']:g}", (r['MSE_mean'], r[m]), xytext=(4, 4), textcoords='offset points',
                            fontsize=7.5, color='#7f1d1d')
axs[0].axhline(RAW['delay'], color='k', ls='--', lw=1, label='uncompressed (297 features)')
axs[1].axhline(RAW['DR'], color='k', ls='--', lw=1, label='uncompressed (297 features)')
axs[0].set_ylabel('median detection delay (s)')
axs[1].set_ylabel('detection rate (%)')
axs[0].set_title('Delay vs MSE (lower-left is better)')
axs[1].set_title('Detection rate vs MSE (upper-left is better)')
for ax in axs:
    ax.set_xlabel('reconstruction MSE / σ² (test normal flights)')
    ax.grid(alpha=.3)
axs[0].legend(fontsize=7.5, loc='upper left')
fig.suptitle('Trade-off, d = 8, supervisor loss + BatchNorm fix: mean ± sd over 3 seeds per λ (α = 0.05)',
             fontsize=12)
fig.tight_layout()
fig.savefig(OUT / 'S2_tradeoff.png', bbox_inches='tight')
print('ok')
