"""Figures for the progress e-mail (2026-11-21). Read from the saved per-epoch logs and calibration files only.
  E1  training curves, MSE and J only (train and validation), d = 8 and 64, lambda 0 / 0.5 / 1
  E2  what is wrong: mean score on normal validation flights vs lambda (must be < 0, Algorithm 1)"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LIVE, OUT = Path('results/stable/live'), Path('docs/figs/email')
OUT.mkdir(parents=True, exist_ok=True)
SC = {'s0': ('#dbeafe', 'S0 autoencoder'), 's1': ('#fef3c7', 'S1 fit q0, q1'), 's2': ('#dcfce7', 'S2 task-aware'),
      's3': ('#f3e8ff', 'S3 refit q0, q1')}
OFF, NEP = {'s0': 0, 's1': 10, 's2': 20, 's3': 35}, {'s0': 10, 's1': 10, 's2': 15, 's3': 10}
LCOL = {0: '#2563eb', 0.5: '#16a34a', 1: '#dc2626'}


def tag(k, lam):
    return f'cae_etf_qtf_k{k}_lam{lam:g}_s0_hmog4r8_obn' + ('_jc5' if lam else '') + '_st'


def rows(k, lam):
    return [r for r in (json.loads(l) for l in (LIVE / f'{tag(k, lam)}.jsonl').read_text().splitlines()[1:])
            if r['stage'] in SC]


def series(rs, key, stages=None):
    out = []
    for st in SC:
        p = [(OFF[st] + r['epoch'] + 1, r[key]) for r in rs if r['stage'] == st and r.get(key) is not None
             and (stages is None or st in stages)]
        if p:
            out.append(p)
    return out


def e1():
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    for j, k in enumerate((8, 64)):
        for lam in (0, 0.5, 1):
            rs = rows(k, lam)
            for i, (tr, va, yl) in enumerate([('D', 'val_D', 'reconstruction MSE  D'),
                                              ('J', 'val_J', 'detection evidence  J')]):
                a = ax[i, j]
                for n, seg in enumerate(series(rs, tr, ('s0', 's2') if tr == 'D' else ('s2',))):
                    a.plot(*zip(*seg), '-', color=LCOL[lam], lw=2, label=f'λ {lam:g} train' if n == 0 else None)
                for n, seg in enumerate(series(rs, va)):
                    a.plot(*zip(*seg), '--', color=LCOL[lam], lw=1.4, alpha=.85,
                           label=f'λ {lam:g} validation' if n == 0 else None)
                a.set_ylabel(yl)
    for i in range(2):
        for j, k in enumerate((8, 64)):
            a = ax[i, j]
            for st, (c, lab) in SC.items():
                a.axvspan(OFF[st] + .5, OFF[st] + NEP[st] + .5, color=c, zorder=0, label=lab if i == 0 else None)
            a.grid(alpha=.3)
            a.set_title(f'd = {k}: ' + ('MSE' if i == 0 else 'J (per-step log-likelihood ratio on abnormal '
                                                                'flights)'), fontsize=10)
    ax[1, 0].set_yscale('symlog', linthresh=1)
    ax[1, 1].set_yscale('symlog', linthresh=1)
    for a in ax[1]:
        a.set_xlabel('epoch (all stages)')
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle('Training curves: MSE and J  (solid = train, dashed = validation; J is only trained in S2)',
                 y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / 'E1_training_mse_J.png', dpi=140, bbox_inches='tight')
    plt.close(fig)


def e2():
    C = json.loads(Path('results/calib/calib.json').read_text())
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    lams = (0, 0.1, 0.25, 0.5, 0.8, 1)
    for k, c in ((8, '#2563eb'), (64, '#dc2626')):
        y = [C[f'ckpt_stable/{tag(k, l)}']['mean_s_val'] for l in lams]
        ax.plot(lams, y, 'o-', color=c, lw=2, ms=7, label=f'd = {k}')
    raw = C['ckpt_mog/raw_qtf_s0_hmog4r8']['mean_s_val']
    ax.axhline(0, color='k', lw=1)
    ax.axhspan(ax.get_ylim()[0] if ax.get_ylim()[0] < 0 else -1.2, 0, color='#dcfce7', zorder=0,
               label='valid region (Algorithm 1)')
    ax.set_xlabel('λ')
    ax.set_ylabel('mean score  log q1 − log q0  on normal val flights')
    ax.set_title(f'What is wrong: the score is positive on normal flights\n(uncompressed model: {raw:+.1f}; '
                 'must be < 0 for a valid threshold)', fontsize=10)
    ax.set_xticks(lams)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'E2_whats_wrong.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    e1()
    e2()
    print('ok')
