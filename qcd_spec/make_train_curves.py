"""Training curves vs wall-clock time, read from the per-epoch 'log' saved in every results JSON (nothing retrained).
F8: one run, the four logged quantities, stages shaded.  F9: val D and val J vs time, one curve per lambda (d = 8, seed 0).
Each stage optimises a different objective (s0: D, s1/s3: L0+L1, s2: (1-lam)D + lam T + eta H), so they are shown separately."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R, OUT = Path('results/mog'), Path('docs/figs/final')
OUT.mkdir(parents=True, exist_ok=True)
SC = {'s0': ('#dbeafe', 'S0 autoencoder'), 's1': ('#fef3c7', 'S1 fit q0, q1'), 's2': ('#dcfce7', 'S2 task-aware'),
      's3': ('#f3e8ff', 'S3 refit q0, q1')}
PAL = ['#2563eb', '#dc2626', '#16a34a', '#9333ea', '#ea580c', '#0891b2']


def load(tag):
    return json.loads((R / f'{tag}.json').read_text())['log']


def shade(ax, log, label=False, ep=False):
    t0 = 0.0
    for st in SC:
        ts = [(i + 1) if ep else r['t'] / 60 for i, r in enumerate(log) if r['stage'] == st]
        if ts:
            ax.axvspan(t0, ts[-1], color=SC[st][0], zorder=0, label=SC[st][1] if label else None)
            t0 = ts[-1]


def series(log, key, stages=None, ep=False):
    p = [((i + 1) if ep else r['t'] / 60, r[key]) for i, r in enumerate(log)
         if key in r and (stages is None or r['stage'] in stages)]
    return [a for a, _ in p], [b for _, b in p]



def f8(tag='cae_etf_qtf_k8_lam0.25_s0_hmog4r8_olin'):
    log = load(tag)
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    panels = [(ax[0, 0], 'Reconstruction MSE  D', [('D', 'train', '-'), ('val_D', 'val', '--')]),
              (ax[0, 1], 'Detection evidence  J (val)', [('val_J', 'val J', '-')]),
              (ax[1, 0], 'Density NLL  L0, L1 (train)', [('L0', 'L0 (normal)', '-'), ('L1', 'L1 (abnormal)', '--')]),
              (ax[1, 1], 'Stage-2 objective  L = (1-λ)D + λT + ηH', [('loss', 'train', '-'), ('val_loss', 'val', '--')])]
    for i, (a, title, keys) in enumerate(panels):
        shade(a, log, label=(i == 0))
        for j, (k, lab, ls) in enumerate(keys):
            x, y = series(log, k, ['s2'] if a is ax[1, 1] else None)
            a.plot(x, y, ls, color=PAL[j], lw=2, marker='o', ms=3, label=lab)
        a.set_title(title, fontsize=10)
        a.grid(alpha=.3)
        a.legend(fontsize=8, loc='best')
    for a in ax[1]:
        a.set_xlabel('training time (min)')
    fig.suptitle('F8  Training curves, transformer + MoG, d = 8, λ = 0.25, seed 0', y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / 'F8_training_curves.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def f9(k=8, s=0):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    first = True
    for i, lam in enumerate((0, 0.1, 0.25, 0.5, 0.8, 1)):
        p = R / f'cae_etf_qtf_k{k}_lam{lam:g}_s{s}_hmog4r8_olin.json'
        if not p.exists():
            continue
        log = json.loads(p.read_text())['log']
        if first:
            for a in ax:
                shade(a, log, label=(a is ax[0]), ep=True)
            first = False
        for a, key in zip(ax, ('val_D', 'val_J')):
            x, y = series(log, key, ep=True)
            a.plot(x, y, color=PAL[i], lw=1.8, label=f'λ = {lam:g}')
    ax[0].set_title('Validation reconstruction MSE  D', fontsize=10)
    ax[1].set_title('Validation detection evidence  J', fontsize=10)
    ax[1].set_yscale('symlog', linthresh=1)
    for a in ax:
        a.set_xlabel('training epoch (all stages, 45 in total)')
        a.grid(alpha=.3)
    ax[1].legend(fontsize=8, loc='upper left')
    ax[0].legend(fontsize=7, loc='upper right')
    fig.suptitle(f'F9  Training curves per λ, transformer + MoG, d = {k}, seed {s}', y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / 'F9_training_per_lambda.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    f8()
    f9()
    print('ok')
