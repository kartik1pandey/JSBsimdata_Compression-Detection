"""Live training curves of the stable runs (results/stable/live/*.jsonl, one JSON line per epoch, written while
training). Nothing is retrained. x = epoch over all stages (S0 10, S1 10, S2 15, S3 10), stages shaded.
Colour = lambda, solid = k 8, dashed = k 64. Every point is the MEAN over one epoch (70 iterations, batch 8 + 8)
for training values, and over the full validation sets (140 normal + 140 abnormal flights) for 'val' values."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LIVE, OUT = Path('results/stable/live'), Path('docs/figs/stable')
OUT.mkdir(parents=True, exist_ok=True)
SC = {'s0': ('#dbeafe', 'S0 autoencoder'), 's1': ('#fef3c7', 'S1 fit q0, q1'), 's2': ('#dcfce7', 'S2 task-aware'),
      's3': ('#f3e8ff', 'S3 refit q0, q1')}
NEP = {'s0': 10, 's1': 10, 's2': 15, 's3': 10}
LAMS = (0, 0.1, 0.25, 0.5, 0.8, 1)
PAL = ['#2563eb', '#dc2626', '#16a34a', '#9333ea', '#ea580c', '#0891b2']
OFF = {'s0': 0, 's1': 10, 's2': 20, 's3': 35}


def runs():
    out = []
    for p in sorted(LIVE.glob('*_st.jsonl')):
        m = re.search(r'_k(\d+)_lam([\d.]+)_s0', p.name)
        rows = [json.loads(l) for l in p.read_text().splitlines()[1:]]
        rows = [r for r in rows if r['stage'] in SC]
        out.append((int(m.group(1)), float(m.group(2)), rows))
    return out


def shade(ax):
    for st, (c, lab) in SC.items():
        ax.axvspan(OFF[st] + 0.5, OFF[st] + NEP[st] + 0.5, color=c, zorder=0, label=lab)


PANELS = [('D', 'train reconstruction MSE  D', None), ('val_D', 'val reconstruction MSE  D', None),
          ('L0', 'train NLL of q0 on normal  L0', ('s1', 's2', 's3')), ('L1', 'train NLL of q1 on abnormal  L1',
                                                                          ('s1', 's2', 's3')),
          ('loss', 'train stage-2 objective  (1-λ)D + λT + ηH', ('s2',)),
          ('val_loss', 'val stage-2 objective (at current λ)', ('s2',)),
          ('J', 'train detection evidence  J (capped)', ('s2',)), ('val_J', 'val detection evidence  J', None)]


def main():
    R = runs()
    fig, axs = plt.subplots(4, 2, figsize=(12, 14), sharex=True)
    for ax, (key, title, stages) in zip(axs.flat, PANELS):
        shade(ax)
        for k, lam, rows in R:
            first = True
            for st in SC:                             # one segment per stage: no line across a stage gap
                pts = [(OFF[st] + r['epoch'] + 1, r[key]) for r in rows
                       if r['stage'] == st and r.get(key) is not None and (stages is None or st in stages)]
                if pts:
                    ax.plot(*zip(*pts), ls='-' if k == 8 else '--', color=PAL[LAMS.index(lam)], lw=1.6,
                            marker='o', ms=2.5, label=f'k {k}, λ {lam:g}' if first else None)
                    first = False
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=.3)
        if key == 'val_J':
            ax.set_yscale('symlog', linthresh=1)
    for ax in axs[-1]:
        ax.set_xlabel('epoch (all stages)')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h[:4], l[:4], loc='upper center', ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.975))
    fig.legend(h[4:], l[4:], loc='upper center', ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle('Stable runs, transformer + MoG (seed 0): every loss per epoch   [solid k = 8, dashed k = 64]',
                 y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / 'S_live_losses.png', dpi=130)
    print('runs', [(k, lam, len(r)) for k, lam, r in R])


if __name__ == '__main__':
    main()
