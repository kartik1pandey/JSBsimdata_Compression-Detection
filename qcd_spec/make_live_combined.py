"""Live training plots (2026-11-26): combined loss L = (1 - lam) D + lam T + eta H per epoch, train and validation,
plus the two separations val_J (abnormal, want > 0) and val_J0 (normal, want > 0 so that E0(s) < 0).
    py make_live_combined.py <folder with *.jsonl> <out.png>
Train 'loss' exists in S0 (= D) and S2 (the full objective); validation val_loss in every stage at the stage's lambda."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

src, out = Path(sys.argv[1]), sys.argv[2]
files = sorted(src.glob('*.jsonl'))
fig, ax = plt.subplots(len(files), 3, figsize=(17, 2.6 * len(files)), squeeze=False)
SH = {'s0': '#f1f5f9', 's1': '#ecfdf5', 's2': '#fff7ed', 's3': '#eff6ff'}
for r, f in enumerate(files):
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    args = rows[0]
    rows = [x for x in rows[1:] if 'epoch' in x and x.get('stage') in SH]
    x = list(range(len(rows)))
    st = [x_['stage'] for x_ in rows]
    for a in ax[r]:
        i0 = 0
        for i in range(1, len(st) + 1):
            if i == len(st) or st[i] != st[i0]:
                a.axvspan(i0 - .5, i - .5, color=SH[st[i0]], zorder=0)
                a.text((i0 + i - 1) / 2, 1.0, st[i0].upper(), transform=a.get_xaxis_transform(), ha='center',
                       va='bottom', fontsize=7, color='0.4')
                i0 = i
        a.grid(alpha=.3)
    tr = [(i, v['loss']) for i, v in enumerate(rows) if v['stage'] == 's2' and v.get('loss') is not None]
    ax[r, 0].plot(*zip(*tr), 'o-', color='#dc2626', ms=3, label='train (S2 objective)') if tr else None
    s2v = [(i, v['val_loss']) for i, v in enumerate(rows) if v['stage'] == 's2']
    ax[r, 0].plot(*zip(*s2v), 's--', color='#2563eb', ms=3, label='validation') if s2v else None
    ax[r, 0].set_title('S2 combined loss (1−λ)D + λT + ηH', fontsize=9)
    ax[r, 1].plot(x, [v.get('val_loss') for v in rows], 's-', color='#2563eb', ms=3)
    ax[r, 1].set_title('validation combined loss, all stages (at the stage λ)', fontsize=9)
    ax[r, 2].plot(x, [v.get('val_J') for v in rows], 'o-', color='#ea580c', ms=3, label='val J1 (abnormal)')
    ax[r, 2].plot(x, [v.get('val_J0') for v in rows], 'o-', color='#16a34a', ms=3, label='val J0 (normal) = −E0(s)')
    ax[r, 2].axhline(0, color='k', lw=1)
    ax[r, 2].set_title('separations on validation (both should be > 0)', fontsize=9)
    ax[r, 0].set_ylabel(f"d={args['k']} λ={args['lam']:g}" + (' j0' if args.get('j0term') else ''), fontsize=9)
    if r == 0:
        ax[r, 0].legend(fontsize=7)
        ax[r, 2].legend(fontsize=7)
for a in ax[-1]:
    a.set_xlabel('epoch (all stages in order)')
fig.tight_layout()
fig.savefig(out, dpi=110, bbox_inches='tight')
print('ok', len(files))
