"""Separate small learning rates in stage 2 (2026-12-15): lr(f,g) and lr(q0,q1) set apart (--lr-fg2, --lr-q2);
(1e-3, 1e-3) = the j0bm runs.
Reads results/{alpha, ft2_alpha, j0bm_grid, ft2_j0bm}. Writes figures/alpha/
  A1_stability_lam{λ}.png  S2 training loss, train/val D, val J1 and J0, val loss per epoch, one line per alpha
  A2_metrics.png           MSE, detection (trained vs F2 fine-tune), delay, FAR per alpha, lambda 0.8 and 0.25
  A3_lambda.png            detection and MSE vs lambda per alpha (trained and F2)
and results/ALPHA_20261215.md (table incl. stability numbers: epochs with val J1 <= 0, sd of val loss, last 15 ep).
    py make_alpha_figs.py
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
R, OUT = ROOT / 'results', ROOT / 'figures' / 'alpha'
OUT.mkdir(parents=True, exist_ok=True)
pat = re.compile(r'_k(\d+)_lam([\d.]+)_s(\d)_.*?sep2(?:_lrf([\d.e-]+)q([\d.e-]+))?(_ft2.*)?$')


def load():
    runs = defaultdict(dict)                    # (k, lam, seed, cfg) -> {'tr': json, 'F2': json}
    for folder in ('alpha', 'j0bm_grid', 'ft2_alpha', 'ft2_j0bm'):
        for f in glob.glob(str(R / folder / '*.json')):
            t = Path(f).stem
            m = pat.search(t)
            if not m:
                continue
            k, lam, s, al, on, ft = m.groups()
            if ft and not ft.endswith('_kvaldr_p1w200'):
                continue
            cfg = f'{float(al):g}/{float(on):g}' if al else '1'
            runs[(int(k), float(lam), int(s), cfg)]['F2' if ft else 'tr'] = json.loads(Path(f).read_text())
    return {k: v for k, v in runs.items() if 'tr' in v}


RUNS = load()
CFGS = ['1'] + sorted({c for (_, _, _, c) in RUNS if c != '1'}, key=lambda c: tuple(float(v) for v in c.split('/')))
LAB = lambda c: 'f,g 1e-3 / q 1e-3 (spec)' if c == '1' else 'f,g {} / q {}'.format(*c.split('/'))
COL = dict(zip(CFGS, plt.cm.viridis(np.linspace(0, 0.9, len(CFGS)))))


def s2(m):
    return [r for r in m['log'] if r.get('stage') == 's2']


def stab(m):
    r = s2(m)
    vj = np.array([x['val_J'] for x in r])
    vl = np.array([x['val_loss'] for x in r])
    return int((vj <= 0).sum()), float(np.std(vl[-15:]))


# A1: stability curves
for lam in (0.8, 0.25):
    fig, ax = plt.subplots(1, 5, figsize=(22, 4.2))
    for c in CFGS:
        key = (8, lam, 0, c)
        if key not in RUNS:
            continue
        r = s2(RUNS[key]['tr'])
        ep = [x['epoch'] for x in r]
        kw = dict(color=COL[c], label=LAB(c), lw=1.6)
        ax[0].plot(ep, [x['loss'] for x in r], **kw)
        ax[1].plot(ep, [x['D'] for x in r], **kw)
        ax[1].plot(ep, [x['val_D'] for x in r], color=COL[c], lw=1, ls='--')
        ax[2].plot(ep, [x['val_J'] for x in r], **kw)
        ax[3].plot(ep, [x['val_J0'] for x in r], **kw)
        ax[4].plot(ep, [x['val_loss'] for x in r], **kw)
    for a_, t in zip(ax, ['S2 training loss (combined)', 'D: train (solid), val (dashed)', 'val J1 (fault separation)',
                          'val J0 (normal separation)', 'val loss (combined)']):
        a_.set_title(t, fontsize=10)
        a_.set_xlabel('S2 epoch')
        a_.grid(alpha=0.3)
    for a_ in ax[2:4]:
        a_.axhline(0, color='k', lw=0.8)
    ax[0].legend(fontsize=8)
    fig.suptitle(f'Stage-2 training, d = 8, λ = {lam:g}, seed 0: do smaller, separate learning rates stabilise it?')
    fig.tight_layout()
    fig.savefig(OUT / f'A1_stability_lam{lam:g}.png', dpi=130)
    plt.close(fig)


def met(m, base):
    d = m['detect']
    return dict(dr=100 * d['DR'], delay=d['ADD_median_s'] or np.nan, far=100 * m['FA_test_normal'],
                mse=base['D_test_normal'])


# A2: metrics per alpha (seed 0)
fig, ax = plt.subplots(2, 4, figsize=(20, 8))
for i, lam in enumerate((0.8, 0.25)):
    cs = [c for c in CFGS if (8, lam, 0, c) in RUNS]
    x = np.arange(len(cs))
    for j, (k, t) in enumerate([('mse', 'test MSE (normal)'), ('dr', 'detection rate %'), ('delay', 'median delay s'),
                                ('far', 'test false-alarm rate %')]):
        tr = [met(RUNS[(8, lam, 0, c)]['tr'], RUNS[(8, lam, 0, c)]['tr'])[k] for c in cs]
        f2 = [met(RUNS[(8, lam, 0, c)]['F2'], RUNS[(8, lam, 0, c)]['tr'])[k] if 'F2' in RUNS[(8, lam, 0, c)]
              else np.nan for c in cs]
        a_ = ax[i, j]
        if k == 'mse':
            a_.bar(x, tr, color=[COL[c] for c in cs])
        else:
            a_.bar(x - 0.2, tr, 0.4, color='#9aa5b1', label='trained (no fine-tune)')
            a_.bar(x + 0.2, f2, 0.4, color='#2f6f9f', label='after F2 fine-tune')
        if k == 'far':
            a_.axhline(5, color='r', lw=0.8, ls='--')
        a_.set_xticks(x, [LAB(c).replace(' / ', '\n') for c in cs], fontsize=7)
        a_.set_title(f'λ = {lam:g}: {t}', fontsize=10)
        a_.grid(axis='y', alpha=0.3)
ax[0, 1].legend(fontsize=8)
fig.suptitle('Stage-2 learning rates (f,g / q): results (seed 0; ±8 points is the 95 % interval of one run)')
fig.tight_layout()
fig.savefig(OUT / 'A2_metrics.png', dpi=130)
plt.close(fig)

# A3: lambda sweep per alpha (mean over available seeds)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
for c in CFGS:
    agg = defaultdict(lambda: defaultdict(list))
    for (k, lam, s, cc), v in RUNS.items():
        if k != 8 or cc != c:
            continue
        agg[lam]['mse'].append(v['tr']['D_test_normal'])
        agg[lam]['tr'].append(100 * v['tr']['detect']['DR'])
        if 'F2' in v:
            agg[lam]['F2'].append(100 * v['F2']['detect']['DR'])
    if len(agg) < 2:
        continue
    L = sorted(agg)
    for a_, key in zip(ax, ('mse', 'tr', 'F2')):
        y = [np.mean(agg[l][key]) if agg[l][key] else np.nan for l in L]
        a_.plot(L, y, 'o-', color=COL[c], label=LAB(c))
for a_, t in zip(ax, ('test MSE', 'detection % (trained, no fine-tune)', 'detection % (after F2 fine-tune)')):
    a_.set_title(t)
    a_.set_xlabel('λ')
    a_.grid(alpha=0.3)
ax[0].legend(fontsize=8)
fig.suptitle('λ sweep per learning-rate pair, d = 8 (mean over the seeds available for each point)')
fig.tight_layout()
fig.savefig(OUT / 'A3_lambda.png', dpi=130)
plt.close(fig)

# table
lines = ['# Stage-2 learning rates (2026-12-15)', '',
         'Stage-2 learning rates of encoder+decoder (f,g) and q0,q1; other stages 1e-3. d = 8. Stability: number of S2 epochs '
         'with val J1 ≤ 0 (each one is a jump in the validation loss) and sd of val loss over the last 15 S2 epochs.', '',
         '| λ | seed | lr f,g / q | MSE | DR trained % | DR F2 % | delay F2 s | FAR F2 % | val J1≤0 epochs | sd val loss |',
         '|' + '---|' * 10]
for (k, lam, s, c) in sorted(RUNS, key=lambda t: (t[1], t[2], CFGS.index(t[3]))):
    if k != 8:
        continue
    v = RUNS[(k, lam, s, c)]
    if not (c != '1' or any(cc != '1' for (kk, ll, ss, cc) in RUNS if (kk, ll, ss) == (k, lam, s))):
        continue                                # alpha = 1 rows only where there is an alpha run to compare
    tr = met(v['tr'], v['tr'])
    f2 = met(v['F2'], v['tr']) if 'F2' in v else None
    nj, sdl = stab(v['tr'])
    fmt = lambda d, key: f'{d[key]:.1f}' if d and not np.isnan(d[key]) else '–'
    lines.append(f'| {lam:g} | {s} | {LAB(c)} | {tr["mse"]:.3f} | {tr["dr"]:.1f} | {fmt(f2, "dr")} | '
                 f'{fmt(f2, "delay")} | {fmt(f2, "far")} | {nj} | {sdl:.2f} |')
(R / 'ALPHA_20261215.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines))
