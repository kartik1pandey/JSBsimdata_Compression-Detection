"""Training-stability fixes, all cases (2026-12-15). Reads results/{alpha, fixes, j0bm_grid} + F2 fine-tunes
results/{ft2_alpha, ft2_fixes, ft2_j0bm}; d = 8, seed 0. Writes figures/fixes/:
  X0_diagram.png          where each fix acts in the stage-2 training loop
  X1_curves_lam{λ}.png    S2 curves per case: training loss, train/val D, val J1, val J0, val loss
  X2_summary_lam{λ}.png   per case: detection (no fine-tune vs F2), MSE, delay, FAR, stability
and results/FIXES_20261215.md (table, all cases).  py make_fix_figs.py
"""
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R, OUT = ROOT / 'results', ROOT / 'figures' / 'fixes'
OUT.mkdir(parents=True, exist_ok=True)
pat = re.compile(r'_k8_lam([\d.]+)_s0_hmog4r8_obn_jc5_st_j0_bm_do0\.1_wd0\.01_sep2(?P<cfg>(?:_(?!ft2)[^_]+)*)(?P<ft>_ft2.*)?$')


def label(cfg):
    if not cfg:
        return 'baseline (lr 1e-3/1e-3, eps 1e-3)'
    parts = []
    m = re.search(r'_lrf([\d.e-]+)q([\d.e-]+)', cfg)
    if m:
        parts.append(f'lr f,g {float(m[1]):g} / q {float(m[2]):g}')
    for key, txt in (('_eps', 'eps {}'), ('_in', '{} q steps'), ('_wm', 'λ ramp {} ep'), ('_bs', 'batch {}'),
                     ('_e2', '{} S2 epochs')):
        m = re.search(re.escape(key) + r'([\d.e-]+)', cfg)
        if m:
            parts.append(txt.format(m[1]))
    return ', '.join(parts)


RUNS = {}
for folder in ('j0bm_grid', 'alpha', 'fixes', 'ft2_j0bm', 'ft2_alpha', 'ft2_fixes'):
    for f in glob.glob(str(R / folder / '*.json')):
        m = pat.search(Path(f).stem)
        if not m or (m['ft'] and not m['ft'].endswith('_kvaldr_p1w200')):
            continue
        key = (float(m[1]), m['cfg'] or '')
        RUNS.setdefault(key, {})['F2' if m['ft'] else 'tr'] = json.loads(Path(f).read_text())
RUNS = {k: v for k, v in RUNS.items() if 'tr' in v}


def s2(m):
    return [r for r in m['log'] if r.get('stage') == 's2']


def stats(v):
    r = s2(v['tr'])
    vl, vj, vj0 = (np.array([x[k] for x in r]) for k in ('val_loss', 'val_J', 'val_J0'))
    d = dict(mse=v['tr']['D_test_normal'], dr=100 * v['tr']['detect']['DR'], jumps=int(((vj <= 0) | (vj0 <= 0)).sum()),
             sd=float(np.std(vl[-15:])), j1=float(vj[-5:].mean()), j0=float(vj0[-5:].mean()))
    if 'F2' in v:
        f = v['F2']
        d.update(dr2=100 * f['detect']['DR'], delay=f['detect']['ADD_median_s'] or np.nan, far=100 * f['FA_test_normal'])
    return d


# X0: diagram
fig, ax = plt.subplots(figsize=(12, 5.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 5.2); ax.axis('off')


def box(x, y, w, h, t, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05,rounding_size=0.15', fc=c, ec='k', lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=10)


box(0.2, 2.1, 1.9, 1.0, 'minibatch\nnormal + faulty', '#e8eef7')
box(2.9, 3.3, 2.4, 1.1, 'q0, q1 update\n(NLL fit of codes)', '#dcefe4')
box(2.9, 0.9, 2.4, 1.1, 'encoder f + decoder g\nupdate', '#dcefe4')
box(6.2, 0.9, 2.9, 1.1, 'loss (1−λ)D + λT + ηH\nT = −log max(ε, J)', '#fbe3e3')
box(9.9, 2.1, 1.9, 1.0, 'validation\nJ1, J0, loss', '#eeeeee')
for a, b in [((2.1, 2.6), (2.9, 3.8)), ((2.1, 2.6), (2.9, 1.5)), ((5.3, 3.85), (5.3 + 0.01, 2.05)),
             ((6.2, 1.45), (5.3, 1.45)), ((9.1, 1.45), (9.9, 2.4)), ((5.3, 3.85), (9.9, 2.8))]:
    ax.annotate('', b, a, arrowprops=dict(arrowstyle='->', lw=1.3))
fixes = [((4.1, 4.75), 'more q steps per encoder step (inner 10)\nq lr (1e-5 … 1e-3)'),
         ((4.1, 0.35), 'encoder lr (1e-5, 1e-4, 3e-4)\nlonger S2 (60 epochs)'),
         ((7.65, 2.45), 'ε = 0.01 / 0.1: lower cliff,\nbounded gradient −1/ε'),
         ((7.65, 0.35), 'λ ramp 15 epochs instead of 5'),
         ((1.15, 1.55), 'batch 16 per class\n(less gradient noise)')]
for (x, y), t in fixes:
    ax.text(x, y, t, ha='center', va='center', fontsize=8.8, color='#b02a37', style='italic')
ax.set_title('Stage-2 joint training: where each tested fix acts (red)', fontsize=12)
fig.tight_layout(); fig.savefig(OUT / 'X0_diagram.png', dpi=140); plt.close(fig)

lines = ['# Training-stability fixes: all cases (2026-12-15)', '',
         'd = 8, seed 0, supervisor loss + BatchNorm fix. "jumps" = S2 epochs with val J1 ≤ 0 or val J0 ≤ 0 (each is a '
         'cliff in the validation loss); "sd" = sd of the val loss over the last 15 S2 epochs (lower = steadier); J1, J0 = '
         'mean val separation over the last 5 S2 epochs (higher = better). One run: ±8 points 95 % interval on detection.', '']
for lam in sorted({k[0] for k in RUNS}, reverse=True):
    cases = sorted([c for (l, c) in RUNS if l == lam], key=lambda c: (c != '', c))
    if len(cases) < 2:
        continue
    col = dict(zip(cases, plt.cm.tab20(np.linspace(0, 1, max(len(cases), 2)))))
    col[''] = (0, 0, 0, 1)
    # X1 curves
    fig, axs = plt.subplots(1, 5, figsize=(24, 4.6))
    for c in cases:
        r = s2(RUNS[(lam, c)]['tr'])
        ep = [x['epoch'] for x in r]
        kw = dict(color=col[c], lw=2.4 if c == '' else 1.4, label=label(c))
        axs[0].plot(ep, [x['loss'] for x in r], **kw)
        axs[1].plot(ep, [x['val_D'] for x in r], **kw)
        axs[2].plot(ep, [x['val_J'] for x in r], **kw)
        axs[3].plot(ep, [x['val_J0'] for x in r], **kw)
        axs[4].plot(ep, [x['val_loss'] for x in r], **kw)
    for a, t in zip(axs, ['S2 training loss', 'val D (reconstruction)', 'val J1 (fault separation)',
                          'val J0 (normal separation)', 'val loss (jumps = J ≤ 0)']):
        a.set_title(t); a.set_xlabel('S2 epoch'); a.grid(alpha=0.3)
    axs[2].axhline(0, color='k', lw=0.8); axs[3].axhline(0, color='k', lw=0.8)
    axs[0].legend(fontsize=7, loc='best')
    fig.suptitle(f'λ = {lam:g}: stage-2 curves for every tested case (black = current recipe)')
    fig.tight_layout(); fig.savefig(OUT / f'X1_curves_lam{lam:g}.png', dpi=120); plt.close(fig)
    # X2 summary
    S = {c: stats(RUNS[(lam, c)]) for c in cases}
    y = np.arange(len(cases))
    fig, axs = plt.subplots(1, 5, figsize=(24, 0.55 * len(cases) + 2.2), sharey=True)
    axs[0].barh(y + 0.2, [S[c]['dr'] for c in cases], 0.4, color='#9aa5b1', label='no fine-tune')
    axs[0].barh(y - 0.2, [S[c].get('dr2', np.nan) for c in cases], 0.4, color='#2f6f9f', label='after F2 fine-tune')
    axs[0].axvline(70.7, color='g', ls=':', label='uncompressed 70.7 %')
    axs[0].legend(fontsize=8); axs[0].set_title('detection rate %')
    for a, key, t in zip(axs[1:], ('mse', 'delay', 'jumps', 'sd'),
                         ('test MSE', 'median delay s (F2)', 'validation jumps (count)', 'sd of val loss (last 15 ep)')):
        a.barh(y, [S[c].get(key, np.nan) for c in cases], color=[col[c] for c in cases])
        a.set_title(t)
    axs[0].set_yticks(y, [label(c) for c in cases], fontsize=9)
    axs[0].invert_yaxis()
    for a in axs:
        a.grid(axis='x', alpha=0.3)
    fig.suptitle(f'λ = {lam:g}: every case side by side (seed 0)')
    fig.tight_layout(); fig.savefig(OUT / f'X2_summary_lam{lam:g}.png', dpi=120); plt.close(fig)
    lines += [f'## λ = {lam:g}', '', '| case | MSE | DR no FT % | DR F2 % | delay F2 s | FAR F2 % | jumps | sd val loss | val J1 | val J0 |',
              '|' + '---|' * 10]
    f = lambda d, k, p=1: f'{d[k]:.{p}f}' if k in d and not np.isnan(d[k]) else '–'
    for c in cases:
        d = S[c]
        lines.append(f'| {label(c)} | {d["mse"]:.3f} | {d["dr"]:.1f} | {f(d, "dr2")} | {f(d, "delay")} | {f(d, "far")} | '
                     f'{d["jumps"]} | {d["sd"]:.2f} | {d["j1"]:.2f} | {d["j0"]:.2f} |')
    lines.append('')
(R / 'FIXES_20261215.md').write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))
