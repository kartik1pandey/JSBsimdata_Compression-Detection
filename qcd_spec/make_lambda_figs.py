"""λ study: baseline (3 q steps) vs 10 q steps, plus every other model as points (2026-12-16).
Reads results/{j0bm_grid, alpha, fixes} + ft2_* (F2 = finetune_q2 --keep valdr --peak 1 --win 200).
Baseline: seeds 0-2 (mean ± sd); 10 q steps and other fixes: seed 0. Uncompressed (297 features, seed 0, from
SEEDS_20261209.md): DR 70.7 %, median delay 39.5 s, FAR 2.9 %, MSE 0 by definition.
Writes figures/lambda/L1_metrics_vs_lambda.png, L2_mse_vs_delay.png, L3_loss_per_lambda.png,
L4_terms_vs_lambda.png and results/LAMBDA_20261216.md.   py make_lambda_figs.py"""
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R, OUT = ROOT / 'results', ROOT / 'figures' / 'lambda'
OUT.mkdir(parents=True, exist_ok=True)
pat = re.compile(r'_k8_lam([\d.]+)_s(\d)_hmog4r8_obn_jc5_st_j0_bm_do0\.1_wd0\.01_sep2(?P<cfg>(?:_(?!ft2)[^_]+)*)'
                 r'(?P<ft>_ft2.*)?$')
UNC = dict(dr=70.7, delay=39.5, far=2.9, mse=0.0)
RUNS = {}
for folder in ('j0bm_grid', 'alpha', 'fixes', 'ft2_j0bm', 'ft2_alpha', 'ft2_fixes'):
    for f in glob.glob(str(R / folder / '*.json')):
        m = pat.search(Path(f).stem)
        if not m or (m['ft'] and not m['ft'].endswith('_kvaldr_p1w200')):
            continue
        RUNS.setdefault((float(m[1]), int(m[2]), m['cfg'] or ''), {})['F2' if m['ft'] else 'tr'] = \
            json.loads(Path(f).read_text())
RUNS = {k: v for k, v in RUNS.items() if 'tr' in v}


def s2(m):
    return [r for r in m['log'] if r.get('stage') == 's2']


def met(v):
    tr = v['tr']; r = s2(tr)
    d = dict(mse=tr['D_test_normal'], dr=100 * tr['detect']['DR'], delay=tr['detect']['ADD_median_s'],
             far=100 * tr['FA_test_normal'],
             j1=np.mean([x['val_J'] for x in r[-5:]]), j0=np.mean([x['val_J0'] for x in r[-5:]]),
             vloss=np.mean([x['val_loss'] for x in r[-5:]]), tloss=np.mean([x['loss'] for x in r[-5:]]),
             D=np.mean([x['D'] for x in r[-5:]]), T=np.mean([x['T'] for x in r[-5:]]),
             H=np.mean([x['H'] for x in r[-5:]]),
             jumps=int(sum((x['val_J'] <= 0) or (x['val_J0'] <= 0) for x in r)))
    if 'F2' in v:
        f = v['F2']
        d.update(dr2=100 * f['detect']['DR'], delay2=f['detect']['ADD_median_s'], far2=100 * f['FA_test_normal'])
    return d


M = {k: met(v) for k, v in RUNS.items()}
LB = sorted({l for (l, s, c) in M if c == ''})
LQ = sorted({l for (l, s, c) in M if c == '_in10' and s == 0})
BC, QC = '#000000', '#d62728'


def agg(lam, key):
    v = [M[(lam, s, '')][key] for s in range(3) if (lam, s, '') in M and M[(lam, s, '')].get(key) is not None]
    return (np.mean(v), np.std(v)) if v else (np.nan, np.nan)


# ---------------- L1: metrics vs λ ----------------
PANELS = [('dr', 'detection % (no fine-tune)', 'dr'), ('dr2', 'detection % (after F2)', 'dr'),
          ('delay2', 'median delay s (after F2)', 'delay'), ('far2', 'false alarms % normal (after F2)', 'far'),
          ('mse', 'reconstruction MSE (normal test)', None), ('jumps', 'jumps in 30 S2 epochs', None),
          ('j1', 'val J1, fault separation (end of S2)', None), ('vloss', 'val combined loss L (end of S2)', None)]
fig, axs = plt.subplots(2, 4, figsize=(18, 8.4))
for a, (k, t, ref) in zip(axs.flat, PANELS):
    mu = np.array([agg(l, k) for l in LB])
    a.plot(LB, mu[:, 0], '-o', color=BC, lw=1.8, ms=5, label='baseline, mean of 3 seeds')
    a.fill_between(LB, mu[:, 0] - mu[:, 1], mu[:, 0] + mu[:, 1], color=BC, alpha=0.12, label='± 1 sd')
    b0 = [M[(l, 0, '')].get(k, np.nan) for l in LB]
    a.plot(LB, b0, ':', color='#777', lw=1.2, marker='.', label='baseline, seed 0')
    q = [M[(l, 0, '_in10')].get(k, np.nan) for l in LQ]
    a.plot(LQ, q, '-s', color=QC, lw=2.4, ms=8, label='10 q steps, seed 0')
    if ref:
        a.axhline(UNC[ref], color='g', ls='--', lw=1.2, label='uncompressed (297)')
    a.set_title(t, fontsize=10.5); a.set_xlabel('λ  (weight on detection term)'); a.grid(alpha=0.3)
axs[0, 0].legend(fontsize=8)
fig.suptitle(f'Effect of λ: baseline (3 q steps, λ = {", ".join(f"{l:g}" for l in LB)}) vs 10 q steps '
             f'(λ = {", ".join(f"{l:g}" for l in LQ)})', fontsize=12)
fig.tight_layout(); fig.savefig(OUT / 'L1_metrics_vs_lambda.png', dpi=130); plt.close(fig)

# ---------------- L2: reconstruction vs delay (and vs detection), every model as a point ----------------
OTHER = {'_bs16': ('batch 16', 'P'), '_eps0.1': ('eps 0.1', 'v'), '_eps0.01': ('eps 0.01', 'v'),
         '_wm15': ('λ ramp 15', 'X'), '_lrf0.0003q0.001_eps0.1': ('lr 3e-4 + eps 0.1', 'D')}


def group(cfg):
    if cfg == '':
        return 'baseline (3 q steps)', 'o', BC
    if cfg == '_in10':
        return '10 q steps', 's', QC
    if cfg.startswith('_lrf'):
        return 'different learning rates', '^', '#3182bd'
    return 'other fixes (batch, eps, ramp)', 'D', '#2ca02c'


fig, axs = plt.subplots(1, 2, figsize=(17, 7.5))
for a, (yk, yl) in zip(axs, (('delay2', 'median detection delay s (after F2)  ↓ better'),
                            ('dr2', 'detection rate % (after F2)  ↑ better'))):
    seen = set()
    for (lam, s, c), m in sorted(M.items()):
        if yk not in m or m[yk] is None:
            continue
        g, mk, co = group(c)
        a.scatter(m['mse'], m[yk], marker=mk, s=120 if c == '_in10' else 55, color=co,
                  alpha=0.95 if s == 0 else 0.35, edgecolor='k', lw=0.5, zorder=3 if c == '_in10' else 2,
                  label=g if g not in seen else None)
        seen.add(g)
        if s == 0 and c in ('', '_in10'):
            a.annotate(f'λ{lam:g}', (m['mse'], m[yk]), xytext=(4, 4), textcoords='offset points', fontsize=8,
                       color=co, weight='bold' if c == '_in10' else 'normal')
    for c, mk_c in (('', BC), ('_in10', QC)):
        pts = sorted((lam, M[(lam, 0, c)]['mse'], M[(lam, 0, c)].get(yk)) for lam in (LB if c == '' else LQ)
                     if (lam, 0, c) in M)
        a.plot([p[1] for p in pts], [p[2] for p in pts], color=mk_c, lw=1, alpha=0.5)
    a.scatter(UNC['mse'], UNC['delay' if yk == 'delay2' else 'dr'], marker='*', s=300, color='g', edgecolor='k',
              label='uncompressed (297 features)', zorder=4)
    a.set_xlabel('reconstruction MSE (normal test)  ← better'); a.set_ylabel(yl); a.grid(alpha=0.3)
    a.legend(fontsize=8.5, loc='best')
axs[0].set_title('Reconstruction vs detection delay: every trained model (faded = seeds 1, 2)', fontsize=11)
axs[1].set_title('Reconstruction vs detection rate', fontsize=11)
fig.tight_layout(); fig.savefig(OUT / 'L2_mse_vs_delay.png', dpi=130); plt.close(fig)

# ---------------- L3: loss curves per λ ----------------
LS = sorted(set(LB) | set(LQ))
cm = plt.get_cmap('viridis')
fig, axs = plt.subplots(2, 3, figsize=(18, 9), sharex=True)
for row, (c, name) in enumerate((('', 'baseline (3 q steps)'), ('_in10', '10 q steps'))):
    for col, (k, t) in enumerate((('loss', 'train combined loss L'), ('val_loss', 'val combined loss L'),
                                  ('val_J', 'val J1, fault separation'))):
        a = axs[row, col]
        for lam in LS:
            if (lam, 0, c) not in RUNS:
                continue
            r = s2(RUNS[(lam, 0, c)]['tr'])
            a.plot([x[k] for x in r], color=cm(lam), lw=1.6, label=f'λ {lam:g}')
        a.set_title(f'{name}: {t}', fontsize=10.5, color=QC if c else 'k'); a.grid(alpha=0.3)
        if k == 'val_J':
            a.axhline(0, color='k', lw=0.8)
        if row == 1:
            a.set_xlabel('stage-2 epoch')
    axs[row, 0].legend(fontsize=8, ncol=2)
sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, 1))
fig.colorbar(sm, ax=axs, shrink=0.6, label='λ')
fig.suptitle('Stage-2 loss and separation for each λ (seed 0)', fontsize=12)
fig.savefig(OUT / 'L3_loss_per_lambda.png', dpi=120, bbox_inches='tight'); plt.close(fig)

# ---------------- L4: loss terms vs λ ----------------
fig, axs = plt.subplots(1, 4, figsize=(18, 4.4))
for a, (k, t) in zip(axs, (('D', 'D reconstruction (train, end of S2)'), ('T', 'T = −log J1 − log J0 (train)'),
                           ('H', 'H density fit (train)'), ('tloss', 'combined L (train)'))):
    mu = np.array([agg(l, k) for l in LB])
    a.plot(LB, mu[:, 0], '-o', color=BC, label='baseline, mean of 3 seeds')
    a.fill_between(LB, mu[:, 0] - mu[:, 1], mu[:, 0] + mu[:, 1], color=BC, alpha=0.12)
    a.plot(LQ, [M[(l, 0, '_in10')][k] for l in LQ], '-s', color=QC, lw=2.2, ms=8, label='10 q steps, seed 0')
    a.set_title(t, fontsize=10.5); a.set_xlabel('λ'); a.grid(alpha=0.3)
axs[0].legend(fontsize=8.5)
fig.suptitle('Loss terms at the end of stage 2 vs λ (mean of last 5 epochs)', fontsize=12)
fig.tight_layout(); fig.savefig(OUT / 'L4_terms_vs_lambda.png', dpi=130); plt.close(fig)

# ---------------- table ----------------
L = ['# λ study: baseline vs 10 q steps (2026-12-16)', '',
     'd = 8. Baseline = mean ± sd over seeds 0–2; 10 q steps = seed 0. Detection, delay, FAR after F2 unless noted. '
     'Uncompressed: DR 70.7 %, delay 39.5 s, FAR 2.9 %.', '',
     '| λ | method | MSE | DR no FT % | DR F2 % | delay F2 s | FAR F2 % | jumps | val J1 | val L |', '|' + '---|' * 10]
for lam in LS:
    if lam in LB:
        f = lambda k, p=1: f"{agg(lam, k)[0]:.{p}f} ± {agg(lam, k)[1]:.{p}f}"
        L.append(f"| {lam:g} | baseline | {f('mse', 3)} | {f('dr')} | {f('dr2')} | {f('delay2')} | {f('far2')} | "
                 f"{f('jumps')} | {f('j1', 2)} | {f('vloss', 2)} |")
    if lam in LQ:
        m = M[(lam, 0, '_in10')]
        g = lambda k, p=1: f"{m[k]:.{p}f}" if m.get(k) is not None else '–'
        L.append(f"| {lam:g} | **10 q steps** | {g('mse', 3)} | {g('dr')} | {g('dr2')} | {g('delay2')} | {g('far2')} | "
                 f"{m['jumps']} | {g('j1', 2)} | {g('vloss', 2)} |")
(R / 'LAMBDA_20261216.md').write_text('\n'.join(L), encoding='utf-8')
print('\n'.join(L)); print('10q λ available:', LQ)
