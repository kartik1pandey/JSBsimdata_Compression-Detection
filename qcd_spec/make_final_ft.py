"""Final graphs (2026-11-23): regularised grid, before and after the q fine-tune, spec score, alpha = 0.05.
Reads only results/calib/calib_{reggrid,ftgrid}.json, results/{reg_grid,ft_grid}/*.json and the LLR stores.
    py make_final_ft.py [last|best]    ->  docs/figs/final_ft/F_lambda.png, F_tradeoff.png, results/FINAL_FT_TABLE.md
Error bars: detection rate = exact 95 % Clopper-Pearson (K of 140); median delay = 95 % bootstrap (2000 resamples of
the detected flights, rng seed 0); MSE = mean over the 140 test normal flights (no bar). One model per point."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

import calib as CB

KEEP = sys.argv[1] if len(sys.argv) > 1 else 'last'
LAMS, KS = (0, 0.1, 0.25, 0.5, 0.8, 1), (8, 64)
CR = json.loads(Path('results/calib/calib_reggrid.json').read_text())
CF = json.loads(Path('results/calib/calib_ftgrid.json').read_text())
CU = json.loads(Path('results/calib/calib.json').read_text())['ckpt_mog/raw_qtf_s0_hmog4r8']
STORE = {'reg': Path(r'C:\Users\karti\IISc_data\qcd_spec_ckpt_reggrid'),
         'ft': Path(r'C:\Users\karti\IISc_data\qcd_spec_ckpt_ftgrid')}
NU = np.load(CB.DATA / 'test_change_meta.npz')['change_point'].astype(int)
COL = {8: '#2563eb', 64: '#ea580c'}
OUT = Path('docs/figs/final_ft')
OUT.mkdir(parents=True, exist_ok=True)


def tag(k, lam):
    return f'cae_etf_qtf_k{k}_lam{lam:g}_s0_hmog4r8_obn' + ('_jc5' if lam > 0 else '') + '_st_do0.1_wd0.01_sep2'


def cell(k, lam, which):
    t = tag(k, lam)
    ft = t + '_ft_b1_m0.5_e10' + ('_last' if KEEP == 'last' else '')
    name, C, res = (t, CR, f'results/reg_grid/{t}.json') if which == 'reg' else (ft, CF, f'results/ft_grid/{ft}.json')
    key = f"{STORE[which].name}/{name}"
    if key not in C or not Path(res).exists():
        return None
    c, h = C[key], C[key]['0.05']['h']
    K = int(round(h['DR'] * 140))
    z = np.load(STORE[which] / f'{name}_llr.npz')
    stop = CB.first_alarm(z['test_change'], h['h'])
    det = (stop >= 0) & (stop >= NU)
    d = (stop[det] - NU[det]) / CB.HZ
    rng = np.random.default_rng(0)
    bs = [np.median(rng.choice(d, len(d))) for _ in range(2000)] if len(d) > 1 else [np.nan]
    return dict(ok=c['alg1_ok'], ms=c['mean_s_val'], mse=json.loads(Path(res).read_text())['D_test_normal'],
                dr=100 * h['DR'], dr_lo=100 * (beta.ppf(.025, K, 141 - K) if K else 0),
                dr_hi=100 * (beta.ppf(.975, K + 1, 140 - K) if K < 140 else 1), med=h['med'],
                med_lo=float(np.percentile(bs, 2.5)), med_hi=float(np.percentile(bs, 97.5)),
                far=100 * h['FAR_test'], far_lo=100 * h['FAR_test_lo'], far_hi=100 * h['FAR_test_hi'])


CELLS = {(k, l, w): cell(k, l, w) for k in KS for l in LAMS for w in ('reg', 'ft')}


def series(k, w, key):
    pts = [(l, CELLS[(k, l, w)]) for l in LAMS if CELLS[(k, l, w)] is not None]
    return [p[0] for p in pts], [p[1] for p in pts]


def draw(ax, k, w, ykey, lo=None, hi=None, x='lam'):
    ls, cs = series(k, w, ykey)
    if not cs:
        return
    xs = ls if x == 'lam' else [c['mse'] for c in cs]
    ys = [c[ykey] if c[ykey] is not None else np.nan for c in cs]
    ax.plot(xs, ys, '-' if w == 'ft' else ':', color=COL[k], lw=2 if w == 'ft' else 1.2, alpha=1 if w == 'ft' else .6,
            label=f'd = {k}, ' + ('after q fine-tune' if w == 'ft' else 'before fine-tune'))
    for xi, yi, c in zip(xs, ys, cs):
        if lo:
            ax.errorbar(xi, yi, yerr=[[yi - c[lo]], [c[hi] - yi]], color=COL[k], capsize=3, lw=1,
                        alpha=1 if w == 'ft' else .5)
        ax.plot(xi, yi, 'o', ms=7, color=COL[k] if c['ok'] else 'white', mec=COL[k], mew=1.5,
                alpha=1 if w == 'ft' else .6)
    if x == 'mse' and w == 'ft':
        for xi, yi, l in zip(xs, ys, ls):
            ax.annotate(f'λ={l:g}', (xi, yi), textcoords='offset points', xytext=(5, 5), fontsize=7.5, color=COL[k])


fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for k in KS:
    for w in ('reg', 'ft'):
        draw(ax[0], k, w, 'mse')
        draw(ax[1], k, w, 'dr', 'dr_lo', 'dr_hi')
        draw(ax[2], k, w, 'med', 'med_lo', 'med_hi')
ax[1].axhline(100 * CU['0.05']['h']['DR'], ls='--', color='0.3', lw=1, label='uncompressed (297 features)')
ax[2].axhline(CU['0.05']['h']['med'], ls='--', color='0.3', lw=1, label='uncompressed (297 features)')
for a, t, yl in zip(ax, ('Reconstruction error (MSE) vs λ', 'Detection rate vs λ (95 % CP)',
                         'Median detection delay vs λ (95 % bootstrap)'), ('MSE / σ²', '%', 's')):
    a.set_title(t, fontsize=10.5)
    a.set_xlabel('λ')
    a.set_xticks(LAMS)
    a.set_xlim(-0.05, 1.05)
    a.set_ylabel(yl)
    a.grid(alpha=.3)
ax[1].legend(fontsize=7.5, loc='best')
fig.suptitle(f'Transformer + MoG, regularised, seed 0, spec score s = log q1 − log q0, α = 0.05 '
             f'(fine-tune: encoder + decoder frozen, {KEEP} epoch). Filled = passes Algorithm 1, hollow = fails',
             fontsize=10.5)
fig.tight_layout()
fig.savefig(OUT / f'F_lambda_{KEEP}.png', dpi=140, bbox_inches='tight')

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for k in KS:
    draw(ax[0], k, 'ft', 'dr', 'dr_lo', 'dr_hi', x='mse')
    draw(ax[1], k, 'ft', 'med', 'med_lo', 'med_hi', x='mse')
ax[0].axhline(100 * CU['0.05']['h']['DR'], ls='--', color='0.3', lw=1, label='uncompressed')
ax[1].axhline(CU['0.05']['h']['med'], ls='--', color='0.3', lw=1, label='uncompressed')
for a, t, yl in zip(ax, ('Detection rate vs MSE', 'Median delay vs MSE'), ('%', 's')):
    a.set_title(t + ' (after q fine-tune)', fontsize=10.5)
    a.set_xlabel('test MSE / σ²')
    a.set_ylabel(yl)
    a.grid(alpha=.3)
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / f'F_tradeoff_{KEEP}.png', dpi=140, bbox_inches='tight')

rows = ['| d | λ | MSE | before: Alg. 1 | before: DR % | before: med s | after: Alg. 1 (mean s) | after: DR % [CI] | '
        'after: med s [CI] | after: test FAR % [CI] |', '|' + '---|' * 10]
for k in KS:
    for l in LAMS:
        r, f = CELLS[(k, l, 'reg')], CELLS[(k, l, 'ft')]
        if r is None:
            continue
        fs = (f"{'pass' if f['ok'] else 'fail'} ({f['ms']:+.2f}) | {f['dr']:.1f} [{f['dr_lo']:.1f}, {f['dr_hi']:.1f}] | "
              f"{f['med']:.1f} [{f['med_lo']:.1f}, {f['med_hi']:.1f}] | {f['far']:.1f} [{f['far_lo']:.1f}, "
              f"{f['far_hi']:.1f}]") if f else '– | – | – | –'
        rows.append(f"| {k} | {l:g} | {r['mse']:.3f} | {'pass' if r['ok'] else 'fail'} ({r['ms']:+.2f}) | "
                    f"{r['dr']:.1f} | {r['med']:.1f} | {fs} |")
u = CU['0.05']['h']
rows.append(f"| 297 (uncompressed) | – | – | pass ({CU['mean_s_val']:+.2f}) | {100 * u['DR']:.1f} | {u['med']:.1f} | | | | |")
Path(f'results/FINAL_FT_TABLE_{KEEP}.md').write_text('\n'.join(rows) + '\n')
print('\n'.join(rows))
