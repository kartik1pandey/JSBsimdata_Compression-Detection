"""Result plots for one-seed runs (seed 0), k = 8 and 64, threshold from Algorithm 2 (alpha = 0.05) on val normals.
Error bars measure the uncertainty from the finite TEST set (one trained model per point, no seed spread):
  detection rate  exact 95 % Clopper-Pearson interval, K detected of the 140 test change flights
  median delay    95 % bootstrap interval (2000 resamples of the detected flights, fixed seed)
  MSE             point only (the mean over the 140 test normal flights; per-flight values are not saved)
Hollow marker = the run fails Algorithm 1 (mean score on val normals >= 0), so its threshold is not valid.
    py make_stable_figs.py stable        -> docs/figs/stable/G*.png, results/stable/TABLE.md
    py make_stable_figs.py jsym          -> docs/figs/jsym/G*.png,   results/jsym/TABLE.md"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault('QCD_DATA', r'C:\Users\karti\IISc_data\qcd_pure')
import calib as CAL  # noqa: E402

V = sys.argv[1] if len(sys.argv) > 1 else 'stable'
R, OUT = Path(f'results/{V}'), Path(f'docs/figs/{V}')
LLR = {'stable': Path(r'C:\Users\karti\IISc_data\qcd_spec_ckpt_stable'),
       'jsym': Path(r'C:\Users\karti\IISc_data\qcd_spec_ckpt_jsym'),
       'centered': Path(r'C:\Users\karti\IISc_data\qcd_spec_ckpt_centered')}
CEN = V == 'centered'                          # fix B: standardised score (calib_centered.py), stable models
OUT.mkdir(parents=True, exist_ok=True)
R.mkdir(parents=True, exist_ok=True)
C = json.loads(Path('results/calib/calib_centered.json' if CEN else 'results/calib/calib.json').read_text())
LABEL = {'stable': 'spec score s = log q1 - log q0', 'jsym': 'symmetric J, spec score',
         'centered': "standardised score s' = (s - mu0)/sd0 - 0.5"}[V]
NU = np.load(CAL.DATA / 'test_change_meta.npz')['change_point'].astype(int)
LAMS, KS = (0, 0.1, 0.25, 0.5, 0.8, 1), (8, 64)
COL = {8: '#2563eb', 64: '#dc2626'}
A = '0.05'


def tag(k, lam):
    if CEN:
        return 'centered', f'cae_etf_qtf_k{k}_lam{lam:g}_s0_hmog4r8_obn' + ('_jc5' if lam else '') + '_st'
    if lam == 0:                                 # lambda = 0: T is off, identical recipe -> the stable run
        return 'stable', f'cae_etf_qtf_k{k}_lam0_s0_hmog4r8_obn_st'
    return V, f'cae_etf_qtf_k{k}_lam{lam:g}_s0_hmog4r8_obn_jc5_st' + ('_js' if V == 'jsym' else '')


def cell(k, lam):
    v, t = tag(k, lam)
    js = Path(f"results/{'stable' if v == 'centered' else v}/{t}.json")
    key = f'ckpt_{v}/{t}'
    if not js.exists() or key not in C:
        return None
    c = C[key]
    h = c[A]['h']
    z = np.load(LLR[v] / f'{t}_llr.npz')
    stop = CAL.first_alarm(z['test_change'], h['h'])
    det = (stop >= 0) & (stop >= NU)
    d = (stop[det] - NU[det]) / CAL.HZ
    K, N = int(det.sum()), len(det)
    lo, hi, _ = CAL.cp(K, N)
    rng = np.random.default_rng(0)
    bs = [np.median(rng.choice(d, len(d))) for _ in range(2000)] if len(d) > 1 else [np.nan]
    assert abs(K / N - h['DR']) < 1e-12                       # same detections as calib.json
    return dict(mse=json.loads(js.read_text())['D_test_normal'], dr=100 * K / N, dr_lo=100 * lo, dr_hi=100 * hi,
                med=float(np.median(d)) if len(d) else np.nan, med_lo=float(np.percentile(bs, 2.5)),
                med_hi=float(np.percentile(bs, 97.5)), far=100 * h['FAR_test'], far_lo=100 * h['FAR_test_lo'],
                far_hi=100 * h['FAR_test_hi'], ok=c['alg1_ok'], ms=c['mean_s_val'], K=K, N=N)


CELLS = {(k, lam): cell(k, lam) for k in KS for lam in LAMS}
CELLS = {kl: v for kl, v in CELLS.items() if v}
RAWK = 'ckpt_centered/raw_qtf_s0_hmog4r8' if CEN else 'ckpt_mog/raw_qtf_s0_hmog4r8'
RAW = C[RAWK][A]['h']


def err(c, key):
    return [[c[key] - c[key + '_lo']], [c[key + '_hi'] - c[key]]]


def pts(k):
    return [(lam, CELLS[(k, lam)]) for lam in LAMS if (k, lam) in CELLS]


def lam_plots():
    spec = [('mse', 'test reconstruction MSE (normalised)', 'G1_lambda_vs_mse'),
            ('dr', 'detection rate (%)', 'G2_lambda_vs_detection'),
            ('med', 'median detection delay (s)', 'G3_lambda_vs_delay')]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (key, yl, _) in zip(axs, spec):
        for k in KS:
            p = pts(k)
            ax.plot([l for l, _ in p], [c[key] for _, c in p], '-', color=COL[k], lw=2, label=f'd = {k}')
            for lam, c in p:
                ax.errorbar(lam, c[key], yerr=None if key == 'mse' else err(c, key), fmt='o', color=COL[k], ms=7,
                            capsize=3, mfc=COL[k] if c['ok'] else 'white', mew=1.6)
        if key == 'dr':
            ax.axhline(100 * RAW['DR'], ls='--', color='0.4', lw=1.2, label=f'uncompressed: {100 * RAW["DR"]:.0f} %')
        if key == 'med':
            ax.axhline(RAW['med'], ls='--', color='0.4', lw=1.2, label=f'uncompressed: {RAW["med"]:.0f} s')
        ax.set_xlabel('λ')
        ax.set_ylabel(yl)
        ax.set_xticks(LAMS)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    axs[0].set_title('λ vs MSE')
    axs[1].set_title('λ vs detection rate (95 % CP interval)')
    axs[2].set_title('λ vs median delay (95 % bootstrap)')
    fig.suptitle(f'Transformer + MoG, seed 0, α = 0.05, {LABEL}   (hollow = fails Algorithm 1)', y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / 'G123_lambda.png', dpi=140, bbox_inches='tight')
    plt.close(fig)


def mse_plots():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (key, yl, t) in zip(axs, [('dr', 'detection rate (%)', 'Detection rate vs MSE'),
                                       ('med', 'median detection delay (s)', 'Detection delay vs MSE')]):
        for k in KS:
            p = sorted(pts(k), key=lambda q: q[1]['mse'])
            ax.plot([c['mse'] for _, c in p], [c[key] for _, c in p], '-', color=COL[k], lw=2, label=f'd = {k}')
            for lam, c in p:
                ax.errorbar(c['mse'], c[key], yerr=err(c, key), fmt='o', color=COL[k], ms=7, capsize=3,
                            mfc=COL[k] if c['ok'] else 'white', mew=1.6)
                ax.annotate(f'λ {lam:g}', (c['mse'], c[key]), textcoords='offset points', xytext=(6, 4),
                            fontsize=7.5, color=COL[k])
        ax.axhline(100 * RAW['DR'] if key == 'dr' else RAW['med'], ls='--', color='0.4', lw=1.2,
                   label='uncompressed (297)')
        ax.set_xlabel('test reconstruction MSE (normalised)')
        ax.set_ylabel(yl)
        ax.set_title(t)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.suptitle(f'Transformer + MoG, seed 0, {LABEL}   (hollow = fails Algorithm 1)', y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / 'G45_mse_tradeoff.png', dpi=140, bbox_inches='tight')
    plt.close(fig)


def table():
    L = ['| model | d | λ | MSE | detected % [95 % CI] | median delay s [95 % CI] | test FAR % [95 % CI] | '
         'mean score val normal | Alg. 1 |', '|' + '---|' * 9]
    L.append(f"| uncompressed MoG | 297 | - | - | {100 * RAW['DR']:.1f} | {RAW['med']:.1f} | "
             f"{100 * RAW['FAR_test']:.1f} | {C[RAWK]['mean_s_val']:+.3f} | "
             f"{'pass' if C[RAWK]['alg1_ok'] else 'FAIL'} |")
    for (k, lam), c in sorted(CELLS.items()):
        L.append(f"| transformer + MoG ({V}) | {k} | {lam:g} | {c['mse']:.3f} | {c['dr']:.1f} "
                 f"[{c['dr_lo']:.1f}, {c['dr_hi']:.1f}] | {c['med']:.1f} [{c['med_lo']:.1f}, {c['med_hi']:.1f}] | "
                 f"{c['far']:.1f} [{c['far_lo']:.1f}, {c['far_hi']:.1f}] | {c['ms']:+.3f} | "
                 f"{'pass' if c['ok'] else 'FAIL'} |")
    (R / 'TABLE.md').write_text('\n'.join(L) + '\n', encoding='utf8')
    print('\n'.join(L))


if __name__ == '__main__':
    lam_plots()
    mse_plots()
    table()
