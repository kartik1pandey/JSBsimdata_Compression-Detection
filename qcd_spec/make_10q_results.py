"""Full results of the '10 q steps' recipe (2026-12-16), vs baseline (3 q steps) and uncompressed.
d = 8, seed 0, lambda 0.8 and 0.25, with and without the F2 fine-tune. Reads results/{j0bm_grid, fixes, ft2_j0bm,
ft2_fixes}. Uncompressed reference (297 features, seed 0) from results/SEEDS_20261209.md: DR 70.7 %, median delay
39.5 s, FAR 2.9 %. Writes figures/key_fixes/K10_overall.png, K11_per_fault.png, results/RESULTS_10Q_20261216.md.   py make_10q_results.py"""
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R, FIG, REP = ROOT / 'results', ROOT / 'figures' / 'key_fixes', ROOT / 'reports'
pat = re.compile(r'_k8_lam([\d.]+)_s0_hmog4r8_obn_jc5_st_j0_bm_do0\.1_wd0\.01_sep2(?P<cfg>(?:_(?!ft2)[^_]+)*)(?P<ft>_ft2.*)?$')
UNC = dict(dr=70.7, delay=39.5, far=2.9)
RUNS = {}
for folder in ('j0bm_grid', 'fixes', 'ft2_j0bm', 'ft2_fixes'):
    for f in glob.glob(str(R / folder / '*.json')):
        m = pat.search(Path(f).stem)
        if not m or (m['cfg'] or '') not in ('', '_in10') or (m['ft'] and not m['ft'].endswith('_kvaldr_p1w200')):
            continue
        RUNS[(float(m[1]), m['cfg'] or '', 'F2' if m['ft'] else 'tr')] = json.loads(Path(f).read_text())
LAMS = (0.8, 0.25)
NAME = {'': 'baseline (3 q steps)', '_in10': '10 q steps'}
VAR = [(c, ft) for c in ('', '_in10') for ft in ('tr', 'F2')]
VN = {('', 'tr'): 'baseline, no FT', ('', 'F2'): 'baseline + F2', ('_in10', 'tr'): '10 q steps, no FT',
      ('_in10', 'F2'): '10 q steps + F2'}
VC = {('', 'tr'): '#bdbdbd', ('', 'F2'): '#000000', ('_in10', 'tr'): '#f4a6a6', ('_in10', 'F2'): '#d62728'}


def ci(k, n):  # 95 % Clopper-Pearson
    from scipy.stats import beta
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return 100 * lo, 100 * hi


def row(lam, c, ft):
    m = RUNS[(lam, c, ft)]; tr = RUNS[(lam, c, 'tr')]; d = m['detect']
    k = round(d['DR'] * d['n'])
    return dict(dr=100 * d['DR'], ci=ci(k, d['n']), n=d['n'], k=k, miss=100 * d['miss'], fapre=100 * d['FA_pre'],
                far=100 * m['FA_test_normal'], med=d['ADD_median_s'], mean=d['ADD_mean_s'], h=m['h'],
                r=m['calibration']['r'], N=m['calibration']['N'], valid=m['calibration']['valid'],
                mse=tr['D_test_normal'], mse_ab=tr['D_test_abnormal'], minutes=tr['train_s'] / 60,
                sep=m['test'].get('signs_ok'))


T = {(lam, c, ft): row(lam, c, ft) for lam in LAMS for c, ft in VAR if (lam, c, ft) in RUNS}
TYPES = sorted(RUNS[(0.8, '_in10', 'tr')]['detect_per_type'])

# ---------------- K10: overall ----------------
fig, axs = plt.subplots(1, 4, figsize=(17, 4.8))
x = np.arange(len(LAMS)); w = 0.2
for j, (v, lab) in enumerate(VAR):
    pass
for i, (key, ttl, ref) in enumerate((('dr', 'detection rate % (95 % CI)', 'dr'), ('med', 'median detection delay s', 'delay'),
                                     ('far', 'false alarms on normal test flights %', 'far'),
                                     ('mse', 'reconstruction MSE (normal test)', None))):
    a = axs[i]
    for j, v in enumerate(VAR):
        vals = [T[(lam, *v)][key] for lam in LAMS]
        b = a.bar(x + (j - 1.5) * w, vals, w, color=VC[v], label=VN[v], edgecolor='k', lw=0.5)
        if key == 'dr':
            err = np.array([[T[(lam, *v)]['dr'] - T[(lam, *v)]['ci'][0], T[(lam, *v)]['ci'][1] - T[(lam, *v)]['dr']]
                            for lam in LAMS]).T
            a.errorbar(x + (j - 1.5) * w, vals, yerr=err, fmt='none', ecolor='#555', capsize=2, lw=0.8)
        for xx, vv in zip(x + (j - 1.5) * w, vals):
            a.text(xx, vv, f'{vv:.1f}' if key != 'mse' else f'{vv:.3f}', ha='center', va='bottom', fontsize=7.5,
                   rotation=90 if key == 'mse' else 0)
    if ref:
        a.axhline(UNC[ref], color='g', ls=':', lw=1.5, label='uncompressed (297 features)')
    a.set_xticks(x); a.set_xticklabels([f'λ = {l}' for l in LAMS]); a.set_title(ttl, fontsize=10.5)
    a.grid(axis='y', alpha=0.3)
axs[3].set_ylim(0, 0.42); axs[0].set_ylim(0, 100); axs[0].legend(fontsize=8, loc='lower left')
fig.suptitle('10 q steps vs baseline: overall test results (d = 8, seed 0, 140 faulty + 70 normal test flights)',
             fontsize=11.5)
fig.tight_layout(); fig.savefig(FIG / 'K10_overall.png', dpi=130); plt.close(fig)

# ---------------- K11: per fault type ----------------
fig, axs = plt.subplots(2, 2, figsize=(17, 11), sharey=True)
y = np.arange(len(TYPES))[::-1]; h_ = 0.2
for i, lam in enumerate(LAMS):
    for j, (key, ttl) in enumerate((('DR', 'detection rate % per fault type (10 flights each)'),
                                    ('ADD_median_s', 'median delay s per fault type (detected flights)'))):
        a = axs[j, i]
        for k_, v in enumerate(VAR):
            pt = RUNS[(lam, *v)]['detect_per_type']
            vals = [(100 * pt[t][key] if key == 'DR' else (pt[t][key] if pt[t][key] is not None else np.nan))
                    for t in TYPES]
            a.barh(y + (1.5 - k_) * h_, vals, h_, color=VC[v], label=VN[v], edgecolor='k', lw=0.3)
        a.set_yticks(y); a.set_yticklabels([t.replace('_', ' ') for t in TYPES], fontsize=9.5)
        a.set_title(f'λ = {lam}: {ttl}', fontsize=10.5); a.grid(axis='x', alpha=0.3)
        if key == 'DR':
            a.set_xlim(0, 105)
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='upper center', ncol=4, fontsize=10, bbox_to_anchor=(0.5, 0.975))
fig.suptitle('Per fault type, test flights (one run: each bar is 10 flights, so steps of 10 %)', fontsize=11.5)
fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(FIG / 'K11_per_fault.png', dpi=120); plt.close(fig)

# ---------------- markdown ----------------
L = ['# Full results: 10 q steps per encoder step (2026-12-16)', '',
     'd = 8, seed 0, one run per setting. Test set: 140 faulty flights (14 fault types × 10) and 70 normal flights. '
     'Threshold h from Algorithms 1–4 at α = 0.05 on validation normal flights (r-th order statistic of N). '
     'Uncompressed reference (297 features, seed 0): DR 70.7 %, median delay 39.5 s, FAR 2.9 %.', '',
     '## Overall', '',
     '| λ | setting | DR % [95 % CI] | detected / n | miss % | false alarm before fault % | FAR normal % | median delay s | '
     'mean delay s | h (r of N) | MSE normal | MSE faulty | train min |', '|' + '---|' * 13]
for lam in LAMS:
    for v in VAR:
        t = T[(lam, *v)]
        L.append(f"| {lam} | {VN[v]} | {t['dr']:.1f} [{t['ci'][0]:.1f}, {t['ci'][1]:.1f}] | {t['k']}/{t['n']} | "
                 f"{t['miss']:.1f} | {t['fapre']:.1f} | {t['far']:.1f} | {t['med']:.1f} | {t['mean']:.1f} | "
                 f"{t['h']:.1f} ({t['r']} of {t['N']}) | {t['mse']:.3f} | {t['mse_ab']:.3f} | {t['minutes']:.0f} |")
for lam in LAMS:
    L += ['', f'## Per fault type, λ = {lam} (detection % / median delay s; 10 flights each)', '',
          '| fault type | ' + ' | '.join(VN[v] for v in VAR) + ' |', '|' + '---|' * 5]
    for ty in TYPES:
        cells = []
        for v in VAR:
            p = RUNS[(lam, *v)]['detect_per_type'][ty]
            md = p['ADD_median_s']
            cells.append(f"{100 * p['DR']:.0f} / {md:.1f}" if md is not None else f"{100 * p['DR']:.0f} / –")
        L.append(f"| {ty.replace('_', ' ')} | " + ' | '.join(cells) + ' |')
L += ['', 'Figures: figures/key_fixes/K10_overall.png, K11_per_fault.png (plus K1–K9 for training behaviour).']
(R / 'RESULTS_10Q_20261216.md').write_text('\n'.join(L), encoding='utf-8')
print('\n'.join(L))
