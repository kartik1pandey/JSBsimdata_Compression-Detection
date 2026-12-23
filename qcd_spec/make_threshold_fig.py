"""CUSUM threshold h vs lambda (3-seed settled sweep): before the q fine-tune (after S3) and after F2.
h = M_(r) of the 140 validation normal flights' CUSUM peaks (alpha = 0.05), read from the run JSONs.

    python make_threshold_fig.py <results dir> <out dir>      -> D4_threshold_vs_lambda.png + .csv
"""
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
FTS = '_ft2_b1_m0.5_e20_kvaldr_p1w200'
pat = re.compile(r'_k8_lam([\d.]+)_s(\d)_hmog4r8_obn_jc5_st_j0_bm_do0\.1_wd0\.01_sep2(?P<cfg>.*?)(?P<ft>_ft2.*)?$')
SUF = {'10q': ['_in10_pl15c0m200', '_in10_pl15c0m400', '_in10_e260'],
       'base': ['_pl15c0m200', '_pl15c0m400', '_e260']}
NAME, COL, MK = {'10q': '10q', 'base': 'baseline'}, {'10q': '#1f5c99', 'base': '#e07b39'}, {'10q': 's', 'base': 'o'}

runs = {}
for kind, d in (('pre', 'settled'), ('F2', 'ft2_settled')):
    for f in sorted(glob.glob(str(R / d / '*.json')), key=lambda x: ('m400' in x, x)):   # m400 rerun overrides m200
        m = pat.search(Path(f).stem)
        if not m or (kind == 'F2') != bool(m['ft']) or (m['ft'] and m['ft'] != FTS):
            continue
        meth = next((k for k, s in SUF.items() if m['cfg'] in s), None)
        if meth:
            runs.setdefault((meth, float(m[1]), int(m[2])), {})[kind] = json.loads(Path(f).read_text())['h']
runs = {k: v for k, v in runs.items() if 'pre' in v and 'F2' in v}

plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.3})
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
rows = ['method,lambda,n,h_before_mean,h_before_sd,h_F2_mean,h_F2_sd']
for ax, kind, title in zip(axs, ('pre', 'F2'), ('before q fine-tune', 'after F2 fine-tune')):
    for meth in ('base', '10q'):
        L = sorted({l for (m, l, _) in runs if m == meth})
        v = [[runs[k][kind] for k in runs if k[0] == meth and k[1] == l] for l in L]
        mu, sd = np.array([np.mean(x) for x in v]), np.array([np.std(x) for x in v])
        ax.plot(L, mu, marker=MK[meth], color=COL[meth], lw=2, label=NAME[meth])
        for l, x in zip(L, v):                                   # single seeds (sd > mean at some lambdas)
            ax.scatter([l] * len(x), x, color=COL[meth], alpha=0.3, s=18, lw=0)
        if kind == 'pre':
            for l, x in zip(L, v):
                y = [runs[k]['F2'] for k in runs if k[0] == meth and k[1] == l]
                rows.append(f'{NAME[meth]},{l:g},{len(x)},{np.mean(x):.2f},{np.std(x):.2f},{np.mean(y):.2f},{np.std(y):.2f}')
    ax.set_yscale('log')
    ax.set_title(title)
    ax.set_xlabel('λ')
axs[0].set_ylabel('CUSUM threshold h (log scale)')
fig.suptitle('CUSUM threshold h vs λ (set on 140 validation normal flights, α = 0.05; line = mean of 3 seeds, dots = single seeds)',
             fontsize=12)
h, lb = axs[0].get_legend_handles_labels()
fig.legend(h, lb, loc='lower center', ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / 'D4_threshold_vs_lambda.png', dpi=200)
(OUT / 'D4_threshold_vs_lambda.csv').write_text('\n'.join(rows) + '\n')
print('\n'.join(rows))
