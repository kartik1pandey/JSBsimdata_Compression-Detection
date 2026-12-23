"""Slide figures for the 21 Dec project update (results only read from the saved run JSONs; nothing is re-computed
except means / sds over seeds).

    python make_deck_figs.py <results dir> <out dir>

D1_trend_sweep.png    seed 0, trend stop rule (RunPod): lambda vs MSE / DR / delay / FAR, 10q vs baseline (after F2)
D2_loss_curves.png    seed 0, trend stop rule: S2 train + val combined loss per lambda, 10q vs baseline
D3_seed_sweep.png     up to 3 seeds, plateau stop rule (IISc server, 18 Dec): DR / delay / MSE vs lambda, mean +- sd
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
UNC = dict(dr=70.7, delay=39.5, far=2.9)                  # uncompressed reference (raw x, same detector)
C10, CB, CU = '#1f5c99', '#e07b39', '#7f7f7f'
NAME = {'10q': '10q', 'base': 'baseline'}
COL = {'10q': C10, 'base': CB}
MK = {'10q': 's', 'base': 'o'}
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.3})


def load(res_dirs, ft_dirs, suf):
    runs = {}
    for kind, dirs in (('tr', res_dirs), ('F2', ft_dirs)):
        for d in dirs:
            for f in sorted(glob.glob(str(R / d / '*.json')), key=lambda x: ('m400' in x, x)):
                m = pat.search(Path(f).stem)
                if not m or (kind == 'F2') != bool(m['ft']) or (m['ft'] and m['ft'] != FTS):
                    continue
                meth = next((k for k, s in suf.items() if m['cfg'] in s), None)
                if meth:
                    runs.setdefault((meth, float(m[1]), int(m[2])), {})[kind] = json.loads(Path(f).read_text())
    out = {}
    for k, v in runs.items():
        if 'tr' not in v or 'F2' not in v:
            continue
        tr, f = v['tr'], v['F2']
        s2 = [r for r in tr['log'] if r.get('stage') == 's2']
        out[k] = dict(mse=tr['D_test_normal'], dr=100 * f['detect']['DR'], delay=f['detect']['ADD_median_s'],
                      far=100 * f['FA_test_normal'], tl=[r['loss'] for r in s2], vl=[r['val_loss'] for r in s2],
                      best=next((x['epoch'] for x in tr['log'] if x.get('stage') == 's2_best'), None))
    return out


def ser(M, meth, key):
    L = sorted({l for (m, l, _) in M if m == meth})
    v = [[M[k][key] for k in M if k[0] == meth and k[1] == l] for l in L]
    return np.array(L), np.array([np.mean(x) for x in v]), np.array([np.std(x) for x in v]), [len(x) for x in v]


# ---------------- D1: trend rule, seed 0 ----------------
lam_dirs = [p.name for p in sorted((R / 'runpod').glob('lam*'))]
T = load([f'runpod/{d}/res' for d in lam_dirs], [f'runpod/{d}/ft' for d in lam_dirs],
         {'10q': ['_in10_tm150m400'], 'base': ['_tm150m400']})
print('trend runs:', sorted(T))
fig, axs = plt.subplots(1, 4, figsize=(17, 4.6))
for a, (k, t, ref) in zip(axs, [('mse', 'reconstruction MSE (normalised)', None), ('dr', 'detection rate %', 'dr'),
                                 ('delay', 'median detection delay (s)', 'delay'), ('far', 'false-alarm rate %', 'far')]):
    for meth in ('base', '10q'):
        L, mu, _, _ = ser(T, meth, k)
        a.plot(L, mu, '-' + MK[meth], color=COL[meth], lw=2.2, ms=7, label=NAME[meth])
    a.set_title(t)
    a.set_xlabel('λ')
    a.set_xticks([0.1, 0.25, 0.5, 0.8, 1.0])
h1, l1 = axs[1].get_legend_handles_labels()
fig.legend(h1, l1, loc='lower center', ncol=4, frameon=False, fontsize=12)
fig.suptitle('Test set', fontsize=14)
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
fig.savefig(OUT / 'D1_trend_sweep.png', dpi=200)
plt.close(fig)

# ---------------- D2: loss curves ----------------
cm = plt.get_cmap('viridis')
fig, axs = plt.subplots(2, 2, figsize=(15, 6.6), sharex='col')
for j, meth in enumerate(('base', '10q')):
    for i, (key, nm) in enumerate((('tl', 'train'), ('vl', 'validation'))):
        a = axs[i, j]
        for (m, l, s), v in sorted(T.items()):
            if m != meth:
                continue
            a.plot(v[key], color=cm(l * 0.92), lw=1.3, label=f'λ = {l:g}')
            if v['best'] is not None and v['best'] < len(v[key]):
                a.plot(v['best'], v[key][v['best']], '*', color=cm(l * 0.92), ms=13, mec='k', mew=0.6)
        lo = min(min(v[key]) for (m, _, _), v in T.items() if m == meth)
        a.set_ylim(lo - 0.3, 1.0 if key == 'tl' else 3.5)
        a.set_title(f'{NAME[meth]}: {nm} loss', color=COL[meth])
        if i == 1:
            a.set_xlabel('stage-2 epoch')
    axs[0, j].legend(fontsize=10, ncol=3, loc='upper right')
fig.tight_layout()
fig.savefig(OUT / 'D2_loss_curves.png', dpi=200)
plt.close(fig)

# ---------------- D3: seed sweep (plateau rule, server) ----------------
S = load(['settled'], ['ft2_settled'], {'10q': ['_in10_pl15c0m200', '_in10_pl15c0m400', '_in10_e260'],
                                       'base': ['_pl15c0m200', '_pl15c0m400', '_e260']})
print('seed-sweep runs:', len(S))
fig, axs = plt.subplots(1, 4, figsize=(17, 4.6))
for a, (k, t, ref) in zip(axs, [('mse', 'reconstruction MSE (normalised)', None), ('dr', 'detection rate %', 'dr'),
                                 ('delay', 'median detection delay (s)', 'delay'), ('far', 'false-alarm rate %', 'far')]):
    for meth in ('base', '10q'):
        L, mu, sd, n = ser(S, meth, k)
        lab = NAME[meth]
        a.plot(L, mu, '-' + MK[meth], color=COL[meth], lw=2.2, ms=6, label=lab)
        if meth == '10q':
            a.fill_between(L, mu - sd, mu + sd, color=COL[meth], alpha=0.15)
    a.set_title(t)
    a.set_xlabel('λ')
h1, l1 = axs[1].get_legend_handles_labels()
fig.legend(h1, l1, loc='lower center', ncol=4, frameon=False, fontsize=11)
fig.suptitle('Test set', fontsize=14)
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
fig.savefig(OUT / 'D3_seed_sweep.png', dpi=200)
plt.close(fig)
print('written to', OUT)
