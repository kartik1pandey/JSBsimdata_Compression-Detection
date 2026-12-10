"""After srv2 + srv3 (2026-11-26): calibrate every store (Algorithms 1-4, alpha 0.05), one summary table and one
set of figures per experiment group, live loss plots. Reads only; writes results/SUMMARY_20261126.md and
docs/figs/srv/*.png.   QCD_DATA=~/qcd/data/qcd_pure ~/qcd/venv/bin/python srv_post.py"""
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

H = Path.home() / 'qcd'
CODE = H / 'code_sup'
PY = sys.executable
OUT = CODE / 'docs' / 'figs' / 'srv'
OUT.mkdir(parents=True, exist_ok=True)
STORES = ['ckpt_regbm', 'ckpt_ftregbm', 'ckpt_j0bm', 'ckpt_ftj0bm', 'ckpt_j0ln', 'ckpt_ftj0ln', 'ckpt_ftstable',
          'ckpt_ftvar', 'ckpt_stable', 'ckpt_mog', 'ckpt_j0grid']
CAL = {}
for st in STORES:
    if (H / st).exists():
        out = CODE / 'results' / 'calib' / f'calib_{st}.json'
        subprocess.call([PY, 'calib.py', '--stores', str(H / st), '--out', str(out)], cwd=CODE)
        if out.exists():
            CAL.update(json.loads(out.read_text()))
RAW = CAL.get('ckpt_mog/raw_qtf_s0_hmog4r8')
# (title, training store, fine-tune store, results dir of training runs, tag regex)
GROUPS = [('Our loss + BatchNorm fix (bnmix), long schedule', 'ckpt_regbm', 'ckpt_ftregbm', 'regbm_grid'),
          ('Supervisor loss (J1 + J0 terms) + BatchNorm fix, long schedule', 'ckpt_j0bm', 'ckpt_ftj0bm', 'j0bm_grid'),
          ('Supervisor loss + LayerNorm code output, long schedule', 'ckpt_j0ln', 'ckpt_ftj0ln', 'j0ln_grid'),
          ('Earlier stable models (no fix), short schedule', 'ckpt_stable', 'ckpt_ftstable', 'stable')]


def kl(tag):
    m = re.search(r'_k(\d+)_lam([\d.]+)_', tag)
    return int(m.group(1)), float(m.group(2))


def row(key, mse=None):
    c = CAL.get(key)
    if c is None:
        return None
    h = c['0.05']['h']
    K = int(round(h['DR'] * 140))
    return dict(ok=c['alg1_ok'], ms=c['mean_s_val'], dr=100 * h['DR'],
                lo=100 * (beta.ppf(.025, K, 141 - K) if K else 0), hi=100 * (beta.ppf(.975, K + 1, 140 - K) if K < 140 else 1),
                med=h['med'], far=100 * h['FAR_test'], flo=100 * h['FAR_test_lo'], fhi=100 * h['FAR_test_hi'], mse=mse)


md = ['# Results 2026-11-26 (server, seed 0, spec score s = log q1 - log q0, alpha = 0.05)', '',
      'Alg. 1 = mean s on validation normal flights < 0. DR = detection rate on 140 test change flights, 95 % '
      'Clopper-Pearson. med = median delay (s). FAR = test false-alarm rate on 140 held-out normals. '
      'ft = q fine-tune with encoder + decoder frozen (last / best epoch).', '']
if RAW:
    r = row('ckpt_mog/raw_qtf_s0_hmog4r8')
    md += [f"Uncompressed (297 features): Alg. 1 {'pass' if r['ok'] else 'fail'}, DR {r['dr']:.1f} %, "
           f"med {r['med']:.1f} s, FAR {r['far']:.1f} %", '']
FIG = {}
for title, st, ftst, rdir in GROUPS:
    md += [f'## {title}', '', '| d | λ | MSE | train: Alg. 1 (mean s) | DR % [CI] | med s | FAR % | ft last: Alg. 1 | '
           'DR % [CI] | med s | FAR % | ft best: Alg. 1 | DR % | med s | FAR % |', '|' + '---|' * 15]
    keys = sorted([k for k in CAL if k.startswith(st + '/')], key=lambda k: kl(k))
    pts = []
    for key in keys:
        tag = key.split('/', 1)[1]
        rj = CODE / 'results' / rdir / f'{tag}.json'
        mse = json.loads(rj.read_text())['D_test_normal'] if rj.exists() else None
        k, lam = kl(tag)
        r0 = row(key, mse)
        rl = row(f'{ftst}/{tag}_ft_b1_m0.5_e10_last')
        rb = row(f'{ftst}/{tag}_ft_b1_m0.5_e10')

        def f(r, full=True):
            if r is None:
                return '– | – | – | –' if full else '– | – | – | –'
            return (f"{'pass' if r['ok'] else 'fail'} ({r['ms']:+.2f}) | {r['dr']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}] | "
                    f"{r['med'] if r['med'] is None else round(r['med'], 1)} | {r['far']:.1f}")
        md.append(f"| {k} | {lam:g} | {'–' if mse is None else f'{mse:.3f}'} | {f(r0)} | {f(rl)} | {f(rb)} |")
        pts.append((k, lam, r0, rl))
    md.append('')
    FIG[title] = pts

# figures: per group, lambda vs MSE / DR / median delay, before (dotted) and after ft-last (solid), filled = Alg. 1 pass
COL = {8: '#2563eb', 64: '#ea580c'}
for gi, (title, pts) in enumerate(FIG.items()):
    if not pts:
        continue
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for k in (8, 64):
        for which, ls in ((2, ':'), (3, '-')):
            P = sorted([(p[1], p[which]) for p in pts if p[0] == k and p[which] is not None], key=lambda z: z[0])
            if not P:
                continue
            L = [p[0] for p in P]
            base = [p for p in pts if p[0] == k]
            msel = {p[1]: p[2]['mse'] for p in base if p[2] is not None and p[2]['mse'] is not None}
            if which == 2 and msel:
                ax[0].plot(sorted(msel), [msel[l] for l in sorted(msel)], 'o-', color=COL[k], label=f'd = {k}')
            for j, key, lo, hi in ((1, 'dr', 'lo', 'hi'), (2, 'med', None, None)):
                ys = [np.nan if p[1][key] is None else p[1][key] for p in P]
                ax[j].plot(L, ys, ls, color=COL[k], lw=2 if which == 3 else 1.2, alpha=1 if which == 3 else .6,
                           label=f"d = {k}, {'after ft' if which == 3 else 'before ft'}")
                for l, p, y in zip(L, P, ys):
                    ax[j].plot(l, y, 'o', ms=7, color=COL[k] if p[1]['ok'] else 'white', mec=COL[k], mew=1.5,
                               alpha=1 if which == 3 else .6)
                    if lo:
                        ax[j].errorbar(l, y, yerr=[[y - p[1][lo]], [p[1][hi] - y]], color=COL[k], capsize=3, lw=1,
                                       alpha=1 if which == 3 else .5)
    if RAW:
        ax[1].axhline(100 * RAW['0.05']['h']['DR'], ls='--', color='0.3', lw=1, label='uncompressed')
        ax[2].axhline(RAW['0.05']['h']['med'], ls='--', color='0.3', lw=1, label='uncompressed')
    for a, t, yl in zip(ax, ('MSE vs λ', 'Detection rate vs λ (95 % CP)', 'Median delay vs λ'), ('MSE / σ²', '%', 's')):
        a.set_title(t, fontsize=10)
        a.set_xlabel('λ')
        a.set_ylabel(yl)
        a.set_xticks([0, 0.1, 0.25, 0.5, 0.8, 1])
        a.grid(alpha=.3)
        a.legend(fontsize=7)
    fig.suptitle(title + ' — filled = passes Algorithm 1, hollow = fails', fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / f'G{gi + 1}_lambda.png', dpi=130, bbox_inches='tight')
    plt.close(fig)
for rdir in ('regbm_grid', 'j0bm_grid', 'j0ln_grid'):
    d = CODE / 'results' / rdir / 'live'
    if d.exists():
        for k in (8, 64):
            sub = OUT / f'live_{rdir}_k{k}'
            sub.mkdir(exist_ok=True)
            for f_ in d.glob(f'*_k{k}_*.jsonl'):
                (sub / f_.name).write_bytes(f_.read_bytes())
            subprocess.call([PY, 'make_live_combined.py', str(sub), str(OUT / f'L_{rdir}_k{k}.png')], cwd=CODE)
(CODE / 'results' / 'SUMMARY_20261126.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
print('\n'.join(md))
