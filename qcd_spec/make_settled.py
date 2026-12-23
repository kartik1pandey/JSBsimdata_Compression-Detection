"""Settled sweep report (2026-12-16): baseline (3 q steps) vs 10 q steps, 10 lambdas, seeds 0-2, S2 trained until
the validation loss settles (spec_run --plateau 8). Every number is read from the result JSONs; nothing is typed in
except the uncompressed reference (SEEDS_20261209.md: DR 70.7 %, median delay 39.5 s, FAR 2.9 %, seed 0).
Runs on the server or laptop; works on partial results.
    python make_settled.py [results_dir] [out_dir]
    env SUF_10Q / SUF_BASE / RES_DIR / FT_DIR override the tag suffixes and folders (used for testing on old runs).
Writes <out>/S1_metrics_vs_lambda.png, S2_mse_vs_delay.png, S3_loss_curves.png, S4_terms_vs_lambda.png,
S5_settling.png and <out>/SETTLED.md."""
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'results'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else R / 'settled_report'
OUT.mkdir(parents=True, exist_ok=True)
RES_DIRS = os.environ.get('RES_DIR', 'settled').split(',')
FT_DIRS = os.environ.get('FT_DIR', 'ft2_settled').split(',')
SUF = {'10q': os.environ.get('SUF_10Q', '_in10_pl15c0m200,_in10_pl15c0m400,_in10_e260').split(','),
       'base': os.environ.get('SUF_BASE', '_pl15c0m200,_pl15c0m400,_e260').split(',')}       # _e260 = fallback (fixed 60 epochs)
NAME = {'10q': '10 q steps', 'base': 'baseline (3 q steps)'}
COL = {'10q': '#d62728', 'base': '#000000'}
MK = {'10q': 's', 'base': 'o'}
UNC = dict(dr=70.7, delay=39.5, far=2.9, mse=0.0)
FTS = '_ft2_b1_m0.5_e20_kvaldr_p1w200'
pat = re.compile(r'_k8_lam([\d.]+)_s(\d)_hmog4r8_obn_jc5_st_j0_bm_do0\.1_wd0\.01_sep2(?P<cfg>.*?)(?P<ft>_ft2.*)?$')

RUNS = {}
for kind, dirs in (('tr', RES_DIRS), ('F2', FT_DIRS)):
    for d in dirs:
        for f in sorted(glob.glob(str(R / d / '*.json')), key=lambda x: ('m400' in x, x)):  # m400 overrides m200
            m = pat.search(Path(f).stem)
            if not m or (kind == 'F2') != bool(m['ft']) or (m['ft'] and m['ft'] != FTS):
                continue
            meth = next((k for k, s in SUF.items() if m['cfg'] in s), None)
            if meth:
                RUNS.setdefault((meth, float(m[1]), int(m[2])), {})[kind] = json.loads(Path(f).read_text())
RUNS = {k: v for k, v in RUNS.items() if 'tr' in v}


def s2(m):
    return [r for r in m['log'] if r.get('stage') == 's2']


def met(v):
    tr = v['tr']
    r = s2(tr)
    best = next((x['epoch'] for x in tr['log'] if x.get('stage') == 's2_best'), None)
    rb = [x for x in r if best is None or abs(x['epoch'] - best) <= 2]       # +-2 epochs around the kept epoch
    nd = len(tr['D_test_normal']) if isinstance(tr.get('D_test_normal'), list) else None
    d = dict(mse=tr['D_test_normal'], dr=100 * tr['detect']['DR'], delay=tr['detect']['ADD_median_s'],
             far=100 * tr['FA_test_normal'], n1=tr['detect'].get('n', 140),
             j1=np.mean([x['val_J'] for x in rb]), j0=np.mean([x['val_J0'] for x in rb]),
             vloss=np.mean([x['val_loss'] for x in rb]), tloss=np.mean([x['loss'] for x in rb]),
             D=np.mean([x['D'] for x in rb]), T=np.mean([x['T'] for x in rb]), H=np.mean([x['H'] for x in rb]),
             ep2=len(r), best=best, settled=any(x.get('stage') == 's2_settled' for x in tr['log']),
             cuts=[x['epoch'] for x in tr['log'] if x.get('stage') == 's2_lr_cut'],
             jumps=int(sum((x['val_J'] <= 0) or (x['val_J0'] <= 0) for x in r)),
             train_min=tr['train_s'] / 60)
    d['jump_pct'] = 100 * d['jumps'] / max(1, d['ep2'])
    if 'F2' in v:
        f = v['F2']
        d.update(dr2=100 * f['detect']['DR'], delay2=f['detect']['ADD_median_s'], far2=100 * f['FA_test_normal'],
                 ft_min=f['train_s'] / 60)
    return d


M = {k: met(v) for k, v in RUNS.items()}
LAMS = sorted({l for (_, l, _) in M})
SEEDS = sorted({s for (_, _, s) in M})


def vals(meth, lam, key):
    return [M[(meth, lam, s)][key] for s in SEEDS if (meth, lam, s) in M and M[(meth, lam, s)].get(key) is not None]


def agg(meth, lam, key):
    v = vals(meth, lam, key)
    return (np.mean(v), np.std(v), len(v)) if v else (np.nan, np.nan, 0)


def cp(k, n, a=0.05):                                            # Clopper-Pearson 95 % interval, in %
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return 100 * lo, 100 * hi


def series(meth, key):
    L = [l for l in LAMS if agg(meth, l, key)[2]]
    a = np.array([agg(meth, l, key) for l in L]) if L else np.zeros((0, 3))
    return L, a


def nseeds_text():
    return ', '.join(f'{NAME[m]}: {sum(1 for k in M if k[0] == m)} runs' for m in ('10q', 'base'))


# ---------------- S1: metrics vs lambda ----------------
PANELS = [('dr', 'detection % (no fine-tune)', 'dr'), ('dr2', 'detection % (after F2)', 'dr'),
          ('delay2', 'median delay s (after F2)', 'delay'), ('far2', 'false alarms % on normal (after F2)', 'far'),
          ('mse', 'reconstruction MSE (normal test)', None), ('ep2', 'S2 epochs until settled', None),
          ('j1', 'val J1, fault separation (kept epoch)', None), ('jump_pct', '% of S2 epochs with J1 or J0 ≤ 0', None)]
fig, axs = plt.subplots(2, 4, figsize=(19, 8.6))
for a, (k, t, ref) in zip(axs.flat, PANELS):
    for meth in ('base', '10q'):
        L, mu = series(meth, k)
        if not L:
            continue
        a.plot(L, mu[:, 0], '-' + MK[meth], color=COL[meth], lw=2, ms=6, label=f'{NAME[meth]}, mean')
        a.fill_between(L, mu[:, 0] - mu[:, 1], mu[:, 0] + mu[:, 1], color=COL[meth], alpha=0.13)
        for s in SEEDS:
            pts = [(l, M[(meth, l, s)].get(k)) for l in L if (meth, l, s) in M and M[(meth, l, s)].get(k) is not None]
            a.scatter([p[0] for p in pts], [p[1] for p in pts], color=COL[meth], s=10, alpha=0.4)
    if ref:
        a.axhline(UNC[ref], color='g', ls='--', lw=1.2, label='uncompressed (297)')
    a.set_title(t, fontsize=10.5)
    a.set_xlabel('λ (weight on detection term)')
    a.grid(alpha=0.3)
axs[0, 0].legend(fontsize=8)
fig.suptitle(f'Effect of λ, trained until the loss settles (line = mean, band = ±1 sd, dots = single seeds; '
             f'{nseeds_text()})', fontsize=12)
fig.tight_layout()
fig.savefig(OUT / 'S1_metrics_vs_lambda.png', dpi=130)
plt.close(fig)

# ---------------- S2: reconstruction vs delay / detection, every model a point ----------------
fig, axs = plt.subplots(1, 2, figsize=(18, 7.8))
for a, (yk, yl, uk) in zip(axs, (('delay2', 'median detection delay s (after F2)  ↓ better', 'delay'),
                                 ('dr2', 'detection rate % (after F2)  ↑ better', 'dr'))):
    for meth in ('base', '10q'):
        for (mm, l, s), m in M.items():
            if mm == meth and m.get(yk) is not None:
                a.scatter(m['mse'], m[yk], marker=MK[meth], s=35, color=COL[meth], alpha=0.3, lw=0)
        L, mu = series(meth, yk)
        _, mx = series(meth, 'mse')
        L2 = [l for l in L if agg(meth, l, 'mse')[2]]
        xs = [agg(meth, l, 'mse')[0] for l in L2]
        ys = [agg(meth, l, yk)[0] for l in L2]
        a.errorbar(xs, ys, xerr=[agg(meth, l, 'mse')[1] for l in L2], yerr=[agg(meth, l, yk)[1] for l in L2],
                   fmt='-' + MK[meth], color=COL[meth], ms=9, mec='k', lw=1.4, capsize=2,
                   label=f'{NAME[meth]} (mean ± sd over seeds; faint = single runs)')
        for l, x, y in zip(L2, xs, ys):
            a.annotate(f'λ{l:g}', (x, y), xytext=(5, 4 if meth == '10q' else -11), textcoords='offset points',
                       fontsize=8, color=COL[meth], weight='bold' if meth == '10q' else 'normal')
    a.scatter(UNC['mse'], UNC[uk], marker='*', s=320, color='g', edgecolor='k', label='uncompressed (297 features)',
              zorder=5)
    a.set_xlabel('reconstruction MSE (normal test)  ← better')
    a.set_ylabel(yl)
    a.grid(alpha=0.3)
    a.legend(fontsize=8.5)
axs[0].set_title('Reconstruction vs detection delay', fontsize=11.5)
axs[1].set_title('Reconstruction vs detection rate', fontsize=11.5)
fig.tight_layout()
fig.savefig(OUT / 'S2_mse_vs_delay.png', dpi=130)
plt.close(fig)

# ---------------- S3: S2 loss curves per lambda (seed 0) ----------------
cm = plt.get_cmap('viridis')
fig, axs = plt.subplots(2, 3, figsize=(19, 9.5))
for row, meth in enumerate(('base', '10q')):
    for col, (k, t) in enumerate((('loss', 'train combined loss L'), ('val_loss', 'val combined loss L'),
                                  ('val_J', 'val J1, fault separation'))):
        a = axs[row, col]
        for lam in LAMS:
            if (meth, lam, 0) not in RUNS:
                continue
            tr = RUNS[(meth, lam, 0)]['tr']
            r = s2(tr)
            a.plot([x['epoch'] for x in r], [x[k] for x in r], color=cm(lam), lw=1.4, label=f'λ {lam:g}')
            m = M[(meth, lam, 0)]
            for c in m['cuts']:                                  # lr cut ×0.3
                y = next(x[k] for x in r if x['epoch'] == c)
                a.plot(c, y, 'v', color=cm(lam), ms=6, mec='k', mew=0.4)
            if m['best'] is not None:
                y = next((x[k] for x in r if x['epoch'] == m['best']), None)
                if y is not None:
                    a.plot(m['best'], y, '*', color=cm(lam), ms=11, mec='k', mew=0.5)
        a.set_title(f'{NAME[meth]}: {t}', fontsize=10.5, color=COL[meth])
        a.grid(alpha=0.3)
        a.set_xlabel('stage-2 epoch')
        if k == 'val_J':
            a.axhline(0, color='k', lw=0.8)
        if k in ('loss', 'val_loss'):
            lo = [x[k] for kk, v in RUNS.items() if kk[0] == meth and kk[2] == 0 for x in s2(v['tr'])]
            if lo:
                a.set_ylim(np.percentile(lo, 1) - 0.2, np.percentile(lo, 98) + 0.3)
    axs[row, 0].legend(fontsize=7.5, ncol=2)
sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, 1))
fig.colorbar(sm, ax=axs, shrink=0.6, label='λ')
fig.suptitle('Stage-2 curves per λ, seed 0  (constant lr, ★ = kept epoch; '
             'curve ends where the loss stopped falling)', fontsize=12)
fig.savefig(OUT / 'S3_loss_curves.png', dpi=120, bbox_inches='tight')
plt.close(fig)

# ---------------- S4: loss terms vs lambda ----------------
fig, axs = plt.subplots(1, 4, figsize=(19, 4.6))
for a, (k, t) in zip(axs, (('D', 'D reconstruction (train)'), ('T', 'T = −log J1 − log J0 (train)'),
                           ('H', 'H density fit (train)'), ('tloss', 'combined L (train)'))):
    for meth in ('base', '10q'):
        L, mu = series(meth, k)
        if L:
            a.plot(L, mu[:, 0], '-' + MK[meth], color=COL[meth], lw=2, label=NAME[meth])
            a.fill_between(L, mu[:, 0] - mu[:, 1], mu[:, 0] + mu[:, 1], color=COL[meth], alpha=0.13)
    a.set_title(t, fontsize=10.5)
    a.set_xlabel('λ')
    a.grid(alpha=0.3)
axs[0].legend(fontsize=8.5)
fig.suptitle('Loss terms around the kept S2 epoch (±2 epochs) vs λ, mean ± sd over seeds', fontsize=12)
fig.tight_layout()
fig.savefig(OUT / 'S4_terms_vs_lambda.png', dpi=130)
plt.close(fig)

# ---------------- S5: all runs' train/val loss on one time axis, coloured by lambda ----------------
fig, axs = plt.subplots(2, 2, figsize=(17, 9), sharex=True)
for row, meth in enumerate(('base', '10q')):
    for col, k in enumerate(('loss', 'val_loss')):
        a = axs[row, col]
        for (mm, lam, s), v in sorted(RUNS.items()):
            if mm != meth:
                continue
            r = s2(v['tr'])
            a.plot([x['epoch'] for x in r], [x[k] for x in r], color=cm(lam), lw=1, alpha=0.75,
                   ls=('-', '--', ':')[s % 3])
        a.set_title(f'{NAME[meth]}: {"train" if k == "loss" else "val"} combined loss, all seeds '
                    f'(— s0, -- s1, ·· s2)', fontsize=10.5, color=COL[meth])
        a.grid(alpha=0.3)
        lo = [x[k] for kk, v in RUNS.items() if kk[0] == meth for x in s2(v['tr'])]
        if lo:
            a.set_ylim(np.percentile(lo, 1) - 0.2, np.percentile(lo, 98) + 0.3)
        if row == 1:
            a.set_xlabel('stage-2 epoch')
fig.colorbar(sm, ax=axs, shrink=0.6, label='λ')
fig.savefig(OUT / 'S5_settling_all_runs.png', dpi=110, bbox_inches='tight')
plt.close(fig)

# ---------------- table ----------------
f = lambda meth, lam, k, p=1: (lambda m, s, n: f'{m:.{p}f} ± {s:.{p}f}' if n > 1 else
                                (f'{m:.{p}f}' if n else '–'))(*agg(meth, lam, k))
L = [f'# Settled λ sweep: baseline vs 10 q steps (generated {time.strftime("%Y-%m-%d %H:%M")})', '',
     'd = 8, j0bm recipe, S2 at a constant learning rate (1e-3, no cuts, no decay) until the validation loss stops '
     'falling on its own: stop when it has not improved by 0.01 for 15 epochs (min 30; max 200, rerun with max 400 if '
     'not settled; "_e260" = fixed 60-epoch fallback after a crash); best S2 epoch by validation separation; S3 10 '
     'epochs; F2 = q fine-tune (20 epochs, kept by validation DR). Mean ± sd (population) over the seeds present (n). '
     'DR pooled = detected / all faulty test flights of all seeds, with Clopper-Pearson 95 % CI. '
     'Uncompressed reference: DR 70.7 %, median delay 39.5 s, FAR 2.9 %.', '',
     f'Runs found: {nseeds_text()}.', '',
     '| λ | method | n | MSE | DR no FT % | DR F2 % | DR F2 pooled [95 % CI] | delay F2 s | FAR F2 % | S2 epochs '
     '| jumps % | val J1 | val L | train min |', '|' + '---|' * 14]
for lam in LAMS:
    for meth in ('base', '10q'):
        n = agg(meth, lam, 'mse')[2]
        if not n:
            continue
        k = [round(M[(meth, lam, s)]['dr2'] * M[(meth, lam, s)]['n1'] / 100) for s in SEEDS
             if (meth, lam, s) in M and M[(meth, lam, s)].get('dr2') is not None]
        nn = [M[(meth, lam, s)]['n1'] for s in SEEDS if (meth, lam, s) in M and M[(meth, lam, s)].get('dr2') is not None]
        pool = (f'{100 * sum(k) / sum(nn):.1f} [{cp(sum(k), sum(nn))[0]:.1f}, {cp(sum(k), sum(nn))[1]:.1f}]'
                if nn else '–')
        nm = f'**{NAME[meth]}**' if meth == '10q' else NAME[meth]
        L.append(f'| {lam:g} | {nm} | {n} | {f(meth, lam, "mse", 3)} | {f(meth, lam, "dr")} | {f(meth, lam, "dr2")} | '
                 f'{pool} | {f(meth, lam, "delay2")} | {f(meth, lam, "far2")} | {f(meth, lam, "ep2", 0)} | '
                 f'{f(meth, lam, "jump_pct", 0)} | {f(meth, lam, "j1", 2)} | {f(meth, lam, "vloss", 2)} | '
                 f'{f(meth, lam, "train_min", 0)} |')
L += ['', '## 10 q steps minus baseline, same λ and seed (paired)', '',
      '| λ | pairs | Δ DR no FT | Δ DR F2 | Δ delay F2 s | Δ FAR F2 | Δ MSE |', '|' + '---|' * 7]
for lam in LAMS:
    pr = [s for s in SEEDS if ('10q', lam, s) in M and ('base', lam, s) in M]
    if not pr:
        continue

    def dd(k, p=1):
        v = [M[('10q', lam, s)][k] - M[('base', lam, s)][k] for s in pr
             if M[('10q', lam, s)].get(k) is not None and M[('base', lam, s)].get(k) is not None]
        return (f'{np.mean(v):+.{p}f} ± {np.std(v):.{p}f}' if len(v) > 1 else f'{v[0]:+.{p}f}') if v else '–'
    L.append(f'| {lam:g} | {len(pr)} | {dd("dr")} | {dd("dr2")} | {dd("delay2")} | {dd("far2")} | {dd("mse", 3)} |')
L += ['', '## Every run', '', '| method | λ | seed | S2 epochs | settled | lr cuts at | kept epoch | MSE | DR no FT | DR F2 '
      '| delay F2 | FAR F2 | jumps | train min | F2 min |', '|' + '---|' * 15]
for (meth, lam, s), m in sorted(M.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
    g = lambda k, p=1: f'{m[k]:.{p}f}' if m.get(k) is not None else '–'
    L.append(f'| {NAME[meth]} | {lam:g} | {s} | {m["ep2"]} | {"yes" if m["settled"] else "no (max)"} | '
             f'{", ".join(map(str, m["cuts"])) or "–"} | {m["best"]} | {g("mse", 3)} | {g("dr")} | {g("dr2")} | '
             f'{g("delay2")} | {g("far2")} | {m["jumps"]} | {g("train_min", 0)} | {g("ft_min", 0)} |')
(OUT / 'SETTLED.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L[:12 + 2 * len(LAMS)]))
print('runs:', len(M), 'out:', OUT)
