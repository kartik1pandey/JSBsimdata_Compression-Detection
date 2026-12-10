"""Figures for the λ × k sweep of the three best models and the binary-search threshold (docs/figs/lam/).

Inputs: result JSONs (results/, results/ext, results/srv, results/mog, results/lam) for MSE (D-bar), validity and
the original detection numbers; results/retune/retune.json (retune.py) for the binary-search thresholds; one
laptop LLR file to illustrate the search. Writes PNGs and docs/figs/lam/summary.json (numbers used in the text).

  L1  MSE vs λ, one panel per k, one line per model
  L2  detection % vs λ and median delay vs λ (binary-search h at 5 % FA on validation normals)
  L3  MSE vs detection and MSE vs delay (trade-off), labelled by λ, one panel per model
  L4  how the threshold is found: the FA(h) staircase, the bisection steps, validation vs test, bootstrap range
  L5  threshold methods compared: detection and test FA for rank-quantile, bisection on val / pooled / bootstrap
  L6  MSE against false alarms and against median delay (points = λ, lines = FA target 1/2/5/10 %)
  L9  detection vs false-alarm trade-off curves for the best setting of each model
  L7  code size k: detection and MSE vs k for each λ
  L8  λ × k heatmaps per model: detection, delay, MSE, valid seeds
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import retune as RT  # noqa: E402

HERE = Path(__file__).resolve().parent
R = HERE / 'results'
OUT = HERE / 'docs' / 'figs' / 'lam'
OUT.mkdir(parents=True, exist_ok=True)
LOCAL_CKPT = Path(os.environ.get('QCD_CKPT', r'C:\Users\karti\IISc_data\qcd_spec_ckpt'))
DATA = Path(os.environ.get('QCD_DATA', r'C:\Users\karti\IISc_data\qcd_pure'))
INK, GRID, MUTED = '#1f2937', '#e5e7eb', '#6b7280'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#9ca3af', 'axes.labelcolor': INK, 'xtick.color': INK,
                     'ytick.color': INK, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'figure.dpi': 130, 'savefig.bbox': 'tight'})
MODELS = {'mog': dict(label='Transformer + MoG q, linear output (supervisor spec)', c='#1d4ed8', m='D'),
          'tcn': dict(label='TCN encoder + TCN q (diagonal)', c='#c2410c', m='o'),
          'gru': dict(label='GRU encoder + TCN q (diagonal)', c='#15803d', m='s')}
LAMS = (0, 0.1, 0.25, 0.5, 0.75, 1)
KS = (4, 8, 16, 32)
STORE = {'': 'ckpt', 'ext': 'ckpt', 'srv': 'ckpt_srv', 'mog': 'ckpt_mog', 'lam': 'ckpt_lam', 'xtra': 'ckpt_xtra'}


def model_of(a):
    if a.get('pipeline') != 'cae' or a.get('dec', 'conv') != 'conv' or a.get('d', 64) != 64:
        return None
    if a.get('head') == 'mog' and a.get('enc_out') == 'linear' and a['enc'] == 'tf' and a['q'] == 'tf' \
            and a.get('mix', 4) == 4 and a.get('rank', 8) == 8:
        return 'mog'
    if a.get('head', 'gauss') == 'gauss' and a.get('enc_out', 'ln') == 'ln' and a['q'] == 'tcn':
        return {'tcn': 'tcn', 'gru': 'gru'}.get(a['enc'])
    return None


def load():
    rt = json.loads((R / 'retune' / 'retune.json').read_text()) if (R / 'retune' / 'retune.json').exists() else {}
    rows, seen = [], set()
    for sub, store in STORE.items():
        d = R / sub if sub else R
        for p in sorted(d.glob('*.json')):
            try:
                m = json.loads(p.read_text(encoding='utf-8'))
            except Exception:
                continue
            if 'args' not in m or 'detect' not in m:
                continue
            a = m['args']
            mod = model_of(a)
            if mod is None or a['k'] not in KS or float(a['lam']) not in LAMS or int(a['seed']) > 2:
                continue
            key = (mod, a['k'], float(a['lam']), int(a['seed']))
            if key in seen:
                continue
            seen.add(key)
            r = rt.get(f'{store}/{m["tag"]}')
            rows.append(dict(model=mod, k=a['k'], lam=float(a['lam']), seed=int(a['seed']), tag=m['tag'],
                             mse=m.get('D_test_normal', np.nan), valid=bool(m['test']['signs_ok']),
                             DR0=m['detect']['DR'], med0=m['detect']['ADD_median_s'], FA0=m['FA_test_normal'],
                             rt=r))
    return rows


ROWS = load()


def agg(model, k, lam, f):
    v = [f(r) for r in ROWS if r['model'] == model and r['k'] == k and r['lam'] == lam]
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return np.nan, np.nan, 0
    return float(np.mean(v)), float(np.std(v)), len(v)


def bs(r, key='DR', tgt='0.05', how='val'):
    if r['rt'] is None:
        return None
    return r['rt'][tgt][how][key]


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print('wrote', name)


def lines_vs_lam(ax, f, k, ylab, pct=False):
    for mod, st in MODELS.items():
        xs, ys, es = [], [], []
        for lam in LAMS:
            m, s, n = agg(mod, k, lam, f)
            if n:
                xs.append(lam), ys.append(m * (100 if pct else 1)), es.append(s * (100 if pct else 1))
        if xs:
            ax.errorbar(xs, ys, yerr=es, color=st['c'], marker=st['m'], ms=4.5, lw=1.8, capsize=2.5,
                        label=st['label'])
    ax.set_xlabel('λ (weight of the detection term)')
    ax.set_ylabel(ylab)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])


def l1():
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for ax, k in zip(axs, KS):
        lines_vs_lam(ax, lambda r: r['mse'], k, 'MSE on test normals (normalised D-bar)' if k == 4 else '')
        ax.set_title(f'k = {k} numbers per step')
    axs[0].legend(loc='upper left', fontsize=7.5)
    fig.suptitle('L1  Reconstruction MSE against λ (mean ± sd over 3 seeds; lower is better)', x=0.01, ha='left',
                 fontweight='bold')
    fig.tight_layout()
    save(fig, 'L1_mse_vs_lambda.png')


def l2():
    fig, axs = plt.subplots(2, 4, figsize=(16, 7), sharey='row')
    for j, k in enumerate(KS):
        lines_vs_lam(axs[0, j], lambda r: bs(r, 'DR'), k, 'detected % (h: bisection, 5 % FA on val)' if j == 0
                     else '', pct=True)
        lines_vs_lam(axs[1, j], lambda r: bs(r, 'med'), k, 'median delay s' if j == 0 else '')
        axs[0, j].set_title(f'k = {k}')
    axs[0, 0].legend(loc='upper left', fontsize=7.5)
    fig.suptitle('L2  Detection and delay against λ with the binary-search threshold (test change flights)',
                 x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'L2_detect_delay_vs_lambda.png')


def l3():
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.4))
    kc = {4: '#93c5fd', 8: '#3b82f6', 16: '#1d4ed8', 32: '#1e3a8a'}
    for j, (mod, st) in enumerate(MODELS.items()):
        for i, (f, yl) in enumerate(((lambda r: bs(r, 'DR'), 'detected %'), (lambda r: bs(r, 'med'),
                                                                             'median delay s'))):
            ax = axs[i, j]
            for k in KS:
                pts = []
                for lam in LAMS:
                    x, xs, n = agg(mod, k, lam, lambda r: r['mse'])
                    y, ys, _ = agg(mod, k, lam, f)
                    if n and not np.isnan(y):
                        pts.append((x, y * (100 if i == 0 else 1), lam, xs, ys * (100 if i == 0 else 1)))
                if not pts:
                    continue
                pts.sort(key=lambda p: p[2])
                ax.plot([p[0] for p in pts], [p[1] for p in pts], '-', color=kc[k], lw=1.2, alpha=0.8)
                ax.errorbar([p[0] for p in pts], [p[1] for p in pts], xerr=[p[3] for p in pts],
                            yerr=[p[4] for p in pts], fmt=st['m'], color=kc[k], ms=4.5, capsize=2, lw=0.8,
                            label=f'k = {k}')
                for p in pts:
                    ax.annotate(f'{p[2]:g}', (p[0], p[1]), textcoords='offset points', xytext=(4, 3), fontsize=6.5,
                                color=MUTED)
            ax.set_xlabel('MSE on test normals')
            ax.set_ylabel(yl)
            if i == 0:
                ax.set_title(st['label'], fontsize=9)
            if i == 0 and j == 0:
                ax.legend(fontsize=7.5)
    fig.suptitle('L3  Trade-off: reconstruction MSE against detection and delay (numbers next to points = λ; '
                 'h by bisection at 5 % FA)', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'L3_mse_vs_detect_delay.png')


def l4():
    tag = 'cae_etcn_qtcn_k8_lam0.25_s1'
    p = LOCAL_CKPT / f'{tag}_llr.npz'
    if not p.exists():
        print('skip L4 (no local llr)')
        return
    z = np.load(p)
    Mv, Mt = RT.cusum_max(z['val_normal']), RT.cusum_max(z['test_normal'])
    hs = np.logspace(np.log10(max(1.0, min(Mv.min(), Mt.min()))), np.log10(max(Mv.max(), Mt.max()) * 1.5), 600)
    # bisection steps
    lo, hi, steps = 0.0, 1.0, []
    while RT.fa(Mv, hi) > 0.05:
        steps.append(('grow', hi, RT.fa(Mv, hi)))
        hi *= 2
    while hi - lo > 1e-9 * hi:
        mid = (lo + hi) / 2
        steps.append(('mid', mid, RT.fa(Mv, mid)))
        if RT.fa(Mv, mid) <= 0.05:
            hi = mid
        else:
            lo = mid
    hb = hi
    rng = np.random.default_rng(0)
    boot = np.array([RT.bisect(Mv[rng.integers(0, 140, 140)], 0.05) for _ in range(200)])
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axs[0]
    ax.step(hs, [100 * RT.fa(Mv, h) for h in hs], where='post', color='#1d4ed8', lw=1.8,
            label='validation normals (140): used to choose h')
    ax.step(hs, [100 * RT.fa(Mt, h) for h in hs], where='post', color='#c2410c', lw=1.4, ls='--',
            label='test normals (140): checked only')
    ax.axhline(5, color=MUTED, lw=0.8, ls=':')
    ax.axvline(hb, color='#1d4ed8', lw=0.8)
    ax.axvspan(np.quantile(boot, 0.05), np.quantile(boot, 0.95), color='#bfdbfe', alpha=0.5,
               label='bootstrap 5–95 % range of h')
    ax.set_xscale('log')
    ax.set_xlabel('threshold h (nats)')
    ax.set_ylabel('false alarm % = flights whose CUSUM reaches h')
    ax.set_title('FA(h) is a monotone staircase', fontsize=9)
    ax.legend(fontsize=7)
    ax = axs[1]
    gs = [s for s in steps if s[0] == 'grow']
    ms = [s for s in steps if s[0] == 'mid']
    ax.plot(range(len(gs)), [s[1] for s in gs], 'o-', color=MUTED, ms=3, label='1) double h until FA ≤ 5 %')
    ax.plot(range(len(gs), len(gs) + len(ms)), [s[1] for s in ms], 'o-', color='#1d4ed8', ms=3,
            label='2) bisect the bracket')
    ax.set_yscale('log')
    ax.set_xlabel('step')
    ax.set_ylabel('h tried')
    ax.set_title(f'Binary search: {len(steps)} steps, h = {hb:,.0f}', fontsize=9)
    ax.legend(fontsize=7)
    ax = axs[2]
    srt = np.sort(Mv)
    ax.plot(range(1, 141), srt, 'o', ms=2.5, color='#1d4ed8')
    for i, c in ((132, '#15803d'), (133, '#c2410c')):
        ax.plot(i + 1, srt[i], 'o', ms=7, mfc='none', color=c)
    ax.annotate(f'bisection, lowest h with FA = 5 % → 133rd: {srt[132]:,.0f}', (133, srt[132]),
                xytext=(-250, 10), textcoords='offset points', fontsize=7, color='#15803d')
    ax.annotate(f'rank-quantile (old rule) → 134th: {srt[133]:,.0f}', (134, srt[133]), xytext=(-220, 18),
                textcoords='offset points', fontsize=7, color='#c2410c')
    ax.set_yscale('symlog', linthresh=10)
    ax.set_xlabel('validation normal flights, sorted by highest CUSUM')
    ax.set_ylabel('highest CUSUM value (nats)')
    ax.set_title('Every h between the 133rd and 134th value gives 5.0 % on validation', fontsize=9)
    fig.suptitle(f'L4  How the threshold is found ({tag})', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'L4_threshold_binary_search.png')


def best_setting(mod):
    best = None
    for k in KS:
        for lam in LAMS:
            m, _, n = agg(mod, k, lam, lambda r: bs(r, 'DR'))
            v, _, _ = agg(mod, k, lam, lambda r: float(r['valid']))
            if n >= 2 and v == 1.0 and (best is None or m > best[0]):
                best = (m, k, lam)
    return best


def l5(summary):
    meth = [('rank', 'rank-quantile (old)'), ('val', 'bisection on val'), ('boot', 'bootstrap median'),
            ('pool', 'bisection on val+test (uses test)')]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.2))
    width = 0.2
    names = []
    for i, (mod, st) in enumerate(MODELS.items()):
        b = best_setting(mod)
        if b is None:
            continue
        _, k, lam = b
        names.append(f'{st["label"].split(" (")[0]}\nk = {k}, λ = {lam:g}')
        sel = [r for r in ROWS if r['model'] == mod and r['k'] == k and r['lam'] == lam and r['rt']]
        summary.setdefault('best', {})[mod] = dict(k=k, lam=lam, n=len(sel))
        for j, (key, lab) in enumerate(meth):
            if key == 'rank':
                dr = [r['DR0'] for r in sel]
                fa = [r['FA0'] for r in sel]
            else:
                dr = [r['rt']['0.05'][key]['DR'] for r in sel]
                fa = [r['rt']['0.05'][key]['FA_test'] for r in sel]
            summary['best'][mod][key] = dict(DR=float(np.mean(dr)), DR_sd=float(np.std(dr)),
                                             FA=float(np.mean(fa)), FA_sd=float(np.std(fa)))
            col = ['#9ca3af', '#1d4ed8', '#60a5fa', '#c2410c'][j]
            axs[0].bar(len(names) - 1 + (j - 1.5) * width, 100 * np.mean(dr), width, yerr=100 * np.std(dr),
                       color=col, capsize=2, label=lab if i == 0 else None)
            axs[1].bar(len(names) - 1 + (j - 1.5) * width, 100 * np.mean(fa), width, yerr=100 * np.std(fa),
                       color=col, capsize=2)
    for ax, yl in zip(axs, ('detected % (test change)', 'false alarm % (test normals)')):
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=7.5)
        ax.set_ylabel(yl)
    axs[1].axhline(5, color=MUTED, ls=':', lw=0.8)
    axs[0].legend(fontsize=7.5, loc='upper left')
    fig.suptitle('L5  Threshold methods compared at the best valid setting of each model (target 5 % FA)', x=0.01,
                 ha='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'L5_threshold_methods.png')


def l6(k=8):
    """MSE against false alarms and against median delay: one point per λ (mean of seeds), one line per FA target."""
    tg = {'0.01': '#bfdbfe', '0.02': '#60a5fa', '0.05': '#1d4ed8', '0.1': '#1e3a8a'}
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.2))
    for j, (mod, st) in enumerate(MODELS.items()):
        for t, c in tg.items():
            P = []
            for lam in LAMS:
                x, xs, n = agg(mod, k, lam, lambda r: r['mse'])
                fa, fas, _ = agg(mod, k, lam, lambda r: bs(r, 'FA_test', t))
                md, mds, _ = agg(mod, k, lam, lambda r: bs(r, 'med', t))
                if n:
                    P.append((x, xs, 100 * fa, 100 * fas, md, mds, lam))
            if not P:
                continue
            lab = f'target FA {float(t) * 100:g} %'
            for i, (yi, ei) in enumerate(((2, 3), (4, 5))):
                ax = axs[i, j]
                ax.errorbar([p[0] for p in P], [p[yi] for p in P], xerr=[p[1] for p in P], yerr=[p[ei] for p in P],
                            fmt=st['m'] + '-', color=c, ms=4.5, lw=1.5, capsize=2, label=lab)
                if t == '0.05':
                    for p in P:
                        ax.annotate(f'λ {p[6]:g}', (p[0], p[yi]), textcoords='offset points', xytext=(4, 4),
                                    fontsize=6.5, color=MUTED)
        axs[0, j].set_title(st['label'], fontsize=9)
        axs[0, j].set_ylabel('false alarm % on test normals')
        axs[1, j].set_ylabel('median delay s (test change flights)')
        for i in (0, 1):
            axs[i, j].set_xlabel('MSE on test normals (normalised D-bar)')
        for v in (1, 2, 5, 10):
            axs[0, j].axhline(v, color=tg[f'{v / 100:g}'], lw=0.6, ls=':')
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f'L6  MSE against false alarms (top) and median delay (bottom), k = {k}: one point per λ, '
                 'one line per false-alarm target (h by bisection on val)', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'L6_mse_vs_false_alarm_delay.png')


def l9(summary):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    for mod, st in MODELS.items():
        b = summary.get('best', {}).get(mod)
        if not b:
            continue
        sel = [r for r in ROWS if r['model'] == mod and r['k'] == b['k'] and r['lam'] == b['lam'] and r['rt']]
        C = [r['rt']['curve'] for r in sel]
        fa = np.mean([[c['FA_test'] for c in cs] for cs in C], 0) * 100
        dr = np.mean([[c['DR'] for c in cs] for cs in C], 0) * 100
        md = np.array([np.nanmean([cs[i]['med'] if cs[i]['med'] is not None else np.nan for cs in C])
                       for i in range(len(C[0]))])
        lab = f'{st["label"].split(" (")[0]} (k {b["k"]}, λ {b["lam"]:g})'
        axs[0].plot(fa, dr, marker=st['m'], color=st['c'], lw=1.8, ms=4, label=lab)
        axs[1].plot(fa, md, marker=st['m'], color=st['c'], lw=1.8, ms=4)
    for ax in axs:
        ax.axvline(5, color=MUTED, ls=':', lw=0.8)
        ax.set_xlabel('false alarm % on test normals (h by bisection on val at 0.5 … 20 %)')
    axs[0].set_ylabel('detected %')
    axs[1].set_ylabel('median delay s')
    axs[0].legend(fontsize=7.5)
    fig.suptitle('L9  Detection against false alarms: accepting more false alarms buys detection (mean of 3 seeds)',
                 x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'L9_detect_vs_false_alarm.png')


def l7():
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.5))
    lc = {0: '#9ca3af', 0.25: '#60a5fa', 0.5: '#1d4ed8', 0.75: '#7c3aed', 1: '#be123c'}
    for j, (mod, st) in enumerate(MODELS.items()):
        for i, (f, yl, pct) in enumerate(((lambda r: bs(r, 'DR'), 'detected %', True),
                                          (lambda r: r['mse'], 'MSE on test normals', False))):
            ax = axs[i, j]
            for lam, c in lc.items():
                xs, ys, es = [], [], []
                for k in KS:
                    m, s, n = agg(mod, k, lam, f)
                    if n:
                        xs.append(k), ys.append(m * (100 if pct else 1)), es.append(s * (100 if pct else 1))
                if xs:
                    ax.errorbar(xs, ys, yerr=es, marker=st['m'], color=c, lw=1.6, ms=4, capsize=2,
                                label=f'λ = {lam:g}')
            ax.set_xscale('log', base=2)
            ax.set_xticks(KS)
            ax.set_xticklabels(KS)
            ax.set_xlabel('code size k')
            ax.set_ylabel(yl)
            if i == 0:
                ax.set_title(st['label'], fontsize=9)
                ax.legend(fontsize=7)
    fig.suptitle('L7  Code size k: detection (bisection h, 5 % FA) and MSE for each λ', x=0.01, ha='left',
                 fontweight='bold')
    fig.tight_layout()
    save(fig, 'L7_code_size.png')


def l8(summary):
    mets = [('detected %', lambda r: bs(r, 'DR'), 100, 'Blues'), ('median delay s', lambda r: bs(r, 'med'), 1,
                                                                     'Oranges_r'),
            ('MSE', lambda r: r['mse'], 1, 'Greens_r'), ('valid seeds', lambda r: float(r['valid']), 1, 'Purples')]
    lams = (0, 0.25, 0.5, 0.75, 1)
    fig, axs = plt.subplots(3, 4, figsize=(16, 10))
    for i, (mod, st) in enumerate(MODELS.items()):
        for j, (name, f, sc, cm) in enumerate(mets):
            A = np.full((len(KS), len(lams)), np.nan)
            Nn = np.zeros_like(A)
            for a_, k in enumerate(KS):
                for b_, lam in enumerate(lams):
                    m, _, n = agg(mod, k, lam, f)
                    A[a_, b_] = m * sc if n else np.nan
                    Nn[a_, b_] = n
            summary.setdefault('grid', {}).setdefault(mod, {})[name] = A.tolist()
            ax = axs[i, j]
            im = ax.imshow(A, cmap=cm, aspect='auto', **(dict(vmin=0, vmax=1) if name == 'valid seeds' else {}))
            fin = A[np.isfinite(A)]
            mid = 0.5 if name == 'valid seeds' else ((fin.min() + fin.max()) / 2 if fin.size else 0)
            for a_ in range(len(KS)):
                for b_ in range(len(lams)):
                    v = A[a_, b_]
                    if np.isfinite(v):
                        dark = (v > mid) if not cm.endswith('_r') else (v < mid)
                        txt = f'{v:.0f}' if name in ('detected %', 'median delay s') else (
                            f'{v:.3f}' if name == 'MSE' else f'{v * Nn[a_, b_]:.0f}/{Nn[a_, b_]:.0f}')
                        ax.text(b_, a_, txt, ha='center', va='center', fontsize=7.5,
                                color='white' if dark else INK)
            ax.set_xticks(range(len(lams)))
            ax.set_xticklabels([f'{x:g}' for x in lams])
            ax.set_yticks(range(len(KS)))
            ax.set_yticklabels(KS)
            ax.grid(False)
            ax.set_xlabel('λ')
            if j == 0:
                ax.set_ylabel(f'{st["label"].split(" (")[0]}\nk')
            if i == 0:
                ax.set_title(name)
    fig.suptitle('L8  λ × k for each model (mean of 3 seeds; detection and delay with the bisection threshold)',
                 x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'L8_lambda_k_heatmaps.png')


def table(summary):
    rows = []
    for mod in MODELS:
        for k in KS:
            for lam in LAMS:
                n = sum(1 for r in ROWS if r['model'] == mod and r['k'] == k and r['lam'] == lam)
                if not n:
                    continue
                g = lambda f: agg(mod, k, lam, f)  # noqa: E731
                rows.append(dict(model=mod, k=k, lam=lam, n=n, mse=g(lambda r: r['mse'])[:2],
                                 valid=sum(r['valid'] for r in ROWS if r['model'] == mod and r['k'] == k
                                           and r['lam'] == lam),
                                 DR_old=g(lambda r: r['DR0'])[:2], FA_old=g(lambda r: r['FA0'])[:2],
                                 DR_bis=g(lambda r: bs(r, 'DR'))[:2], med_bis=g(lambda r: bs(r, 'med'))[:2],
                                 FA_bis=g(lambda r: bs(r, 'FA_test'))[:2],
                                 DR_pool=g(lambda r: bs(r, 'DR', how='pool'))[:2],
                                 FA_pool=g(lambda r: bs(r, 'FA_test', how='pool'))[:2]))
    summary['table'] = rows
    f = lambda t, p=100, d=0: '–' if np.isnan(t[0]) else f'{t[0] * p:.{d}f} ± {t[1] * p:.{d}f}'  # noqa: E731
    L = ['| model | k | λ | seeds | valid | MSE | detected % (old h) | FA % (old h) | detected % (bisection) | '
         'median delay s (bisection) | FA % (bisection) | detected % (pooled h) | FA % (pooled h) |',
         '|' + '---|' * 13]
    for r in rows:
        L.append(f'| {r["model"]} | {r["k"]} | {r["lam"]:g} | {r["n"]} | {r["valid"]}/{r["n"]} | '
                 f'{f(r["mse"], 1, 3)} | {f(r["DR_old"])} | {f(r["FA_old"], 100, 1)} | {f(r["DR_bis"])} | '
                 f'{f(r["med_bis"], 1)} | {f(r["FA_bis"], 100, 1)} | {f(r["DR_pool"])} | {f(r["FA_pool"], 100, 1)} |')
    (R / 'LAM_SWEEP_TABLE.md').write_text('# λ × k sweep of the three best models, with the binary-search threshold\n\n'
                                          'Old h: rank-quantile on val normals (spec_run.py). Bisection: smallest h '
                                          'with FA ≤ 5 % on val normals. Pooled: bisection on val + test normals '
                                          '(uses test data, diagnostic only). Detection and delay on the 140 test '
                                          'change flights; FA on the 140 test normals.\n\n' + '\n'.join(L) + '\n',
                                          encoding='utf-8')
    print('wrote LAM_SWEEP_TABLE.md', len(rows), 'rows')


if __name__ == '__main__':
    S = {}
    print(len(ROWS), 'runs;', sum(r['rt'] is not None for r in ROWS), 'with retune')
    l1(), l2(), l3(), l4(), l5(S), l6(), l7(), l8(S), l9(S), table(S)
    (OUT / 'summary.json').write_text(json.dumps(S, indent=1, default=float))
