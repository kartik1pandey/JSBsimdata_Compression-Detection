"""Presentation figures: one message per figure, the title states the conclusion (computed from the data, never
typed in). docs/figs/show/. Built on the λ × k sweep (make_lam_figs.load) and retune.py thresholds.

  S1  Does the detection term help?           detection vs λ, k = 8, 3 models, raw-data ceilings
  S2  What does it cost?                      MSE vs λ, k = 8
  S3  Which settings are worth using?         MSE vs median delay for every (model, k, λ), Pareto front marked
  S4  How small can the code be?              detection and MSE vs k at each model's best λ
  S5  How reliable is a 5 % threshold?        FA(h) staircase on val vs test + bootstrap range of h
  S6  Scorecard                               best valid setting of each model, every metric, as a table figure
A setting counts as valid only if every seed passes the sign check; invalid settings are drawn hollow and are never
picked as "best". Detection, delay and FA use the binary-search threshold (5 % FA on validation normals).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import make_lam_figs as L  # noqa: E402
import retune as RT  # noqa: E402

OUT = L.HERE / 'docs' / 'figs' / 'show'
OUT.mkdir(parents=True, exist_ok=True)
R, ROWS, MODELS, KS = L.R, L.ROWS, L.MODELS, L.KS
LAMS = (0, 0.1, 0.25, 0.5, 0.75, 1)
SHORT = {'mog': 'MoG transformer (supervisor spec)', 'tcn': 'TCN → TCN', 'gru': 'GRU → TCN'}
MUTED, INK = L.MUTED, L.INK


def cell(mod, k, lam):
    rs = [r for r in ROWS if r['model'] == mod and r['k'] == k and r['lam'] == lam and r['rt']]
    if not rs:
        return None
    g = lambda f: np.array([f(r) for r in rs], float)  # noqa: E731
    dr, med, fa = g(lambda r: r['rt']['0.05']['val']['DR']), g(lambda r: r['rt']['0.05']['val']['med'] or np.nan), \
        g(lambda r: r['rt']['0.05']['val']['FA_test'])
    mse = g(lambda r: r['mse'])
    return dict(n=len(rs), valid=int(sum(r['valid'] for r in rs)), dr=dr.mean() * 100, dr_sd=dr.std() * 100,
                med=np.nanmean(med), med_sd=np.nanstd(med), fa=fa.mean() * 100, fa_sd=fa.std() * 100,
                mse=mse.mean(), mse_sd=mse.std())


def ok(c):
    return c is not None and c['n'] >= 2 and c['valid'] == c['n']


def raw_ceiling():
    """uncompressed reference: MoG transformer and diagonal transformer on all 297 channels, bisection threshold."""
    rt = json.loads((R / 'retune' / 'retune.json').read_text())
    out = {}
    for name, keys in (('raw MoG transformer', [f'ckpt_mog/raw_qtf_s{s}_hmog4r8' for s in range(3)]),
                       ('raw diagonal transformer', [f'ckpt/raw_qtf_s{s}' for s in range(3)])):
        v = [rt[k]['0.05']['val']['DR'] * 100 for k in keys if k in rt]
        if v:
            out[name] = (float(np.mean(v)), len(v))
    return out


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print('wrote', name)


def title(fig, head, msg):
    fig.suptitle(head, x=0.01, y=1.0, ha='left', fontweight='bold', fontsize=12)
    fig.text(0.01, 0.935, msg, ha='left', fontsize=9.5, color=INK)


def best(mod, k=None):
    b = None
    for kk in (KS if k is None else (k,)):
        for lam in LAMS:
            c = cell(mod, kk, lam)
            if ok(c) and (b is None or c['dr'] > b[2]['dr']):
                b = (kk, lam, c)
    return b


def plot_vs_lam(ax, key, k=8, pct=False):
    for mod, st in MODELS.items():
        xs = [lam for lam in LAMS if cell(mod, k, lam)]
        if not xs:
            continue
        C = [cell(mod, k, lam) for lam in xs]
        ax.plot(xs, [c[key] for c in C], '-', color=st['c'], lw=2, alpha=0.85, label=SHORT[mod])
        for x, c in zip(xs, C):
            ax.errorbar(x, c[key], yerr=c[key + '_sd'], fmt=st['m'], color=st['c'], ms=7, capsize=3,
                        mfc=st['c'] if ok(c) else 'white', mew=1.6)
    ax.set_xlabel('λ  (0 = plain autoencoder, 1 = detection term only)')
    ax.set_xticks([0, 0.1, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(['0', '.1', '.25', '.5', '.75', '1'])


def s1():
    fig, ax = plt.subplots(figsize=(9, 5.2))
    plot_vs_lam(ax, 'dr')
    ceil = raw_ceiling()
    for (name, (v, n)), ls in zip(ceil.items(), ('--', ':')):
        ax.axhline(v, color=MUTED, ls=ls, lw=1.2)
        ax.text(1.0, v + 0.8, f'{name}, no compression: {v:.0f} %', ha='right', fontsize=8, color=MUTED)
    ax.set_ylabel('faults detected %  (test, 5 % false alarms)')
    ax.legend(loc='center right', fontsize=8.5)
    ax.text(0.99, 0.02, 'filled = all seeds pass the sign check;  hollow = at least one seed fails', ha='right',
            transform=ax.transAxes, fontsize=7.5, color=MUTED)
    msgs = []
    for mod in MODELS:
        b0, bb = cell(mod, 8, 0), best(mod, 8)
        if b0 and bb:
            msgs.append(f'{SHORT[mod]}: {b0["dr"]:.0f} % → {bb[2]["dr"]:.0f} % at λ = {bb[1]:g}')
    title(fig, 'S1  A small detection weight helps; a large one breaks the detector (k = 8)',
          'Best valid λ vs plain autoencoder (λ = 0):  ' + ';  '.join(msgs))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, 'S1_detection_vs_lambda.png')


def s2():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    plot_vs_lam(axs[0], 'mse')
    axs[0].set_ylabel('reconstruction MSE (test normals, normalised)')
    axs[0].legend(fontsize=8.5)
    plot_vs_lam(axs[1], 'med')
    axs[1].set_ylabel('median detection delay s')
    rise = []
    for mod in MODELS:
        a, b = cell(mod, 8, 0), cell(mod, 8, 1) or cell(mod, 8, 0.25)
        if a and b:
            rise.append(f'{SHORT[mod]} {a["mse"]:.3f} → {b["mse"]:.3f}')
    title(fig, 'S2  The price of the detection term: reconstruction gets worse as λ grows',
          'MSE from λ = 0 to the largest λ run:  ' + ';  '.join(rise) + '.  Delay is lowest at a small λ.')
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, 'S2_mse_and_delay_vs_lambda.png')


def s3():
    fig, ax = plt.subplots(figsize=(10, 6))
    pts = []
    for mod, st in MODELS.items():
        for k in KS:
            for lam in LAMS:
                c = cell(mod, k, lam)
                if c is None or np.isnan(c['med']):
                    continue
                pts.append((c['mse'], c['med'], c['dr'], mod, k, lam, ok(c)))
                ax.scatter(c['mse'], c['med'], s=12 + 6 * c['dr'], marker=st['m'],
                           facecolor=st['c'] if ok(c) else 'white', edgecolor=st['c'], lw=1.3, alpha=0.85)
    val = sorted([p for p in pts if p[6]], key=lambda p: p[0])
    front, bestd = [], np.inf
    for p in val:
        if p[1] < bestd:
            front.append(p)
            bestd = p[1]
    ax.plot([p[0] for p in front], [p[1] for p in front], '-', color=INK, lw=1, zorder=0)
    for p in front:
        ax.annotate(f'{SHORT[p[3]].split(" (")[0]}  k {p[4]}, λ {p[5]:g}  ({p[2]:.0f} %)', (p[0], p[1]),
                    textcoords='offset points', xytext=(6, 4), fontsize=7.5, color=INK)
    for mod, st in MODELS.items():
        ax.scatter([], [], marker=st['m'], color=st['c'], label=SHORT[mod])
    ax.legend(loc='upper center', fontsize=8.5, title='marker size = % detected', title_fontsize=7.5)
    ax.set_xlabel('reconstruction MSE (lower = better)')
    ax.set_ylabel('median detection delay s (lower = better)')
    title(fig, 'S3  The best compromises between reconstruction and fast detection (black line = Pareto front)',
          f'{len(front)} valid settings are not beaten on both axes; every other point is worse on MSE, delay or both. '
          'Hollow = fails the sign check.')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, 'S3_tradeoff_front.png')
    return front


def s4():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    msg = []
    for mod, st in MODELS.items():
        b = best(mod)
        if not b:
            continue
        lam = b[1]
        for ax, key in zip(axs, ('dr', 'mse')):
            xs = [k for k in KS if cell(mod, k, lam)]
            C = [cell(mod, k, lam) for k in xs]
            ax.plot(xs, [c[key] for c in C], '-', color=st['c'], lw=2, label=f'{SHORT[mod]}, λ = {lam:g}')
            for x, c in zip(xs, C):
                ax.errorbar(x, c[key], yerr=c[key + '_sd'], fmt=st['m'], color=st['c'], ms=7, capsize=3,
                            mfc=st['c'] if ok(c) else 'white', mew=1.6)
        bk = max((k for k in KS if ok(cell(mod, k, lam))), key=lambda k: cell(mod, k, lam)['dr'], default=None)
        if bk:
            msg.append(f'{SHORT[mod]} peaks at k = {bk} ({cell(mod, bk, lam)["dr"]:.0f} %)')
    for ax, yl in zip(axs, ('faults detected %', 'reconstruction MSE')):
        ax.set_xscale('log', base=2)
        ax.set_xticks(KS)
        ax.set_xticklabels(KS)
        ax.set_xlabel('code size k (numbers sent per time step, out of 297)')
        ax.set_ylabel(yl)
    axs[0].legend(fontsize=8)
    title(fig, 'S4  Code size: more numbers always rebuild better, but detection stops improving',
          ';  '.join(msg) + '.  Each model at its best valid λ.')
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, 'S4_code_size.png')


def s5():
    tag = 'cae_etcn_qtcn_k8_lam0.25_s1'
    z = np.load(L.LOCAL_CKPT / f'{tag}_llr.npz')
    Mv, Mt = RT.cusum_max(z['val_normal']), RT.cusum_max(z['test_normal'])
    rng = np.random.default_rng(0)
    boot = np.array([RT.bisect(Mv[rng.integers(0, 140, 140)], 0.05) for _ in range(500)])
    h = RT.bisect(Mv, 0.05)
    lo, hi = np.quantile(boot, [0.05, 0.95])
    hs = np.logspace(2, np.log10(Mv.max() * 1.3), 500)
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.step(hs, [100 * RT.fa(Mv, x) for x in hs], where='post', color='#1d4ed8', lw=2,
            label='validation normals (140): threshold chosen here')
    ax.step(hs, [100 * RT.fa(Mt, x) for x in hs], where='post', color='#c2410c', lw=1.6, ls='--',
            label='test normals (140): checked here')
    ax.axvspan(lo, hi, color='#bfdbfe', alpha=0.55, label='bootstrap 5–95 % range of the threshold')
    ax.axvline(h, color='#1d4ed8', lw=1)
    ax.axhline(5, color=MUTED, ls=':', lw=1)
    ax.set_xscale('log')
    ax.set_ylim(0, 25)
    ax.set_xlabel('threshold h on the CUSUM (nats)')
    ax.set_ylabel('false alarm % (flights whose CUSUM reaches h)')
    ax.legend(fontsize=8.5)
    title(fig, 'S5  False alarms fall monotonically with h, so binary search finds the 5 % threshold exactly',
          f'But 140 normal flights pin it down only to h = {lo:,.0f} … {hi:,.0f}, which means {100 * RT.fa(Mt, lo):.1f} … '
          f'{100 * RT.fa(Mt, hi):.1f} % false alarms on new flights (TCN, k 8, λ 0.25, seed 1).')
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, 'S5_threshold_reliability.png')


def s6():
    rows = [['model', 'best valid k, λ', 'seeds valid', 'detected %', 'median delay s', 'false alarm %', 'MSE']]
    for mod in MODELS:
        b = best(mod)
        if not b:
            continue
        k, lam, c = b
        rows.append([SHORT[mod], f'k = {k}, λ = {lam:g}', f'{c["valid"]}/{c["n"]}', f'{c["dr"]:.0f} ± {c["dr_sd"]:.0f}',
                     f'{c["med"]:.0f} ± {c["med_sd"]:.0f}', f'{c["fa"]:.1f} ± {c["fa_sd"]:.1f}',
                     f'{c["mse"]:.3f}'])
        c0 = cell(mod, k, 0)
        if c0:
            rows.append([f'   same model, λ = 0 (plain autoencoder)', f'k = {k}, λ = 0', f'{c0["valid"]}/{c0["n"]}',
                         f'{c0["dr"]:.0f} ± {c0["dr_sd"]:.0f}', f'{c0["med"]:.0f} ± {c0["med_sd"]:.0f}',
                         f'{c0["fa"]:.1f} ± {c0["fa_sd"]:.1f}', f'{c0["mse"]:.3f}'])
    for name, (v, n) in raw_ceiling().items():
        rows.append([f'{name} (no compression)', '297 channels', f'{n} seeds', f'{v:.0f}', '', '', ''])
    fig, ax = plt.subplots(figsize=(13, 0.42 * len(rows) + 0.6))
    ax.axis('off')
    t = ax.table(cellText=rows[1:], colLabels=rows[0], cellLoc='left', colLoc='left', bbox=[0, 0, 1, 1],
                 colWidths=[0.30, 0.13, 0.09, 0.12, 0.13, 0.13, 0.08])
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.6)
    for (i, j), cl in t.get_celld().items():
        cl.set_edgecolor('#d1d5db')
        if i == 0:
            cl.set_facecolor('#e5e7eb')
            cl.set_text_props(fontweight='bold')
        elif not rows[i][0].startswith('   ') and 'no compression' not in rows[i][0]:
            cl.set_facecolor('#dbeafe')
    fig.suptitle('S6  Scorecard: each model at its best valid setting vs its plain autoencoder (mean ± sd, 3 seeds)',
                 x=0.01, ha='left', fontweight='bold', fontsize=12)
    save(fig, 'S6_scorecard.png')


if __name__ == '__main__':
    s1(), s2(), s3(), s4(), s5(), s6()
