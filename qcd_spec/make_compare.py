"""Side-by-side comparison of the three sweep models against λ (0, 0.25, 0.5, 0.75, 1) and code size k, with the
uncompressed (raw) model of the same q family as reference. Everything is computed from the result JSONs and
results/retune/retune.json (bisection threshold, 5 % FA on validation normals); nothing is typed in.

  results/compare/COMPARE_TABLE.md     model x λ rows (k = 8) + model x λ x k detection/MSE tables
  docs/figs/compare/C1_table_k8.png    the k = 8 table as a figure
  docs/figs/compare/C2_vs_lambda.png   MSE, detection, false alarm, delay vs λ (k = 8), raw as dashed line
  docs/figs/compare/C3_why_lambda.png  why detection does not keep rising with λ (per-flight evidence, perflight.py)
  docs/figs/compare/C4_vs_k.png        detection and MSE vs k, one panel per model, one line per λ
  docs/pdf/Comparison.pdf
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import make_lam_figs as L  # noqa: E402

R = L.R
OUT = L.HERE / 'docs' / 'figs' / 'compare'
OUT.mkdir(parents=True, exist_ok=True)
(R / 'compare').mkdir(exist_ok=True)
RT = json.loads((R / 'retune' / 'retune.json').read_text())
LAMS = (0, 0.25, 0.5, 0.75, 1)
KS = L.KS
NAME = {'mog': 'Transformer + MoG q (supervisor spec)', 'tcn': 'TCN encoder + TCN q', 'gru': 'GRU encoder + TCN q'}
COL = {m: L.MODELS[m]['c'] for m in NAME}
MRK = {m: L.MODELS[m]['m'] for m in NAME}
# uncompressed reference with the same q family: (result json glob, retune store)
RAW = {'mog': ('mog/raw_qtf_s{}_hmog4r8.json', 'ckpt_mog/raw_qtf_s{}_hmog4r8', 'raw transformer + MoG q'),
       'tcn': ('raw_qtcn_s{}.json', 'ckpt/raw_qtcn_s{}', 'raw TCN q'),
       'gru': ('raw_qtcn_s{}.json', 'ckpt/raw_qtcn_s{}', 'raw TCN q')}


def stats(per_seed):
    """per_seed: list of dict(dr, fa, med, mse, valid) -> mean / sd over seeds"""
    a = lambda f: np.array([np.nan if s[f] is None else s[f] for s in per_seed], float)  # noqa: E731
    o = dict(n=len(per_seed), valid=int(sum(s['valid'] for s in per_seed)))
    for f in ('dr', 'fa', 'med', 'mse'):
        o[f], o[f + '_sd'] = float(np.nanmean(a(f))), float(np.nanstd(a(f)))
    return o


def cell(mod, k, lam):
    rs = [r for r in L.ROWS if r['model'] == mod and r['k'] == k and r['lam'] == lam and r['rt']]
    if not rs:
        return None
    return stats([dict(dr=100 * r['rt']['0.05']['val']['DR'], fa=100 * r['rt']['0.05']['val']['FA_test'],
                       med=r['rt']['0.05']['val']['med'], mse=r['mse'], valid=r['valid']) for r in rs])


def raw(mod):
    jg, key, _ = RAW[mod]
    ss = []
    for s in range(3):
        p, k = R / jg.format(s), key.format(s)
        if p.exists() and k in RT:
            m = json.loads(p.read_text(encoding='utf-8'))
            t = RT[k]['0.05']['val']
            ss.append(dict(dr=100 * t['DR'], fa=100 * t['FA_test'], med=t['med'], mse=0.0,
                           valid=bool(m['test']['signs_ok'])))
    return stats(ss) if ss else None


def f(c, key, d=0):
    return f'{c[key]:.{d}f} ± {c[key + "_sd"]:.{d}f}'


# ------------------------------------------------------------------ tables
def table_rows(k=8):
    rows = []
    for mod in NAME:
        c = raw(mod)
        if c:
            rows.append([NAME[mod], f'none ({RAW[mod][2]}, 297 ch)', '0 (no compression)', f(c, 'fa', 1), f(c, 'dr'),
                         f(c, 'med'), f'{c["valid"]}/{c["n"]}'])
        for lam in LAMS:
            c = cell(mod, k, lam)
            if c:
                rows.append([NAME[mod], f'λ = {lam:g}', f(c, 'mse', 3), f(c, 'fa', 1), f(c, 'dr'), f(c, 'med'),
                             f'{c["valid"]}/{c["n"]}'])
    return rows


HEAD = ['model', 'setting', 'MSE', 'false alarm %', 'detected %', 'median delay s', 'seeds valid']


def write_md():
    out = ['# Model comparison (all numbers: mean ± sd over 3 seeds, test set)', '',
           'Threshold: smallest h with ≤ 5 % false alarms on the 140 validation normal flights (binary search). '
           'False alarm % = test normal flights that alarm. Detected % and median delay on the 140 test change '
           'flights. MSE = reconstruction error on test normal flights (normalised units). Seeds valid = seeds whose '
           'q0/q1 pass the sign check (CE01 > CE00 and CE10 > CE11). Raw = same detector on all 297 channels.', '',
           '## k = 8 numbers per time step', '', '| ' + ' | '.join(HEAD) + ' |', '|' + '---|' * len(HEAD)]
    out += ['| ' + ' | '.join(r) + ' |' for r in table_rows(8)]
    for key, title, d in (('dr', 'Detected % by code size k', 0), ('mse', 'MSE by code size k', 3),
                          ('fa', 'False alarm % by code size k', 1), ('med', 'Median delay s by code size k', 0)):
        out += ['', f'## {title}', '', '| model | λ | ' + ' | '.join(f'k = {k}' for k in KS) + ' |',
                '|' + '---|' * (2 + len(KS))]
        for mod in NAME:
            for lam in LAMS:
                cs = [cell(mod, k, lam) for k in KS]
                out.append(f'| {NAME[mod]} | {lam:g} | ' + ' | '.join(
                    (f(c, key, d) + ('' if c['valid'] == c['n'] else ' *')) if c else '–' for c in cs) + ' |')
        out.append('\n\\* = at least one seed fails the sign check.')
    (R / 'compare' / 'COMPARE_TABLE.md').write_text('\n'.join(out) + '\n', encoding='utf-8')
    print('wrote COMPARE_TABLE.md')


def c1():
    short = {NAME['mog']: 'MoG transformer (spec)', NAME['tcn']: 'TCN → TCN', NAME['gru']: 'GRU → TCN'}
    rows = [[short[r[0]], 'raw, 297 channels' if r[1].startswith('none') else r[1],
             '0 (raw)' if r[2].startswith('0 (') else r[2]] + r[3:] for r in table_rows(8)]
    fig = plt.figure(figsize=(12, 0.34 * len(rows) + 1.0))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.9])
    ax.axis('off')
    t = ax.table(cellText=rows, colLabels=HEAD, cellLoc='left', colLoc='left', bbox=[0, 0, 1, 1],
                 colWidths=[0.21, 0.16, 0.14, 0.13, 0.11, 0.14, 0.11])
    t.auto_set_font_size(False)
    t.set_fontsize(8.6)
    for (i, j), cl in t.get_celld().items():
        cl.set_edgecolor('#d1d5db')
        if i == 0:
            cl.set_facecolor('#e5e7eb')
            cl.set_text_props(fontweight='bold')
        if i > 0 and rows[i - 1][1].startswith('raw'):
            cl.set_facecolor('#f3f4f6')
        if i > 0 and j == 6 and not rows[i - 1][6].startswith(rows[i - 1][6].split('/')[1]):
            cl.set_text_props(color='#b91c1c', fontweight='bold')
    fig.suptitle('C1  Every model at every λ, k = 8 (grey row = same detector on uncompressed data; '
                 'red = seeds failing the sign check)', x=0.01, y=0.99, ha='left', fontweight='bold', fontsize=11)
    fig.savefig(OUT / 'C1_table_k8.png', bbox_inches=None)
    plt.close(fig)
    print('wrote C1')


# ------------------------------------------------------------------ figures
def c2():
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.4))
    panels = (('mse', 'reconstruction MSE (lower = better)'), ('dr', 'faults detected % (higher = better)'),
              ('fa', 'false alarm % on test normals (target 5)'), ('med', 'median detection delay s (lower = better)'))
    for ax, (key, yl) in zip(axs.flat, panels):
        for i, mod in enumerate(NAME):
            C = [(lam, cell(mod, 8, lam)) for lam in LAMS if cell(mod, 8, lam)]
            x = np.array([lam for lam, _ in C]) + (i - 1) * 0.012
            ax.plot(x, [c[key] for _, c in C], '-', color=COL[mod], lw=2, label=NAME[mod])
            for xx, (_, c) in zip(x, C):
                ax.errorbar(xx, c[key], yerr=c[key + '_sd'], fmt=MRK[mod], color=COL[mod], ms=7, capsize=3,
                            mfc=COL[mod] if c['valid'] == c['n'] else 'white', mew=1.6)
            rc = raw(mod)
            if rc and key != 'mse' and mod != 'gru':
                ax.axhline(rc[key], color=COL[mod], ls='--', lw=1.1, alpha=0.8)
                ax.text(1.24, rc[key], RAW[mod][2], color=COL[mod], fontsize=7.5, ha='right', va='bottom')
        if key == 'fa':
            ax.axhline(5, color=L.MUTED, ls=':', lw=1)
        ax.set_xticks(LAMS)
        ax.set_xticklabels([f'{lam:g}' for lam in LAMS])
        ax.set_xlim(-0.06, 1.25)
        ax.set_xlabel('λ  (weight on the detection term; 0 = plain autoencoder)')
        ax.set_ylabel(yl)
    axs[0, 0].legend(fontsize=8.5, loc='upper left')
    axs[0, 1].text(0.0, -0.2, '', transform=axs[0, 1].transAxes)
    best = {m: max(LAMS, key=lambda lam: cell(m, 8, lam)['dr']) for m in NAME}
    fig.suptitle('C2  k = 8: MSE rises steadily with λ; detection rises only up to λ = 0.25–0.5, then falls',
                 x=0.01, y=1.0, ha='left', fontweight='bold', fontsize=12)
    fig.text(0.01, 0.955, 'Highest detection:  ' + ';  '.join(
        f'{NAME[m].split(" (")[0]} at λ = {best[m]:g} ({cell(m, 8, best[m])["dr"]:.0f} %)' for m in NAME) +
        '.   Dashed = uncompressed.  Hollow = a seed fails the sign check.', ha='left', fontsize=9.5, color=L.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / 'C2_vs_lambda.png')
    plt.close(fig)
    print('wrote C2')


def c3():
    pf = json.loads((R / 'compare' / 'perflight_k8.json').read_text())
    g = {}
    for k, v in pf.items():
        m, lam, _ = k.split('|')
        g.setdefault((m, float(lam)), []).append(v)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    for mod in NAME:
        xs = [lam for lam in LAMS if (mod, lam) in g]
        mean = [np.mean([r['mean'] for r in g[(mod, lam)]]) for lam in xs]
        top = [100 * np.mean([r['top10_share'] for r in g[(mod, lam)]]) for lam in xs]
        nsd = [np.mean([r['normal_sd'] for r in g[(mod, lam)]]) for lam in xs]
        for ax, y in zip(axs, (mean, top, nsd)):
            ax.plot(xs, y, '-' + MRK[mod], color=COL[mod], lw=2, ms=7, label=NAME[mod])
    axs[0].set_yscale('log')
    axs[0].set_ylabel('average evidence per step on abnormal flights\n(= what the T term maximises; log scale)')
    axs[1].set_ylabel('% of that evidence coming from the\n10 % most obvious abnormal flights')
    axs[2].set_yscale('log')
    axs[2].set_ylabel('spread of the CUSUM on NORMAL flights\n(sets the threshold; log scale)')
    for ax in axs:
        ax.set_xticks(LAMS)
        ax.set_xlabel('λ')
    axs[0].legend(fontsize=8)
    t = {m: g.get((m, 0.25)) for m in NAME}
    t0 = {m: g.get((m, 0.0)) for m in NAME}
    tc = 'tcn'
    fig.suptitle('C3  Why more λ does not mean more detection: the loss rewards the AVERAGE evidence, which a few '
                 'easy flights can inflate', x=0.01, y=1.0, ha='left', fontweight='bold', fontsize=12)
    fig.text(0.01, 0.93,
             f'TCN, λ 0 → 0.25: average evidence {np.mean([r["mean"] for r in t0[tc]]):.0f} → '
             f'{np.mean([r["mean"] for r in t[tc]]):,.0f}, but {100 * np.mean([r["top10_share"] for r in t[tc]]):.0f} % '
             'of it comes from the top 10 % of flights, and the normal-flight CUSUM spread grows '
             f'{np.mean([r["normal_sd"] for r in t0[tc]]):.0f} → {np.mean([r["normal_sd"] for r in t[tc]]):,.0f}, '
             'pushing the 5 % threshold up.', ha='left', fontsize=9.5, color=L.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / 'C3_why_lambda.png')
    plt.close(fig)
    print('wrote C3')


def c4():
    lc = {0: '#9ca3af', 0.25: '#2563eb', 0.5: '#7c3aed', 0.75: '#db2777', 1: '#ea580c'}
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharey='row')
    for j, mod in enumerate(NAME):
        for lam in LAMS:
            xs = [k for k in KS if cell(mod, k, lam)]
            C = [cell(mod, k, lam) for k in xs]
            for ax, key in zip(axs[:, j], ('dr', 'mse')):
                ax.plot(xs, [c[key] for c in C], '-', color=lc[lam], lw=2, label=f'λ = {lam:g}')
                for x, c in zip(xs, C):
                    ax.plot(x, c[key], 'o', color=lc[lam], ms=6, mfc=lc[lam] if c['valid'] == c['n'] else 'white',
                            mew=1.5)
        rc = raw(mod)
        if rc:
            axs[0, j].axhline(rc['dr'], color=L.INK, ls='--', lw=1)
            axs[0, j].text(KS[0], rc['dr'] + 1, f'{RAW[mod][2]} (297 ch): {rc["dr"]:.0f} %', fontsize=7.5)
        axs[0, j].set_title(NAME[mod], fontsize=10, color=COL[mod], fontweight='bold')
        for ax in axs[:, j]:
            ax.set_xscale('log', base=2)
            ax.set_xticks(KS)
            ax.set_xticklabels(KS)
        axs[1, j].set_xlabel('code size k (numbers per time step)')
    axs[0, 0].set_ylabel('faults detected %')
    axs[1, 0].set_ylabel('reconstruction MSE')
    axs[0, 0].legend(fontsize=8, loc='lower right')
    m0 = [cell('mog', k, 0) for k in KS]
    fig.suptitle('C4  Larger k always rebuilds better, but detection levels off after k = 8–16', x=0.01, y=1.0,
                 ha='left', fontweight='bold', fontsize=12)
    fig.text(0.01, 0.955, 'MoG, λ = 0: MSE ' + ' → '.join(f'{c["mse"]:.3f}' for c in m0) + ' while detection ' +
             ' → '.join(f'{c["dr"]:.0f}' for c in m0) + ' % (k = 4, 8, 16, 32).  Hollow = a seed fails the sign check.',
             ha='left', fontsize=9.5, color=L.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / 'C4_vs_k.png')
    plt.close(fig)
    print('wrote C4')


if __name__ == '__main__':
    write_md(), c1(), c2(), c3(), c4()
