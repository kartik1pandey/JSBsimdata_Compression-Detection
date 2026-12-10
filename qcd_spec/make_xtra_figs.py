"""Figures for the extra experiments (xtra_jobs.py, X1-X4), docs/figs/show/. Same conventions as make_showcase.py:
binary-search threshold at 5 % FA on validation normals, a setting is valid only if every seed passes the sign check,
titles are computed from the data.

  S7  Which ingredient matters? k = 8, λ 0 / 0.1 / 0.25: encoder family x output layer x q head (incl. 1 vs 4 mix)
  S8  Headline with 5 seeds: MoG transformer k 8, every seed shown as a dot
Also writes results/XTRA_TABLE.md.
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import make_lam_figs as L  # noqa: E402

R = L.R
OUT = L.HERE / 'docs' / 'figs' / 'show'
RT = json.loads((R / 'retune' / 'retune.json').read_text())
LAMS = (0, 0.1, 0.25)

VARIANTS = [  # (key, label, colour, test on args)
    ('tcn_ln', 'TCN enc, LayerNorm out, diagonal q', '#fdba74',
     lambda a: a['enc'] == 'tcn' and a['q'] == 'tcn' and a.get('head', 'gauss') == 'gauss' and a.get('enc_out', 'ln') == 'ln'),
    ('tcn_lin', 'TCN enc, linear out, diagonal q  [X1]', '#c2410c',
     lambda a: a['enc'] == 'tcn' and a['q'] == 'tcn' and a.get('head', 'gauss') == 'gauss' and a.get('enc_out') == 'linear'),
    ('gru_ln', 'GRU enc, LayerNorm out, diagonal q', '#86efac',
     lambda a: a['enc'] == 'gru' and a['q'] == 'tcn' and a.get('head', 'gauss') == 'gauss' and a.get('enc_out', 'ln') == 'ln'),
    ('gru_lin', 'GRU enc, linear out, diagonal q  [X1]', '#15803d',
     lambda a: a['enc'] == 'gru' and a['q'] == 'tcn' and a.get('head', 'gauss') == 'gauss' and a.get('enc_out') == 'linear'),
    ('tcn_mog', 'TCN enc + TCN q, MoG head, linear out  [X2]', '#7c3aed',
     lambda a: a['enc'] == 'tcn' and a['q'] == 'tcn' and a.get('head') == 'mog' and a.get('enc_out') == 'linear'),
    ('tf_mog1', 'Transformer, MoG with 1 component  [X3]', '#93c5fd',
     lambda a: a['enc'] == 'tf' and a['q'] == 'tf' and a.get('head') == 'mog' and a.get('mix') == 1 and a.get('enc_out') == 'linear'),
    ('tf_mog4', 'Transformer, MoG with 4 components (spec)', '#1d4ed8',
     lambda a: a['enc'] == 'tf' and a['q'] == 'tf' and a.get('head') == 'mog' and a.get('mix', 4) == 4 and a.get('enc_out') == 'linear'),
]


def load():
    rows, seen = [], set()
    for sub, store in L.STORE.items():
        d = R / sub if sub else R
        for p in sorted(d.glob('*.json')):
            try:
                m = json.loads(p.read_text(encoding='utf-8'))
            except Exception:
                continue
            if 'args' not in m or 'detect' not in m:
                continue
            a = m['args']
            if a.get('pipeline') != 'cae' or a.get('dec', 'conv') != 'conv' or a.get('d', 64) != 64 or a['k'] != 8 \
                    or float(a['lam']) not in LAMS or a.get('rank', 8) != 8:
                continue
            v = next((k for k, _, _, f in VARIANTS if f(a)), None)
            key = (v, float(a['lam']), int(a['seed']))
            r = RT.get(f'{store}/{m["tag"]}')
            if v is None or key in seen or r is None:
                continue
            seen.add(key)
            t = r['0.05']['val']
            rows.append(dict(v=v, lam=float(a['lam']), seed=int(a['seed']), dr=100 * t['DR'], med=t['med'],
                             fa=100 * t['FA_test'], mse=m.get('D_test_normal', np.nan), valid=bool(m['test']['signs_ok'])))
    return rows


ROWS = load()


def cell(v, lam, seeds=(0, 1, 2)):
    rs = [r for r in ROWS if r['v'] == v and r['lam'] == lam and r['seed'] in seeds]
    if not rs:
        return None
    g = lambda f: np.array([r[f] if r[f] is not None else np.nan for r in rs], float)  # noqa: E731
    return dict(n=len(rs), valid=sum(r['valid'] for r in rs), dr=g('dr').mean(), dr_sd=g('dr').std(),
                med=np.nanmean(g('med')), fa=g('fa').mean(), mse=g('mse').mean(), seeds=rs)


def s7():
    fig, ax = plt.subplots(figsize=(13, 5.6))
    W = 0.11
    for i, (v, lab, col, _) in enumerate(VARIANTS):
        for j, lam in enumerate(LAMS):
            c = cell(v, lam)
            if not c:
                continue
            x = j + (i - (len(VARIANTS) - 1) / 2) * W
            okv = c['valid'] == c['n']
            ax.bar(x, c['dr'], W * 0.9, color=col if okv else 'white', edgecolor=col, lw=1.5,
                   label=lab if j == 0 else None)
            ax.errorbar(x, c['dr'], yerr=c['dr_sd'], color=L.INK, lw=0.8, capsize=2)
            ax.text(x, 1, f"{c['valid']}/{c['n']}", ha='center', fontsize=6.5, rotation=90,
                    color='white' if okv else L.INK, va='bottom')
    ax.set_xticks(range(len(LAMS)))
    ax.set_xticklabels([f'λ = {lam:g}' for lam in LAMS])
    ax.set_ylabel('faults detected %  (test, 5 % false alarms)')
    ax.legend(fontsize=8, ncol=2, loc='upper left')
    ax.set_ylim(0, max(r['dr'] for r in ROWS) * 1.25)
    ax.text(0.99, 0.97, 'number in bar = seeds passing the sign check;  hollow = at least one fails', ha='right',
            va='top', transform=ax.transAxes, fontsize=7.5, color=L.MUTED)
    best = max(((v, lam, cell(v, lam)) for v, *_ in VARIANTS for lam in LAMS if cell(v, lam)),
               key=lambda t: t[2]['dr'] if t[2]['valid'] == t[2]['n'] else -1)
    name = {v: lab for v, lab, *_ in VARIANTS}
    msg = []
    for a, b, what in (('tcn_ln', 'tcn_lin', 'linear output on TCN'), ('gru_ln', 'gru_lin', 'linear output on GRU'),
                       ('tcn_lin', 'tcn_mog', 'MoG head on TCN'), ('tf_mog1', 'tf_mog4', '4 vs 1 components')):
        ca, cb = cell(a, 0.1), cell(b, 0.1)
        if ca and cb:
            msg.append(f'{what}: {ca["dr"]:.0f} → {cb["dr"]:.0f} %')
    fig.suptitle(f'S7  Best at k = 8: {name[best[0]].split("  [")[0]}, λ = {best[1]:g} ({best[2]["dr"]:.0f} %)',
                 x=0.01, y=1.0, ha='left', fontweight='bold', fontsize=12)
    fig.text(0.01, 0.935, 'Effect of each ingredient at λ = 0.1:  ' + ';  '.join(msg), ha='left', fontsize=9.5,
             color=L.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / 'S7_ingredients.png')
    plt.close(fig)
    print('wrote S7_ingredients.png')


def s8():
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    msg = []
    for j, lam in enumerate(LAMS):
        c = cell('tf_mog4', lam, seeds=range(5))
        if not c:
            continue
        for ax, key in zip(axs, ('dr', 'med')):
            ys = [r[key] for r in c['seeds']]
            ax.scatter(np.full(len(ys), j) + np.linspace(-0.12, 0.12, len(ys)), ys, s=40,
                       c=['#1d4ed8' if r['valid'] else 'white' for r in c['seeds']], edgecolors='#1d4ed8', zorder=3)
            ax.hlines(np.nanmean([y for y in ys if y is not None]), j - 0.25, j + 0.25, color=L.INK, lw=2)
        msg.append(f'λ {lam:g}: {c["dr"]:.0f} ± {c["dr_sd"]:.0f} % ({c["valid"]}/{c["n"]} valid)')
    for ax, yl in zip(axs, ('faults detected %', 'median delay s')):
        ax.set_xticks(range(len(LAMS)))
        ax.set_xticklabels([f'λ = {lam:g}' for lam in LAMS])
        ax.set_ylabel(yl)
    fig.suptitle('S8  Headline with 5 seeds: MoG transformer, k = 8 (dot = one seed, line = mean, hollow = fails sign check)',
                 x=0.01, y=1.0, ha='left', fontweight='bold', fontsize=12)
    fig.text(0.01, 0.92, ';   '.join(msg), ha='left', fontsize=9.5, color=L.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / 'S8_five_seeds.png')
    plt.close(fig)
    print('wrote S8_five_seeds.png')


def table():
    out = ['| variant (k = 8) | λ | seeds | valid | detected % | median delay s | test FA % | MSE |', '|' + '---|' * 8]
    for v, lab, *_ in VARIANTS:
        for lam in LAMS:
            c = cell(v, lam, seeds=range(5))
            if c:
                out.append(f'| {lab} | {lam:g} | {c["n"]} | {c["valid"]}/{c["n"]} | {c["dr"]:.0f} ± {c["dr_sd"]:.0f} | '
                           f'{c["med"]:.0f} | {c["fa"]:.1f} | {c["mse"]:.3f} |')
    (R / 'XTRA_TABLE.md').write_text('\n'.join(out) + '\n', encoding='utf-8')
    print('\n'.join(out))


if __name__ == '__main__':
    table(), s7(), s8()
