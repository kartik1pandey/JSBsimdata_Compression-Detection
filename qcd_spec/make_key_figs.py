"""Key training-stability results only (2026-12-16). Same runs as make_fix_figs.py, 5 cases kept.
Writes figures/key_fixes/:
  K1_how_it_works.png   what the inner q steps do (diagram) + real val J1 evidence, both lambda
  K2_curves.png         stage-2 val J1 / val J0 / val loss for the key cases, lambda 0.8 and 0.25
  K3_results.png        detection (no fine-tune, F2), false alarms, jumps for the key cases
  K4_config.png         full configuration of the recommended recipe
and results/KEY_FIXES_20261216.md.   py make_key_figs.py
"""
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R, OUT = ROOT / 'results', ROOT / 'figures' / 'key_fixes'
OUT.mkdir(parents=True, exist_ok=True)
pat = re.compile(r'_k8_lam([\d.]+)_s0_hmog4r8_obn_jc5_st_j0_bm_do0\.1_wd0\.01_sep2(?P<cfg>(?:_(?!ft2)[^_]+)*)(?P<ft>_ft2.*)?$')

# key cases: suffix -> (label, colour, verdict)
CASES = {
    '': ('baseline: 3 q steps, batch 8', '#000000', 'reference'),
    '_in10': ('10 q steps per f,g step', '#d62728', 'BEST: stable + best detection'),
    '_bs16': ('batch 16', '#1f77b4', 'good: stable, lower MSE'),
    '_lrf0.0001q0.001': ('slower encoder (lr f,g 1e-4)', '#9467bd', 'stable but under-learns'),
    '_lrf0.0003q0.001': ('lr f,g 3e-4 (fails)', '#8c8c8c', 'unstable: 15-18 jumps'),
}

RUNS = {}
for folder in ('j0bm_grid', 'alpha', 'fixes', 'ft2_j0bm', 'ft2_alpha', 'ft2_fixes'):
    for f in glob.glob(str(R / folder / '*.json')):
        m = pat.search(Path(f).stem)
        if not m or (m['ft'] and not m['ft'].endswith('_kvaldr_p1w200')):
            continue
        cfg = m['cfg'] or ''
        if cfg not in CASES:
            continue
        RUNS.setdefault((float(m[1]), cfg), {})['F2' if m['ft'] else 'tr'] = json.loads(Path(f).read_text())
RUNS = {k: v for k, v in RUNS.items() if 'tr' in v}
LAMS = (0.8, 0.25)


def s2(m):
    return [r for r in m['log'] if r.get('stage') == 's2']


def stats(v):
    r = s2(v['tr'])
    vl, vj, vj0 = (np.array([x[k] for x in r]) for k in ('val_loss', 'val_J', 'val_J0'))
    d = dict(mse=v['tr']['D_test_normal'], dr=100 * v['tr']['detect']['DR'], jumps=int(((vj <= 0) | (vj0 <= 0)).sum()),
             sd=float(np.std(vl[-15:])), j1=float(vj[-5:].mean()), j0=float(vj0[-5:].mean()),
             mins=v['tr']['train_s'] / 60)
    if 'F2' in v:
        f = v['F2']
        d.update(dr2=100 * f['detect']['DR'], delay=f['detect']['ADD_median_s'] or np.nan, far=100 * f['FA_test_normal'])
    return d


ST = {k: stats(v) for k, v in RUNS.items()}


def cases(lam):
    return [c for c in CASES if (lam, c) in RUNS]


# ---------------- K1: how it works ----------------
fig = plt.figure(figsize=(15, 6.2))
ax = fig.add_axes([0.01, 0.04, 0.47, 0.88]); ax.set_xlim(0, 10); ax.set_ylim(0, 7.4); ax.axis('off')
ax.set_title('One stage-2 iteration: q steps, then one encoder/decoder step', fontsize=11.5, loc='left')


def box(x, y, w, h, t, c, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.03,rounding_size=0.12', fc=c, ec='k', lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs)


for row, (n, ttl, col) in enumerate(((3, 'baseline: 3 q steps', '#f2f2f2'), (10, 'fix: 10 q steps', '#fde0dd'))):
    y = 5.0 - row * 2.6
    ax.text(0.05, y + 1.25, ttl, fontsize=10.5, weight='bold', color='#d62728' if row else 'k')
    w = 5.6 / n
    for i in range(n):
        box(0.05 + i * w, y, w * 0.86, 0.9, 'q' if n == 10 else 'q step', '#dcefe4', 8.5)
    box(5.9, y, 1.9, 0.9, '1 step f, g', '#cfe0f5')
    ax.annotate('', xy=(5.88, y + 0.45), xytext=(5.68, y + 0.45), arrowprops=dict(arrowstyle='->'))
    ax.text(8.0, y + 0.45, ('q lags the moving codes\n→ J estimate stale\n→ T gradient misleads f' if not row else
                            'q catches up first\n→ J estimate fresh\n→ T gradient is honest'),
            fontsize=8.8, va='center', color='#d62728' if row else '#444')
ax.text(0.05, 0.75, 'q0, q1 fit the codes z = f(x) by NLL. The encoder f then moves z to increase\n'
        'J = separation of q1 vs q0. If q is behind, f chases a wrong J and can push it below 0\n'
        '(the "jumps"). More q steps per f step = two timescales: q fast, f slow.',
        fontsize=9, va='top', color='#222')

for i, lam in enumerate(LAMS):
    a = fig.add_axes([0.54 + i * 0.235, 0.13, 0.2, 0.72])
    for c in ('', '_in10'):
        if (lam, c) not in RUNS:
            continue
        j = [r['val_J'] for r in s2(RUNS[(lam, c)]['tr'])]
        a.plot(j, color=CASES[c][1], lw=2, label=f"{CASES[c][0].split(':')[0]} ({ST[(lam, c)]['jumps']} jumps)")
    a.axhline(0, color='k', lw=0.8); a.axhspan(-2, 0, color='#d62728', alpha=0.06)
    a.set_ylim(-1.6, 3.2); a.set_title(f'λ = {lam}: val J1 (fault separation)', fontsize=10.5)
    a.set_xlabel('stage-2 epoch'); a.grid(alpha=0.3); a.legend(fontsize=8.5, loc='upper left')
    a.text(0.5, -1.45, 'below 0 = jump', fontsize=8, color='#d62728')
fig.savefig(OUT / 'K1_how_it_works.png', dpi=140); plt.close(fig)

# ---------------- K2: curves ----------------
fig, axs = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True)
for i, lam in enumerate(LAMS):
    for c in cases(lam):
        r = s2(RUNS[(lam, c)]['tr'])
        for j, k in enumerate(('val_J', 'val_J0', 'val_loss')):
            axs[i, j].plot([x[k] for x in r], color=CASES[c][1], lw=2.4 if c in ('', '_in10') else 1.4,
                           label=CASES[c][0])
    for j, t in enumerate(('val J1 (fault separation, higher = better)', 'val J0 (normal separation, higher = better)',
                           'val loss (spikes = jumps)')):
        axs[i, j].set_title(f'λ = {lam}: {t}', fontsize=10); axs[i, j].grid(alpha=0.3)
        if j < 2:
            axs[i, j].axhline(0, color='k', lw=0.8)
    axs[i, 0].legend(fontsize=8)
for a in axs[1]:
    a.set_xlabel('stage-2 epoch')
fig.suptitle('Key cases only: stage-2 validation curves (seed 0, d = 8)', fontsize=12)
fig.tight_layout(); fig.savefig(OUT / 'K2_curves.png', dpi=130); plt.close(fig)

# ---------------- K3: results ----------------
fig, axs = plt.subplots(2, 4, figsize=(16, 7.5))
for i, lam in enumerate(LAMS):
    cs = cases(lam); y = np.arange(len(cs))[::-1]
    cols = [CASES[c][1] for c in cs]
    a = axs[i, 0]
    a.barh(y + 0.2, [ST[(lam, c)]['dr'] for c in cs], 0.38, color=cols, alpha=0.45, label='no fine-tune')
    a.barh(y - 0.2, [ST[(lam, c)].get('dr2', np.nan) for c in cs], 0.38, color=cols, label='after F2 fine-tune')
    for yy, c in zip(y, cs):
        a.text(ST[(lam, c)]['dr'] + 1, yy + 0.2, f"{ST[(lam, c)]['dr']:.1f}", va='center', fontsize=8)
        a.text(ST[(lam, c)].get('dr2', 0) + 1, yy - 0.2, f"{ST[(lam, c)].get('dr2', np.nan):.1f}", va='center',
               fontsize=8, weight='bold')
    a.set_yticks(y); a.set_yticklabels([CASES[c][0] for c in cs], fontsize=9); a.set_xlim(0, 100)
    a.set_title(f'λ = {lam}: detection rate %  (light = no fine-tune, dark = after F2)', fontsize=9.5)
    for j, (k, t, fmt) in enumerate((('far', 'false alarms % (F2)', '{:.1f}'), ('jumps', 'jumps in 30 S2 epochs', '{:d}'),
                                     ('mse', 'test MSE (normal)', '{:.3f}')), 1):
        a = axs[i, j]; v = [ST[(lam, c)].get(k, np.nan) for c in cs]
        a.barh(y, v, 0.6, color=cols)
        for yy, vv in zip(y, v):
            a.text(vv, yy, ' ' + fmt.format(vv), va='center', fontsize=8.5)
        a.set_yticks(y); a.set_yticklabels([]); a.set_title(f'λ = {lam}: {t}', fontsize=10)
        a.set_xlim(0, max(v) * 1.25 + 1e-9)
    for a in axs[i]:
        a.grid(axis='x', alpha=0.3)
fig.suptitle('Key cases only (seed 0; one run, detection ±8 points)', fontsize=12)
fig.tight_layout(); fig.savefig(OUT / 'K3_results.png', dpi=130); plt.close(fig)

# ---------------- K4: config card ----------------
h = RUNS[(0.8, '_in10')]['tr']['config']['hyper']; ar = RUNS[(0.8, '_in10')]['tr']['args']
P = RUNS[(0.8, '_in10')]['tr']['config']['params']
rows = [
    ('Data', '297 channels in, codes d = 8 per time step'),
    ('Encoder f', f"causal transformer, 2 layers, width {ar['d']}, → 8, BatchNorm out (affine off); {P['f']:,} params"),
    ('Decoder g', f"Conv1d 8→128→128→297 (kernel 5, 5, 1), GELU; {P['g']:,} params"),
    ('q0, q1', f"causal transformer AR mixture of Gaussians, {ar['mix']} components, rank {ar['rank']}; "
               f"{P['q0']:,} params each"),
    ('Loss (S2)', f"(1−λ)·D + λ·T + η·H,  η = {h['eta']},  T = −log max(ε, J1) − log max(ε, J0),  ε = {ar['eps']:g},"
                  f"  J cap {ar['jcap']:g}"),
    ('λ', f"0.8 or 0.25, ramped from 0 over the first {h['warm_epochs']} S2 epochs"),
    ('Inner loop  ★', f"{h['inner_q_steps']} Adam steps on q0, q1  →  1 Adam step on f, g   (baseline: 3)"),
    ('Optimiser', f"Adam, lr {h['lr']:g} for all parts, weight decay {ar['wd']}, dropout {ar['dropout']}, "
                  f"grad clip {h['grad_clip']}"),
    ('Batches', f"{h['batch_per_class']} normal + {h['batch_per_class']} faulty windows, "
                f"{h['iters_per_epoch']} iterations / epoch"),
    ('Stages', f"S0 {h['epochs']['s0']} (f,g on D)  |  S1 {h['epochs']['s1']} (q fit)  |  S2 {h['epochs']['s2']} (joint)"
               f"  |  S3 {h['epochs']['s3']} (q refit); stable cosine lr, best S2 epoch by val separation"),
    ('Detector', f"LLR s = log q1 − log q0, CUSUM; threshold from Algorithms 1–4 at α = {h['alpha']}"),
    ('F2 fine-tune', 'q only (f, g frozen), 20 epochs, lr 3e-4, margin 0.5, window-max hinge (peak 1, 200 steps), '
                     'keep best val DR'),
    ('Run', f"seed 0, {h['device']}, {RUNS[(0.8, '_in10')]['tr']['train_s'] / 60:.0f} min training "
            f"(wall clock, 3 jobs sharing the GPU; baseline {RUNS[(0.8, '')]['tr']['train_s'] / 60:.0f} min), peak GPU "
            f"{RUNS[(0.8, '_in10')]['tr']['config']['gpu_peak_mb']} MB"),
]
fig, ax = plt.subplots(figsize=(13.5, 6.6)); ax.axis('off')
ax.set_title('Recommended recipe: configuration of the "10 q steps" runs (only ★ differs from the baseline)',
             fontsize=12, loc='left')
for i, (k, v) in enumerate(rows):
    y = 1 - (i + 0.6) / len(rows)
    star = '★' in k
    if star:
        ax.add_patch(plt.Rectangle((0, y - 0.035), 1, 0.07, color='#fde0dd', transform=ax.transAxes, zorder=0))
    ax.text(0.01, y, k, fontsize=10.5, weight='bold', transform=ax.transAxes, va='center',
            color='#d62728' if star else 'k')
    ax.text(0.17, y, v, fontsize=10, transform=ax.transAxes, va='center')
fig.savefig(OUT / 'K4_config.png', dpi=140, bbox_inches='tight'); plt.close(fig)

# ---------------- markdown ----------------
L = ['# Key training-stability results (2026-12-16)', '',
     'd = 8, seed 0, one run per case (detection ±8 points). Only the important cases; all cases are in '
     'FIXES_20261215.md. Figures: figures/key_fixes/K1–K4.', '']
for lam in LAMS:
    L += [f'## λ = {lam}', '', '| case | verdict | MSE | DR no FT % | DR F2 % | delay F2 s | FAR F2 % | jumps | '
          'sd val loss | val J1 | val J0 | train min |', '|' + '---|' * 12]
    for c in cases(lam):
        s = ST[(lam, c)]
        L.append(f"| {CASES[c][0]} | {CASES[c][2]} | {s['mse']:.3f} | {s['dr']:.1f} | {s.get('dr2', np.nan):.1f} | "
                 f"{s.get('delay', np.nan):.1f} | {s.get('far', np.nan):.1f} | {s['jumps']} | {s['sd']:.2f} | "
                 f"{s['j1']:.2f} | {s['j0']:.2f} | {s['mins']:.0f} |")
    L.append('')
(R / 'KEY_FIXES_20261216.md').write_text('\n'.join(L), encoding='utf-8')
print('\n'.join(L))

# ---------------- K5: overall training curve, all 4 stages ----------------
SPAN = {'s0': 'S0: f,g on D', 's1': 'S1: fit q0,q1', 's2': 'S2: joint loss', 's3': 'S3: refit q'}
SC = {'s0': '#f4f4f4', 's1': '#e9f4ec', 's2': '#fdecea', 's3': '#e9f4ec'}
fig, axs = plt.subplots(2, 4, figsize=(17, 7.6), sharex=True)
for i, lam in enumerate(LAMS):
    for c in ('', '_in10'):
        if (lam, c) not in RUNS:
            continue
        log = [r for r in RUNS[(lam, c)]['tr']['log'] if r['stage'] in SPAN]
        x = np.arange(len(log)); col = CASES[c][1]; lab = CASES[c][0]
        for j, (k, ttl) in enumerate((('val_D', 'reconstruction D (solid val, dashed train)'),
                                      ('val_J', 'val J1: fault separation'), ('val_J0', 'val J0: normal separation'),
                                      ('val_loss', 'val loss (full objective)'))):
            axs[i, j].plot(x, [r[k] for r in log], color=col, lw=2, label=lab)
        for st in ('s0', 's2'):
            tr = [(n, r['D']) for n, r in enumerate(log) if r['stage'] == st]
            axs[i, 0].plot(*zip(*tr), color=col, lw=1, ls='--')
        b = [r for r in RUNS[(lam, c)]['tr']['log'] if r['stage'] == 's2_best']
        if b:
            e = 20 + b[0]['epoch']
            for a in axs[i]:
                a.axvline(e, color=col, lw=1, ls=':')
    s0 = [r['stage'] for r in RUNS[(lam, '')]['tr']['log'] if r['stage'] in SPAN]
    for a in axs[i]:
        for st in SPAN:
            idx = [n for n, s in enumerate(s0) if s == st]
            a.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color=SC[st], zorder=0)
        a.grid(alpha=0.3)
    for j in (1, 2):
        axs[i, j].axhline(0, color='k', lw=0.8)
    for j, ttl in enumerate(('reconstruction D (solid val, dashed train)', 'val J1: fault separation',
                             'val J0: normal separation', 'val loss (full objective)')):
        axs[i, j].set_title(f'λ = {lam}: {ttl}', fontsize=9.5)
    axs[i, 0].legend(fontsize=8, loc='upper right')
    for st in SPAN:
        idx = [n for n, s in enumerate(s0) if s == st]
        for a in axs[i]:
            a.text((idx[0] + idx[-1]) / 2, 0.02, SPAN[st].split(':')[0], transform=a.get_xaxis_transform(),
                   ha='center', va='bottom', fontsize=8.5, color='#555', weight='bold')
for a in axs[1]:
    a.set_xlabel('epoch (all stages)')
fig.suptitle('Whole training run, all stages: baseline (black) vs 10 q steps (red). Shading: grey S0, green S1/S3 '
             '(q only), red S2 (joint). Dotted line = S2 epoch kept.', fontsize=11)
fig.tight_layout(); fig.savefig(OUT / 'K5_full_training.png', dpi=130); plt.close(fig)

# ---------------- K6: the combined loss L = (1-λ)D + λT + ηH during training ----------------
fig, axs = plt.subplots(2, 3, figsize=(17, 8))
for i, lam in enumerate(LAMS):
    a = axs[i, 0]
    for c in ('', '_in10'):
        log = [r for r in RUNS[(lam, c)]['tr']['log'] if r['stage'] in SPAN]
        col = CASES[c][1]
        a.plot(np.arange(len(log)), [r['val_loss'] for r in log], color=col, lw=2, label=f'{CASES[c][0]}: val')
        for st in ('s0', 's2'):
            tr = [(n, r['loss']) for n, r in enumerate(log) if r['stage'] == st]
            a.plot(*zip(*tr), color=col, lw=1.2, ls='--', label=f'{CASES[c][0]}: train' if st == 's2' else None)
    st_ = [r['stage'] for r in RUNS[(lam, '')]['tr']['log'] if r['stage'] in SPAN]
    for st in SPAN:
        idx = [n for n, s in enumerate(st_) if s == st]
        a.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color=SC[st], zorder=0)
        a.text((idx[0] + idx[-1]) / 2, 0.02, st.upper(), transform=a.get_xaxis_transform(), ha='center',
               fontsize=8.5, color='#555', weight='bold')
    a.set_title(f'λ = {lam}: combined loss L, whole run', fontsize=10); a.set_xlabel('epoch (all stages)')
    a.legend(fontsize=7.5); a.grid(alpha=0.3)
    for j, c in enumerate(('', '_in10'), 1):
        a = axs[i, j]
        r = s2(RUNS[(lam, c)]['tr']); e = np.arange(len(r)); lm = np.array([x['lam'] for x in r])
        dD = (1 - lm) * np.array([x['D'] for x in r]); dT = lm * np.array([x['T'] for x in r])
        dH = 0.1 * np.array([x['H'] for x in r]); L = np.array([x['loss'] for x in r])
        a.plot(e, L, color='k', lw=2.6, label='L (train, as logged)')
        a.plot(e, dD, color='#1f77b4', lw=1.6, label='(1−λ)·D  reconstruction')
        a.plot(e, dT, color='#d62728', lw=1.6, label='λ·T  separation, −log J1 − log J0')
        a.plot(e, dH, color='#2ca02c', lw=1.6, label='η·H  entropy (η = 0.1)')
        a.plot(e, [x['val_loss'] for x in r], color='#7f7f7f', lw=1.4, ls=':', label='L (validation)')
        a.axhline(0, color='k', lw=0.6); a.axvspan(-0.5, h['warm_epochs'] - 0.5, color='#eeeeee', zorder=0)
        a.text(h['warm_epochs'] / 2 - 0.5, 0.97, 'λ ramp', transform=a.get_xaxis_transform(), ha='center',
               va='top', fontsize=8, color='#555')
        a.set_title(f'λ = {lam}: S2 loss split into its terms, {CASES[c][0]}', fontsize=9.5)
        a.set_xlabel('stage-2 epoch'); a.grid(alpha=0.3)
        if j == 1:
            a.legend(fontsize=7.5, loc='upper right')
    lo = min(axs[i, 1].get_ylim()[0], axs[i, 2].get_ylim()[0]); hi = max(axs[i, 1].get_ylim()[1], axs[i, 2].get_ylim()[1])
    axs[i, 1].set_ylim(lo, hi); axs[i, 2].set_ylim(lo, hi)
fig.suptitle('Combined loss L = (1−λ)·D + λ·T + η·H during training (S0 train loss = D only; S1/S3 train only q0, q1 on '
             'their own NLL)', fontsize=11)
fig.tight_layout(); fig.savefig(OUT / 'K6_combined_loss.png', dpi=130); plt.close(fig)

# check: logged loss = sum of the terms
for lam in LAMS:
    for c in ('', '_in10'):
        r = s2(RUNS[(lam, c)]['tr'])
        err = max(abs((1 - x['lam']) * x['D'] + x['lam'] * x['T'] + 0.1 * x['H'] - x['loss']) for x in r)
        print(f'K6 check λ={lam} {c or "base"}: max |terms − loss| = {err:.4f}')
