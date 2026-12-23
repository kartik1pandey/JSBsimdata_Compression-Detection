"""Learning-rate study vs '10 q steps' (2026-12-16). Writes figures/key_fixes/K7_lr_results.png,
K8_why_inner_steps.png and reports/Training_Fix_Report.pdf (uses K1, K5, K6 from make_key_figs.py).
Toy panel in K8 is an exact formula for a quadratic inner problem, labelled as such.   py make_lr_report.py"""
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R, FIG = ROOT / 'results', ROOT / 'figures' / 'key_fixes'
REP = ROOT / 'reports'; REP.mkdir(exist_ok=True)
pat = re.compile(r'_k8_lam([\d.]+)_s0_hmog4r8_obn_jc5_st_j0_bm_do0\.1_wd0\.01_sep2(?P<cfg>(?:_(?!ft2)[^_]+)*)(?P<ft>_ft2.*)?$')

LR = {  # suffix -> (lr f,g, lr q, label)
    '': (1e-3, 1e-3, 'baseline 1e-3 / 1e-3'),
    '_lrf0.0003q0.001': (3e-4, 1e-3, '3e-4 / 1e-3'),
    '_lrf0.0001q0.0001': (1e-4, 1e-4, '1e-4 / 1e-4'),
    '_lrf0.0001q0.001': (1e-4, 1e-3, '1e-4 / 1e-3'),
    '_lrf0.0001q0.001_e260': (1e-4, 1e-3, '1e-4 / 1e-3, 60 ep'),
    '_lrf1e-05q1e-05': (1e-5, 1e-5, '1e-5 / 1e-5'),
    '_lrf1e-05q0.0001': (1e-5, 1e-4, '1e-5 / 1e-4'),
    '_lrf1e-05q0.001': (1e-5, 1e-3, '1e-5 / 1e-3'),
    '_in10': (1e-3, 1e-3, '10 q steps (1e-3 / 1e-3)'),
}
RUNS = {}
for folder in ('j0bm_grid', 'alpha', 'fixes', 'ft2_j0bm', 'ft2_alpha', 'ft2_fixes'):
    for f in glob.glob(str(R / folder / '*.json')):
        m = pat.search(Path(f).stem)
        if not m or (m['ft'] and not m['ft'].endswith('_kvaldr_p1w200')) or (m['cfg'] or '') not in LR:
            continue
        RUNS.setdefault((float(m[1]), m['cfg'] or ''), {})['F2' if m['ft'] else 'tr'] = json.loads(Path(f).read_text())
RUNS = {k: v for k, v in RUNS.items() if 'tr' in v and 'F2' in v}
LAMS = (0.8, 0.25)


def st(v):
    r = [x for x in v['tr']['log'] if x.get('stage') == 's2']
    vj, vj0, vl = (np.array([x[k] for x in r]) for k in ('val_J', 'val_J0', 'val_loss'))
    tl = np.array([x['loss'] for x in r])
    return dict(mse=v['tr']['D_test_normal'], dr=100 * v['tr']['detect']['DR'], dr2=100 * v['F2']['detect']['DR'],
                far=100 * v['F2']['FA_test_normal'], delay=v['F2']['detect']['ADD_median_s'] or np.nan,
                jumps=int(((vj <= 0) | (vj0 <= 0)).sum()), j1=float(vj[-5:].mean()),
                gap=float(vl[-5:].mean() - tl[-5:].mean()))


S = {k: st(v) for k, v in RUNS.items()}


def col(c):
    if c == '_in10':
        return '#d62728'
    if c == '':
        return '#000000'
    return {1e-5: '#9ecae1', 1e-4: '#3182bd', 3e-4: '#08519c'}[LR[c][0]]


# ---------------- K7: learning-rate results ----------------
fig, axs = plt.subplots(2, 2, figsize=(15, 9.5), gridspec_kw=dict(width_ratios=[1.35, 1]))
for i, lam in enumerate(LAMS):
    cs = [c for c in LR if (lam, c) in S]
    y = np.arange(len(cs))[::-1]
    a = axs[i, 0]
    a.barh(y + 0.2, [S[(lam, c)]['dr'] for c in cs], 0.38, color=[col(c) for c in cs], alpha=0.4)
    a.barh(y - 0.2, [S[(lam, c)]['dr2'] for c in cs], 0.38, color=[col(c) for c in cs])
    for yy, c in zip(y, cs):
        a.text(S[(lam, c)]['dr'] + 0.8, yy + 0.2, f"{S[(lam, c)]['dr']:.1f}", va='center', fontsize=8)
        a.text(S[(lam, c)]['dr2'] + 0.8, yy - 0.2, f"{S[(lam, c)]['dr2']:.1f}   ({S[(lam, c)]['jumps']} jumps)",
               va='center', fontsize=8, weight='bold')
    a.set_yticks(y); a.set_yticklabels([LR[c][2] for c in cs], fontsize=9.5); a.set_xlim(0, 105)
    a.set_title(f'λ = {lam}: detection rate %  (light = no fine-tune, dark = after F2)   lr f,g / lr q', fontsize=10)
    a.grid(axis='x', alpha=0.3)
    a = axs[i, 1]
    for c in cs:
        s = S[(lam, c)]
        a.scatter(s['jumps'], s['dr2'], s=140, color=col(c), edgecolor='k', zorder=3)
        a.annotate(LR[c][2], (s['jumps'], s['dr2']), xytext=(6, 4), textcoords='offset points', fontsize=8)
    a.set_xlabel('jumps in 30 S2 epochs (lower = more stable)'); a.set_ylabel('detection after F2 %')
    a.set_title(f'λ = {lam}: stability vs detection (want top-left)', fontsize=10); a.grid(alpha=0.3)
    a.set_xlim(-1.5, max(S[(lam, c)]['jumps'] for c in cs) + 6)
fig.suptitle('Your idea (different learning rates for encoder f,g and q) vs 10 q steps — seed 0, d = 8, one run each '
             '(detection ±8 points)', fontsize=11.5)
fig.tight_layout(); fig.savefig(FIG / 'K7_lr_results.png', dpi=130); plt.close(fig)


# ---------------- K9: combined loss per learning-rate setting (small multiples) ----------------
ORDER = ['', '_lrf0.0003q0.001', '_lrf0.0001q0.0001', '_lrf0.0001q0.001', '_lrf0.0001q0.001_e260',
         '_lrf1e-05q1e-05', '_lrf1e-05q0.0001', '_lrf1e-05q0.001', '_in10']
for lam in LAMS:
    cs = [c for c in ORDER if (lam, c) in RUNS]
    nc = 3; nr = int(np.ceil(len(cs) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(15, 3.6 * nr + 0.8), sharey=True, squeeze=False)
    base = [x for x in RUNS[(lam, '')]['tr']['log'] if x.get('stage') == 's2']
    allv = []
    for a, c in zip(axs.flat, cs):
        r = [x for x in RUNS[(lam, c)]['tr']['log'] if x.get('stage') == 's2']
        e = np.arange(len(r)); tl = [x['loss'] for x in r]; vl = [x['val_loss'] for x in r]; allv += tl + vl
        if c != '':
            a.plot([x['loss'] for x in base], color='#bbbbbb', lw=1.3, label='baseline train')
        a.plot(e, tl, color=col(c), lw=2.4, label='train L')
        a.plot(e, vl, color=col(c), lw=1.6, ls='--', label='val L')
        for n, x in enumerate(r):
            if x['val_J'] <= 0 or x['val_J0'] <= 0:
                a.axvspan(n - 0.5, n + 0.5, color='#d62728', alpha=0.15, lw=0)
        s_ = S[(lam, c)]
        a.set_title(LR[c][2] if c == '_in10' else f"lr f,g / q = {LR[c][2]}", fontsize=10.5, weight='bold' if c in ('', '_in10') else 'normal',
                    color='#d62728' if c == '_in10' else 'k')
        a.text(0.98, 0.95, f"jumps {s_['jumps']}\nDR F2 {s_['dr2']:.1f} %\nDR no FT {s_['dr']:.1f} %", transform=a.transAxes,
               ha='right', va='top', fontsize=9, bbox=dict(fc='w', ec='#aaa', alpha=0.9))
        a.axhline(0, color='k', lw=0.6); a.grid(alpha=0.3); a.set_xlabel('stage-2 epoch', fontsize=9)
    for a in axs.flat[len(cs):]:
        a.axis('off')
    axs.flat[1].legend(fontsize=8.5, loc='lower left')
    lo, hi = np.percentile(allv, 0.5), np.percentile(allv, 99.5)
    top = min(hi, 3.5) + 0.3
    for a, c in zip(axs.flat, cs):
        a.set_ylim(lo - 0.2, top)
        r = [x for x in RUNS[(lam, c)]['tr']['log'] if x.get('stage') == 's2']
        mx = max(max(x['loss'], x['val_loss']) for x in r)
        if mx > top:
            a.text(0.5, 0.97, f'↑ off scale, max {mx:.1f}', transform=a.transAxes, ha='center', va='top', fontsize=9,
                   color='#d62728', weight='bold')
    fig.suptitle(f'λ = {lam}: combined loss L = (1−λ)D + λT + ηH during stage 2, one panel per learning-rate setting '
                 '(solid train, dashed val, grey = baseline train, red bands = jumps)', fontsize=11.5)
    fig.tight_layout(); fig.savefig(FIG / f'K9_lr_loss_lam{lam:g}.png', dpi=130); plt.close(fig)

# ---------------- K8: why inner steps work ----------------
fig = plt.figure(figsize=(13, 11))
ax = fig.add_axes([0.01, 0.47, 0.98, 0.5]); ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis('off')
ax.set_title('Our training is a two-level (bilevel) problem', fontsize=14, loc='left')


def box(x, y, w, h, t, c, fs=12.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.15', fc=c, ec='k', lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs)


box(0.2, 4.4, 4.4, 1.8, 'INNER (fast): q0, q1\nq*(f) = argmin NLL of the codes z = f(x)\n(z detached: pure density fit)',
    '#dcefe4')
box(5.3, 4.4, 4.5, 1.8, 'OUTER (slow): encoder f, decoder g\nmin (1−λ)D + λT(f, q) + ηH\nq frozen (stop-gradient)',
    '#cfe0f5')
ax.add_patch(FancyArrowPatch((4.6, 5.6), (5.3, 5.6), arrowstyle='->', mutation_scale=15))
ax.add_patch(FancyArrowPatch((5.3, 4.9), (4.6, 4.9), arrowstyle='->', mutation_scale=15))
ax.text(4.95, 5.75, 'q', ha='center', fontsize=9); ax.text(4.95, 4.55, 'z moves', ha='center', fontsize=11)
ax.text(0.2, 3.85, 'The T gradient for f is only right if q = q*(f). Every f step moves the codes, so q*(f) moves.',
        fontsize=12)
box(0.2, 1.9, 4.7, 1.6, 'Your idea: lr(f) small\nf moves less per step → q keeps up\nBUT f also learns less per epoch',
    '#eeeeee')
box(5.1, 1.9, 4.7, 1.6, '10 q steps per f step\nq gets 10 updates per f update\nf keeps full lr → learns at full speed',
    '#fde0dd')
ax.text(0.2, 1.35, 'Both make q "fast" and f "slow" (two timescales). Only the step count does it without slowing f.',
        fontsize=12, weight='bold')
ax.text(0.2, 0.55, 'Same pattern: WGAN (5 critic steps / generator step), TTUR for GANs, TD3 (critic before actor),\n'
        'bilevel optimisation with K inner steps, two-timescale stochastic approximation (Borkar).', fontsize=11.5,
        color='#333')

# toy: exact steady-state lag for a quadratic inner problem
a = fig.add_axes([0.07, 0.06, 0.4, 0.33])
eta = 0.1; ks = np.arange(1, 21)
lag = lambda k, v=1.0: v * (1 - eta) ** k / (1 - (1 - eta) ** k)
a.plot(ks, lag(ks), 'k-', lw=2)
for k, c in ((3, '#000000'), (10, '#d62728')):
    a.scatter(k, lag(k), s=90, color=c, zorder=3); a.annotate(f'k = {k}: lag {lag(k):.2f}·v', (k, lag(k)),
                                                             xytext=(8, 6), textcoords='offset points', fontsize=9)
a.set_yscale('log'); a.set_xlabel('q steps per f step, k'); a.set_ylabel('steady lag |q − q*(f)|  (units of v)')
a.set_title('Toy (exact): q tracks a target\nmoving v per f step, q step size 0.1', fontsize=12); a.grid(alpha=0.3)
a.text(0.97, 0.97, 'lag = v·(1−η)^k / (1 − (1−η)^k)', transform=a.transAxes, ha='right', va='top', fontsize=11,
       bbox=dict(fc='w', ec='#aaa'))

a = fig.add_axes([0.57, 0.06, 0.4, 0.33])
opts = [('baseline\nk=3, lr f 1x', lag(3), 1.0, '#000000'), ('your idea\nk=3, lr f 0.1x', lag(3, 0.1), 0.1, '#3182bd'),
        ('10 q steps\nk=10, lr f 1x', lag(10), 1.0, '#d62728')]
xx = np.arange(3)
a.bar(xx - 0.2, [o[1] for o in opts], 0.38, color=[o[3] for o in opts], alpha=0.45, label='q lag (lower = better)')
a.bar(xx + 0.2, [o[2] for o in opts], 0.38, color=[o[3] for o in opts], label='f progress / step (higher = better)')
for x_, o in zip(xx, opts):
    a.text(x_ - 0.2, o[1], f'{o[1]:.2f}', ha='center', va='bottom', fontsize=11)
    a.text(x_ + 0.2, o[2], f'{o[2]:.1f}', ha='center', va='bottom', fontsize=11, weight='bold')
a.set_xticks(xx); a.set_xticklabels([o[0] for o in opts], fontsize=11); a.legend(fontsize=10, loc='upper center')
a.set_ylim(0, 3.3); a.set_title('Toy: lag vs progress\n(v = f step size)', fontsize=12); a.grid(axis='y', alpha=0.3)
fig.savefig(FIG / 'K8_why_inner_steps.png', dpi=140); plt.close(fig)

# ---------------- PDF ----------------
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
pdfmetrics.registerFont(TTFont('Ar', 'C:/Windows/Fonts/arial.ttf'))
pdfmetrics.registerFont(TTFont('ArB', 'C:/Windows/Fonts/arialbd.ttf'))
addMapping('Ar', 0, 0, 'Ar'); addMapping('Ar', 1, 0, 'ArB'); addMapping('Ar', 0, 1, 'Ar'); addMapping('Ar', 1, 1, 'ArB')
ss = getSampleStyleSheet()
H1 = ParagraphStyle('h1', parent=ss['Title'], fontName='ArB', fontSize=17, spaceAfter=4)
H2 = ParagraphStyle('h2', parent=ss['Heading2'], fontName='ArB', fontSize=12.5, spaceBefore=8, spaceAfter=3)
P = ParagraphStyle('p', parent=ss['BodyText'], fontName='Ar', fontSize=9.8, leading=13.2)
B = ParagraphStyle('b', parent=P, leftIndent=12, bulletIndent=2)
SM = ParagraphStyle('s', parent=P, fontSize=8.3, leading=11, textColor=colors.HexColor('#444444'))
W = 18 * cm


def img(name, w=W):
    from PIL import Image as PI
    iw, ih = PI.open(FIG / name).size
    return Image(str(FIG / name), width=w, height=w * ih / iw)


def table(lam):
    rows = [['lr f,g / lr q', 'MSE', 'DR no FT %', 'DR F2 %', 'delay s', 'FAR %', 'jumps', 'val J1']]
    for c in LR:
        if (lam, c) in S:
            s = S[(lam, c)]
            rows.append([LR[c][2], f"{s['mse']:.3f}", f"{s['dr']:.1f}", f"{s['dr2']:.1f}", f"{s['delay']:.1f}",
                         f"{s['far']:.1f}", str(s['jumps']), f"{s['j1']:.2f}"])
    t = Table(rows, colWidths=[4.6 * cm] + [1.75 * cm] * 7)
    sty = [('FONT', (0, 0), (-1, -1), 'Ar', 8.3), ('FONT', (0, 0), (-1, 0), 'ArB', 8.3),
           ('GRID', (0, 0), (-1, -1), 0.3, colors.grey), ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eef7')),
           ('ALIGN', (1, 0), (-1, -1), 'CENTER')]
    for r_, row in enumerate(rows):
        if row[0].startswith('10 q'):
            sty.append(('BACKGROUND', (0, r_), (-1, r_), colors.HexColor('#fde0dd')))
            sty.append(('FONT', (0, r_), (-1, r_), 'ArB', 8.3))
    t.setStyle(TableStyle(sty))
    return t


s8b, s8i = S[(0.8, '')], S[(0.8, '_in10')]
story = [
    Paragraph('Fixing stage-2 training: learning rates vs 10 q steps', H1),
    Paragraph('d = 8, seed 0, one run per case (detection ±8 points). Loss L = (1−λ)D + λT + ηH, T = −log max(ε, J1) '
              '− log max(ε, J0). "jumps" = S2 epochs with val J1 ≤ 0 or val J0 ≤ 0. "val−train gap" = val loss − train '
              'loss, last 5 S2 epochs (near 0 = what was learned holds on new data).', SM),
    Paragraph('1. Results: different learning rates for encoder (f, g) and q', H2),
    Paragraph('<b>λ = 0.8</b>', P), table(0.8), Spacer(1, 5),
    Paragraph('<b>λ = 0.25</b>', P), table(0.25), Spacer(1, 6),
    img('K7_lr_results.png', 17 * cm),
    PageBreak(),
    Paragraph('How each learning rate changes the loss during training', H2),
    Paragraph('One panel per setting, same y-axis. Solid = training loss, dashed = validation loss, grey = baseline '
              'training loss for comparison, red bands = jumps (val J1 or J0 ≤ 0).', SM),
    img('K9_lr_loss_lam0.8.png', 18 * cm), img('K9_lr_loss_lam0.25.png', 18 * cm),
    PageBreak(),
    Paragraph('2. Problems with the learning-rate approach', H2),
    Paragraph('It does make training stable: with lr(f,g) ≤ 1e-4 there are 0 jumps at both λ. But:', P),
    Paragraph('<b>It slows all of the encoder\'s learning, not only the unstable part.</b> Detection after F2 falls to '
              '40–69 % at λ 0.8 (baseline 77.9 %) and 40–60 % at λ 0.25 (baseline 67.1 %).', B, bulletText='•'),
    Paragraph('<b>More epochs do not make up for it.</b> lr 1e-4 with 60 S2 epochs instead of 30 still gives 66.4 % '
              '(30 epochs: 67.1 %).', B, bulletText='•'),
    Paragraph('<b>Too slow and the codes barely move from stage 1.</b> lr 1e-5: no-fine-tune detection 14–28 %, val '
              'J0 only 0.1–0.4 vs 2.3 for the baseline, and the training loss rises instead of falling.', B,
              bulletText='•'),
    Paragraph('<b>Raising lr(q) alone does not fix it.</b> At lr(f,g) 1e-5, lr(q) 1e-3 gave the largest validation '
              'swings of all runs (sd 1.23); q steps that are too large are noisy.', B, bulletText='•'),
    Paragraph('<b>There is a narrow window.</b> 3e-4 for f,g is already unstable again (15–18 jumps, J1 below 0 at '
              'λ 0.8). One extra hyperparameter that must be tuned per λ.', B, bulletText='•'),
    Paragraph('<b>Its one gain is reconstruction:</b> MSE 0.12–0.19 vs 0.34 at λ 0.8, because a slower encoder stays '
              'closer to the stage-0 autoencoder.', B, bulletText='•'),
    Paragraph('3. The fix that worked: 10 q steps per encoder step', H2),
    Paragraph('Same learning rate (1e-3) everywhere. In every stage-2 iteration q0, q1 take 10 Adam steps on their NLL, '
              'then f, g take 1 step on the combined loss (baseline: 3 q steps). Nothing else changes.', P),
    Paragraph('<b>Why it works.</b> Training is bilevel: q0, q1 are fitted to the codes (inner problem, z detached), '
              'and the encoder uses their log-likelihood ratio to compute J (outer problem, q frozen). That gradient is '
              'only correct when q is close to its best fit q*(f) for the current codes. Each encoder step moves the '
              'codes and so moves q*(f); if q lags, f follows a wrong J, overshoots, and J1 or J0 drop below 0 '
              '(the jumps). In the toy (bottom panels, exact formula for a quadratic inner problem with step size 0.1), '
              f'going from 3 to 10 q steps cuts the lag about 5× ({lag(3):.2f}v → {lag(10):.2f}v) while f keeps full '
              'speed. Shrinking lr(f) 10× also cuts the lag, but f then makes 10× less progress per step: exactly the '
              'under-learning seen in section 1.', P),
    img('K8_why_inner_steps.png', 14 * cm),
    PageBreak(),
    Paragraph('4. Evidence in our runs', H2),
    Paragraph(f'λ = 0.8: no-fine-tune detection {s8b["dr"]:.1f} → {s8i["dr"]:.1f} %, after F2 {s8b["dr2"]:.1f} → '
              f'{s8i["dr2"]:.1f} %, jumps {s8b["jumps"]} → {s8i["jumps"]}, val−train gap {s8b["gap"]:.2f} → '
              f'{s8i["gap"]:.2f}. λ = 0.25: jumps {S[(0.25, "")]["jumps"]} → {S[(0.25, "_in10")]["jumps"]}, '
              f'false alarms {S[(0.25, "")]["far"]:.1f} → {S[(0.25, "_in10")]["far"]:.1f} %, val−train gap '
              f'{S[(0.25, "")]["gap"]:.2f} → {S[(0.25, "_in10")]["gap"]:.2f}. Stages S0, S1 are identical in both '
              'runs; the whole difference appears in S2.', P),
    img('K1_how_it_works.png', 17 * cm),
    img('K6_combined_loss.png', 17 * cm),
    Paragraph('Not measured directly: the lag of q behind q*(f) is not logged; the evidence above is indirect (jumps, '
              'J1, val−train gap).', SM),
    Paragraph('5. Where this is already used', H2),
    Paragraph('The same structure (a model that must be fitted to the current representation before that '
              'representation is updated through it) appears in several well-known methods, all of which use '
              'extra inner steps or a faster timescale for the inner model:', P),
    Paragraph('<b>GANs, original algorithm</b> (Goodfellow et al., NeurIPS 2014): k discriminator steps per generator '
              'step.', B, bulletText='•'),
    Paragraph('<b>Wasserstein GAN</b> (Arjovsky, Chintala, Bottou, ICML 2017) and <b>WGAN-GP</b> (Gulrajani et al., '
              'NeurIPS 2017): 5 critic steps per generator step, because the generator gradient is only meaningful '
              'when the critic is near its optimum.', B, bulletText='•'),
    Paragraph('<b>TTUR</b> (Heusel et al., NeurIPS 2017): different learning rates for discriminator and generator, '
              'with a convergence proof to a local Nash equilibrium — the learning-rate form of your idea.', B,
              bulletText='•'),
    Paragraph('<b>Two-timescale stochastic approximation</b> (Borkar, Systems &amp; Control Letters 1997): if one '
              'variable is updated on a faster timescale, the slow one sees it at its equilibrium; the basis of the '
              'TTUR proof. Also <b>actor-critic</b> (Konda &amp; Tsitsiklis, NeurIPS 1999).', B, bulletText='•'),
    Paragraph('<b>TD3</b> (Fujimoto, van Hoof, Meger, ICML 2018): the policy is updated only every 2 critic updates, '
              'so it follows a more accurate critic.', B, bulletText='•'),
    Paragraph('<b>Bilevel optimisation</b> (e.g. Franceschi et al., ICML 2018; Ji, Yang, Liang, ICML 2021): the outer '
              'gradient is approximated after K inner steps; the error shrinks as K grows.', B, bulletText='•'),
    Paragraph('6. How this fits the non-convexity result', H2),
    Paragraph('We proved L is not convex (component swap in q, hidden-unit swap in the decoder). So no method gives a '
              'global-minimum guarantee, and "SGD should reach the minimum on its own" cannot hold in general. '
              'What the two-timescale theory above does give is convergence to a <i>local</i> stationary point of the '
              'bilevel problem, provided the inner model q stays near its fit q*(f). With 3 q steps that condition '
              'was violated (jumps); with 10 it holds well enough in practice. This also explains why fine-tuning '
              'was needed before: it refits q to the final codes, which 10 q steps now largely does during training '
              f'(no-fine-tune detection at λ 0.8: {s8b["dr"]:.1f} → {s8i["dr"]:.1f} %).', P),
    Paragraph('7. Next', H2),
    Paragraph('Confirm on 3 seeds (10 q steps, optionally + batch 16) before using it as the default recipe.', P),
]
doc = SimpleDocTemplate(str(REP / 'Training_Fix_Report.pdf'), pagesize=A4, leftMargin=1.5 * cm,
                        rightMargin=1.5 * cm, topMargin=1.3 * cm, bottomMargin=1.3 * cm)
doc.build(story)
print('wrote', REP / 'Training_Fix_Report.pdf')
for lam in LAMS:
    for c in LR:
        if (lam, c) in S:
            print(lam, LR[c][2], {k: round(v, 2) for k, v in S[(lam, c)].items()})
