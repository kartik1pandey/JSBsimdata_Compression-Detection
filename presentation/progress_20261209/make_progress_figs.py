"""Explanation figures for the 9 Dec 2026 progress deck (all from saved results; nothing retrained).
  P1_valjump.png      validation loss jumps exactly when validation J1 crosses 0 (d = 64, lambda 0.8, seed 0)
  P2_recon.png        reconstruction D during joint training (S2) for each lambda, and the combined loss
  P3_ftrule.png       old fine-tune epoch rule vs validation detection rate per epoch (d = 8, lambda 0.8, seed 0)
  P4_normal_cusum.png CUSUM / threshold of the 140 validation normal flights, old fine-tune vs F2
    py make_progress_figs.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R, W = ROOT / 'results', ROOT / 'weights'
OUT = Path(__file__).resolve().parent / 'figs'
OUT.mkdir(parents=True, exist_ok=True)
T0 = 40
TAG = 'cae_etf_qtf_k{k}_lam{lam}_s0_hmog4r8_obn_jc5_st_j0_bm_do0.1_wd0.01_sep2'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})


def s2log(k, lam):
    m = json.loads((R / 'j0bm_grid' / f'{TAG.format(k=k, lam=lam)}.json').read_text())
    return [r for r in m['log'] if r.get('stage') == 's2']


# P1: validation jumps
L = s2log(64, '0.8')
ep = np.arange(len(L))
J = np.array([r['val_J'] for r in L])
vl = np.array([r['val_loss'] for r in L])
tl = np.array([r['loss'] for r in L])
fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True, dpi=150)
for a in axs:
    for e in ep[J <= 0]:
        a.axvspan(e - .5, e + .5, color='#fecaca', alpha=.6, lw=0)
axs[0].plot(ep, J, 'o-', color='#ea580c', lw=1.8)
axs[0].axhline(0, color='k', lw=1)
axs[0].set_ylabel('validation J1\n(fault separation)')
axs[1].plot(ep, vl, 's-', color='#2563eb', lw=1.8, label='validation loss')
axs[1].plot(ep, tl, 'o-', color='#dc2626', lw=1.8, label='training loss')
axs[1].set_ylabel('combined loss')
axs[1].set_xlabel('epoch of joint training (S2)')
axs[1].legend(loc='lower left', fontsize=9)
axs[0].set_title('Red bands: J1 ≤ 0, so −log max(ε, J1) jumps to its cap and the validation loss jumps up',
                 fontsize=10.5)
fig.tight_layout()
fig.savefig(OUT / 'P1_valjump.png', bbox_inches='tight')

# P2: reconstruction during S2
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150)
cm = plt.get_cmap('viridis')
lams = ['0.1', '0.25', '0.5', '0.8', '1']
for i, lam in enumerate(lams):
    L = s2log(8, lam)
    c = cm(i / (len(lams) - 1))
    axs[0].plot([r['D'] for r in L], color=c, lw=2, label=f'λ = {lam}')
    axs[1].plot([r['loss'] for r in L], color=c, lw=2, label=f'λ = {lam}')
axs[0].set_title('Reconstruction error D (training)')
axs[1].set_title('Combined loss (1 − λ)·D + λ·T + η·H (training)')
for a in axs:
    a.set_xlabel('epoch of joint training (S2)')
    a.grid(alpha=.3)
axs[0].set_ylabel('MSE / σ²')
axs[0].legend(fontsize=9)
fig.suptitle('d = 8, seed 0: D falls for small λ but rises for λ ≥ 0.5, while the combined loss falls for every λ',
             fontsize=11)
fig.tight_layout()
fig.savefig(OUT / 'P2_recon.png', bbox_inches='tight')

# P3: fine-tune epoch rule
live = R / 'ft2_j0bm' / 'live' / f"{TAG.format(k=8, lam='0.8')}_ft2_b1_m0.5_e20_kvaldr.jsonl"
rows = [json.loads(x) for x in live.read_text().splitlines()[1:]]
e = np.array([r['epoch'] for r in rows])
crit = np.array([r['crit'] for r in rows])
vdr = 100 * np.array([r['val_DR'] for r in rows])
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), dpi=150)
axs[0].plot(e, crit, 'o-', color='#f59e0b', lw=2)
axs[0].plot(e[0], crit[0], 'o', ms=14, mfc='none', mec='#b91c1c', mew=2.5)
axs[0].annotate('highest = epoch −1\n(model before fine-tune)\nold rule keeps this one', (e[0], crit[0]),
                xytext=(3, 1.15), fontsize=9.5, color='#b91c1c', arrowprops=dict(arrowstyle='->', color='#b91c1c'))
axs[0].set_title('Old rule: min(−mean s normal, mean s faulty)')
axs[0].axhline(0.5, color='#64748b', ls=':', lw=1.2)
axs[0].text(19, 0.53, 'hinge stops at margin 0.5', ha='right', fontsize=8.5, color='#64748b')
axs[1].plot(e, vdr, 'D-', color='#2563eb', lw=2)
k = int(np.argmax(vdr))
axs[1].plot(e[k], vdr[k], 'o', ms=14, mfc='none', mec='#15803d', mew=2.5)
axs[1].annotate(f'new rule keeps epoch {e[k]}\n(validation DR {vdr[k]:.1f} %)', (e[k], vdr[k]), xytext=(9, 55),
                fontsize=9.5, color='#15803d', arrowprops=dict(arrowstyle='->', color='#15803d'))
axs[1].set_title('New rule: detection rate on validation flights')
axs[1].set_ylabel('%')
for a in axs:
    a.set_xlabel('fine-tune epoch (−1 = before fine-tune)')
    a.grid(alpha=.3)
fig.suptitle('d = 8, λ = 0.8, seed 0. Test DR: old rule 41.4 %, new rule 78.6 % (validation and test agree within ~3 points)',
             fontsize=11)
fig.tight_layout()
fig.savefig(OUT / 'P3_ftrule.png', bbox_inches='tight')


# P4: normal-flight CUSUM paths
def cus(s):
    Wt = np.zeros_like(s)
    w = np.zeros(len(s))
    for t in range(T0 + 1, s.shape[1]):
        w = np.maximum(0, w + s[:, t])
        Wt[:, t] = w
    return Wt


def thr(s):
    M = np.sort(cus(s).max(1))
    return M[int(np.ceil((len(M) + 1) * 0.95)) - 1]


src = TAG.format(k=8, lam='0.8')
files = [('Old fine-tune (last epoch)', W / 'ckpt_ftj0bm' / f'{src}_ft_b1_m0.5_e10_last_llr.npz'),
         ('F2: + hinge on worst 50 s window', W / 'ckpt_ft2j0bm' / f'{src}_ft2_b1_m0.5_e20_kvaldr_p1w200_llr.npz')]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150, sharey=True)
t = np.arange(1199) / 4
for a, (name, f) in zip(axs, files):
    s = np.load(f)['val_normal']
    h = thr(s)
    Wn = cus(s) / h
    top = np.argsort(-Wn.max(1))[:7]
    for j in range(len(Wn)):
        a.plot(t, Wn[j], color='#ef4444' if j in top else '#94a3b8', lw=1.3 if j in top else .6,
               alpha=.95 if j in top else .5)
    a.axhline(1, color='k', ls='--', lw=1.4)
    a.text(2, 1.05, 'threshold h (5 % false alarms)', fontsize=9)
    a.set_title(f'{name}\nh = {h:.0f}', fontsize=10.5)
    a.set_xlabel('flight time (s)')
    a.set_ylim(0, 3.2)
    a.grid(alpha=.3)
axs[0].set_ylabel('CUSUM / h   (normal flights, no fault)')
fig.suptitle('Red = the 7 normal flights with the highest peaks: a few long positive stretches decide h. '
             'F2 penalises such stretches, so h is 2.5x lower and a fault reaches it sooner.', fontsize=10.5)
fig.tight_layout()
fig.savefig(OUT / 'P4_normal_cusum.png', bbox_inches='tight')
print('ok')
