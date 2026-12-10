"""E6: q0/q1 fine-tune with frozen encoder + decoder, d = 8, lambda = 0.5 (read from calib*.json and results/ft)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C = json.loads(Path('results/calib/calib.json').read_text())
C.update(json.loads(Path('results/calib/calib_ft.json').read_text()))
B = 'cae_etf_qtf_k8_lam0.5_s0_hmog4r8_obn_jc5_st_do0.1_wd0.01'
FT = '_ft_b1_m0.5_e10'
RUNS = [('reg.\nS2 sel.', f'qcd_spec_ckpt_reg/{B}_sep'),
        ('+ fine-tune\nbest ep.', f'qcd_spec_ckpt_ft/{B}_sep{FT}'),
        ('+ fine-tune\nlast ep.', f'qcd_spec_ckpt_ft/{B}_sep{FT}_last'),
        ('reg.\nS2+S3 sel.', f'qcd_spec_ckpt_reg/{B}_sep2'),
        ('+ fine-tune\nbest ep.', f'qcd_spec_ckpt_ft/{B}_sep2{FT}'),
        ('+ fine-tune\nlast ep.', f'qcd_spec_ckpt_ft/{B}_sep2{FT}_last'),
        ('uncom-\npressed', 'ckpt_mog/raw_qtf_s0_hmog4r8')]
LO, HI = -2.0, 1.0

fig, ax = plt.subplots(1, 4, figsize=(24, 5.2))
for i, (name, key) in enumerate(RUNS):
    c = C[key]
    h = c['0.05']['h']
    ok = c['alg1_ok']
    col = '#16a34a' if ok else '#dc2626'
    m = c['mean_s_val']
    ax[0].bar(i, min(max(m, LO), HI), color=col, hatch='//' if 'ft' in key else None, edgecolor='white')
    y = min(max(m, LO + 0.25), HI - 0.2)
    ax[0].text(i, y + (0.04 if m > 0 else -0.04), f'{m:+.2f}' + (' (off scale)' if m > HI or m < LO else ''),
               ha='center', va='bottom' if m > 0 else 'top', fontsize=8.5, fontweight='bold')
    ax[1].bar(i, 100 * h['DR'], color=col, alpha=1 if ok else .45, hatch='//' if 'ft' in key else None,
              edgecolor='white')
    lab = f"{100 * h['DR']:.1f} %" + ('' if ok else '\n(not valid)') + \
        (f"\nmed {h['med']:.0f} s" if h.get('med') is not None else '')
    ax[1].text(i, 100 * h['DR'] + 1, lab, ha='center', fontsize=8.5)
    lo, hi = h['FAR_test_lo'], h['FAR_test_hi']
    ax[2].errorbar(i, 100 * h['FAR_test'], yerr=[[100 * (h['FAR_test'] - lo)], [100 * (hi - h['FAR_test'])]],
                   fmt='o', color=col, ms=8, capsize=5)
for a in ax[:3]:
    a.set_xticks(range(len(RUNS)))
    a.set_xticklabels([r[0] for r in RUNS], fontsize=7.5)
    a.grid(alpha=.3, axis='y')
ax[0].axhline(0, color='k', lw=1)
ax[0].set_ylim(LO, HI)
ax[0].set_title('Algorithm 1: mean score on normal val flights\n(must be < 0; green = pass)', fontsize=10)
ax[1].set_ylim(0, 85)
ax[1].set_title('Detection rate on 140 test fault flights\n(med = median delay)', fontsize=10)
ax[1].set_ylabel('%')
ax[2].axhline(5, ls='--', color='0.4', lw=1)
ax[2].set_title('Test false-alarm rate, 140 held-out normals\n(95 % Clopper-Pearson; target α = 5 %)', fontsize=10)
ax[2].set_ylabel('%')
# panel 4: mean score per fine-tune epoch on validation flights
for sfx, ls in (('_sep', '-'), ('_sep2', '--')):
    lg = json.loads(Path(f'results/ft/{B}{sfx}{FT}.json').read_text())
    ep = [r['epoch'] for r in lg['log']]
    ax[3].plot(ep, [r['E_s_n'] for r in lg['log']], ls, color='#2563eb', marker='o', ms=4,
               label=f'normal val, start {sfx[1:]}')
    ax[3].plot(ep, [r['E_s_a'] for r in lg['log']], ls, color='#ea580c', marker='o', ms=4,
               label=f'abnormal val, start {sfx[1:]}')
    ax[3].axvline(lg['kept']['epoch'], color='0.6', lw=1, ls=':')
ax[3].axhline(0, color='k', lw=1)
ax[3].set_xlabel('fine-tune epoch (−1 = before)')
ax[3].set_ylabel('mean score s_t')
ax[3].set_title('Mean score during the fine-tune\n(want normal < 0, abnormal > 0; dotted = kept epoch)', fontsize=10)
ax[3].legend(fontsize=7.5)
ax[3].grid(alpha=.3)
fig.suptitle('d = 8, λ = 0.5, spec score, α = 0.05: fine-tune q0, q1 with encoder + decoder frozen '
             '(loss = NLL + hinge pushing each normal flight\'s mean score < −0.5 and each abnormal > +0.5); '
             'hatched = fine-tuned', y=1.0, fontsize=10.5)
fig.tight_layout()
fig.savefig('docs/figs/email/E6_q_finetune_d8_lam0.5.png', dpi=140, bbox_inches='tight')
print('ok')
