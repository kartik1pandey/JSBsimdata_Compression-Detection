"""E5: d = 8, lambda = 0.5 - what each fix did, spec score, alpha = 0.05 (read from calib.json only)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C = json.loads(Path('results/calib/calib.json').read_text())
B = 'cae_etf_qtf_k8_lam0.5_s0_hmog4r8_obn_jc5_st'
RUNS = [('stable', f'ckpt_stable/{B}'),
        ('symmetric\nJ', f'ckpt_jsym/{B}_js'),
        ('reg.\nS2 sel.', f'qcd_spec_ckpt_reg/{B}_do0.1_wd0.01_sep'),
        ('reg.\nS2 + S3 sel.', f'qcd_spec_ckpt_reg/{B}_do0.1_wd0.01_sep2'),
        ('uncom-\npressed', 'ckpt_mog/raw_qtf_s0_hmog4r8')]
LO, HI = -1.5, 1.0                                   # y-range of the Algorithm 1 panel

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for i, (name, key) in enumerate(RUNS):
    c = C[key]
    h = c['0.05']['h']
    ok = c['alg1_ok']
    col = '#16a34a' if ok else '#dc2626'
    m = c['mean_s_val']
    ax[0].bar(i, min(max(m, LO), HI), color=col)
    y = min(max(m, LO + 0.2), HI - 0.2)              # label inside the axes, also for off-scale bars
    ax[0].text(i, y + (0.04 if m > 0 else -0.04), f'{m:+.2f}' + (' (off scale)' if m > HI or m < LO else ''),
               ha='center', va='bottom' if m > 0 else 'top', fontsize=8.5, fontweight='bold')
    ax[1].bar(i, 100 * h['DR'], color=col, alpha=1 if ok else .45)
    ax[1].text(i, 100 * h['DR'] + 1, f"{100 * h['DR']:.1f} %" + ('' if ok else '\n(not valid)'), ha='center',
               fontsize=8.5)
    lo, hi = h['FAR_test_lo'], h['FAR_test_hi']
    ax[2].errorbar(i, 100 * h['FAR_test'], yerr=[[100 * (h['FAR_test'] - lo)], [100 * (hi - h['FAR_test'])]],
                   fmt='o', color=col, ms=8, capsize=5)
for a in ax:
    a.set_xticks(range(len(RUNS)))
    a.set_xticklabels([r[0] for r in RUNS], fontsize=8.5)
    a.grid(alpha=.3, axis='y')
ax[0].axhline(0, color='k', lw=1)
ax[0].set_ylim(LO, HI)
ax[0].set_title('Algorithm 1: mean score on normal val flights\n(must be < 0; green = pass)', fontsize=10)
ax[1].set_ylim(0, 80)
ax[1].set_title('Detection rate on 140 test fault flights', fontsize=10)
ax[1].set_ylabel('%')
ax[2].axhline(5, ls='--', color='0.4', lw=1)
ax[2].set_title('Test false-alarm rate, 140 held-out normals\n(95 % Clopper-Pearson; target α = 5 %)', fontsize=10)
ax[2].set_ylabel('%')
fig.suptitle('d = 8, λ = 0.5, spec score s = log q1 − log q0, α = 0.05: what each fix did\n'
             'reg. = dropout 0.1 + weight decay 0.01 + epoch kept by validation separation', y=1.0)
fig.tight_layout()
Path('docs/figs/email').mkdir(parents=True, exist_ok=True)
fig.savefig('docs/figs/email/E5_fixes_d8_lam0.5.png', dpi=140, bbox_inches='tight')
print('ok')
