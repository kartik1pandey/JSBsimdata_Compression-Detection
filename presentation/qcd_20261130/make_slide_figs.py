"""Extra slide figures (2026-11-30), computed only from saved files (no retraining).
  fig_training.png   one run's training curves (d = 8, lambda = 0.8, supervisor loss + BatchNorm fix)
  fig_separation.png per-flight mean score on test normal vs test abnormal flights (E0(s) < 0 < E1(s)), best model
  fig_by_fault.png   detection rate and delay per fault type, best model vs uncompressed
  fig_groups.png     best detection rate per method version
    py make_slide_figs.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parents[1]
OUT = R / 'presentation' / 'figs'
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(r'C:\Users\karti\IISc_data\qcd_pure')
T0 = 40
BEST = 'cae_etf_qtf_k8_lam0.8_s0_hmog4r8_obn_jc5_st_j0_bm_do0.1_wd0.01_sep2'
plt.rcParams.update({'font.size': 12, 'axes.grid': True, 'grid.alpha': .3})


def calib(store, tag):
    return json.loads((R / 'results' / 'calibration' / f'calib_{store}.json').read_text())[f'{store}/{tag}']['0.05']['h']['h']


def stops(s, h):
    w = np.zeros(len(s))
    st = np.full(len(s), -1)
    for t in range(T0 + 1, s.shape[1]):
        w = np.maximum(0, w + s[:, t])
        new = (st < 0) & (w >= h)
        st[new] = t + 1
    return st


# 1. training curves
rows = [json.loads(l) for l in (R / 'figures' / 'final_server' / 'live_j0bm_grid_k8' / f'{BEST}.jsonl').read_text().splitlines() if l.strip()]
rows = [r for r in rows[1:] if 'epoch' in r and r.get('stage') in ('s0', 's1', 's2', 's3')]
x = np.arange(len(rows))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
col = {'s0': '#f1f5f9', 's1': '#ecfdf5', 's2': '#fff7ed', 's3': '#eff6ff'}
nm = {'s0': 'S0', 's1': 'S1', 's2': 'S2 joint training', 's3': 'S3'}
for a in ax:
    st = [r['stage'] for r in rows]
    i0 = 0
    for i in range(1, len(st) + 1):
        if i == len(st) or st[i] != st[i0]:
            a.axvspan(i0 - .5, i - .5, color=col[st[i0]], zorder=0)
            a.text((i0 + i - 1) / 2, 1.01, nm[st[i0]], transform=a.get_xaxis_transform(), ha='center', fontsize=9, color='0.35')
            i0 = i
tr = [(i, r['loss']) for i, r in enumerate(rows) if r['stage'] == 's2' and r.get('loss') is not None]
ax[0].plot(*zip(*tr), 'o-', color='#dc2626', ms=3, label='train objective L (S2)')
ax[0].plot(x, [r.get('val_loss') for r in rows], 's--', color='#2563eb', ms=3, label='validation L')
ax[0].set_title('Combined loss  L = (1−λ)D + λT + ηH', pad=18)
ax[0].set_xlabel('epoch')
ax[0].legend(fontsize=10)
ax[1].plot(x, [r.get('val_J') for r in rows], 'o-', color='#ea580c', ms=3, label='J1 on abnormal (want > 0)')
ax[1].plot(x, [r.get('val_J0') for r in rows], 'o-', color='#16a34a', ms=3, label='J0 on normal (want > 0)')
ax[1].axhline(0, color='k', lw=1)
ax[1].set_title('Validation separations', pad=18)
ax[1].set_xlabel('epoch')
ax[1].legend(fontsize=10)
fig.tight_layout()
fig.savefig(OUT / 'fig_training.png', dpi=150)
plt.close(fig)

# 2. score separation, best model after fine-tune
tag = BEST + '_ft_b1_m0.5_e10_last'
L = np.load(R / 'weights' / 'ckpt_ftj0bm' / f'{tag}_llr.npz')
mn = L['test_normal'][:, T0:].mean(1)
ma = L['test_abnormal'][:, T0:].mean(1)
fig, ax = plt.subplots(figsize=(8, 4.2))
b = np.linspace(min(mn.min(), ma.min()), np.percentile(ma, 98), 50)
ax.hist(mn, b, color='#2563eb', alpha=.7, label=f'normal flights (mean {mn.mean():+.2f})')
ax.hist(ma, b, color='#dc2626', alpha=.6, label=f'faulty flights (mean {ma.mean():+.2f})')
ax.axvline(0, color='k', lw=1.2)
ax.set_xlabel('per-flight average score  s̄ = mean_t (log q1 − log q0)')
ax.set_ylabel('flights')
ax.set_title('Test flights: normal score below 0, faulty above 0')
ax.legend()
fig.tight_layout()
fig.savefig(OUT / 'fig_separation.png', dpi=150)
plt.close(fig)
sep = dict(normal_mean=float(mn.mean()), abnormal_mean=float(ma.mean()),
           normal_frac_below0=float((mn < 0).mean()), abnormal_frac_above0=float((ma > 0).mean()))

# 3. per fault type
m = dict(np.load(DATA / 'test_change_meta.npz', allow_pickle=True))
nu = m['change_point'].astype(int)
typ = m['anomaly_type'].astype(str)
res = {}
for name, store, t in (('compressed d = 8 (best)', 'ckpt_ftj0bm', tag), ('uncompressed', 'ckpt_mog', None)):
    if t is None:
        t = 'raw_qtf_s0_hmog4r8'                       # uncompressed q0 / q1 on all 297 features, seed 0
    s = np.load(R / 'weights' / store / f'{t}_llr.npz')['test_change']
    st = stops(s, calib(store, t))
    det = st >= nu
    res[name] = {u: (det[typ == u].mean() * 100, np.median((st - nu)[(typ == u) & det]) / 4 if det[typ == u].any() else np.nan) for u in dict.fromkeys(typ)}
    res[name]['_all'] = (det.mean() * 100,)
types = list(dict.fromkeys(typ))
fig, ax = plt.subplots(figsize=(13, 4.6))
w = .4
for j, (name, c) in enumerate(zip(res, ('#2563eb', '#9ca3af'))):
    ax.bar(np.arange(len(types)) + (j - .5) * w, [res[name][u][0] for u in types], w, color=c,
           label=f'{name}: {res[name]["_all"][0]:.1f} % overall')
ax.set_xticks(np.arange(len(types)))
ax.set_xticklabels([u.replace('_', '\n', 1).replace('_', ' ') for u in types], fontsize=9)
ax.set_ylabel('detected (%)')
ax.set_ylim(0, 105)
ax.set_xlim(-.6, len(types) - .4)
ax.set_title('Detection rate per fault type (10 test flights each)')
ax.legend(loc='upper center', bbox_to_anchor=(.5, -.2), ncol=2)
fig.tight_layout()
fig.savefig(OUT / 'fig_by_fault.png', dpi=150)
plt.close(fig)

# 4. method versions (numbers from results/SUMMARY_20261126.md, d = 8, after q fine-tune where it exists)
fig, ax = plt.subplots(figsize=(9, 4.2))
lab = ['earlier\n(no fixes)', 'our loss\n+ BN fix', 'supervisor loss\n+ BN fix', 'uncompressed\n297 features']
val = [38.6, 52.1, 77.9, 70.7]
c = ['#9ca3af', '#60a5fa', '#1d4ed8', '#374151']
bb = ax.bar(lab, val, color=c, width=.6)
for r_, v in zip(bb, val):
    ax.text(r_.get_x() + r_.get_width() / 2, v + 1.5, f'{v:.1f} %', ha='center', fontweight='bold')
ax.set_ylim(0, 92)
ax.set_ylabel('best detection rate (%)')
ax.set_title('Best detection rate per version (d = 8, α = 0.05)')
fig.tight_layout()
fig.savefig(OUT / 'fig_groups.png', dpi=150)
plt.close(fig)

(OUT / 'numbers.json').write_text(json.dumps({'separation': sep, 'by_fault': {k: {u: list(map(float, v)) for u, v in d.items()} for k, d in res.items()}}, indent=1))
print(json.dumps(sep), {k: round(v['_all'][0], 1) for k, v in res.items()})
