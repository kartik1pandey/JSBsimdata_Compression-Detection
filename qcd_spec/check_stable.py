"""Integrity check of the 12 stable runs (seed 0): logs complete, best-epoch restore exact, no NaN, set sizes,
code scale, and calibration recomputed locally from the LLR files and compared with the server's calib.json."""
import json
import math
import os
from pathlib import Path

import numpy as np

os.environ.setdefault('QCD_DATA', r'C:\Users\karti\IISc_data\qcd_pure')
import calib as CAL  # noqa: E402

R, L = Path('results/stable'), Path(r'C:\Users\karti\IISc_data\qcd_spec_ckpt_stable')
C = json.loads(Path('results/calib/calib.json').read_text())
nu = np.load(CAL.DATA / 'test_change_meta.npz')['change_point'].astype(int)
bad = 0
print(f"{'tag':48s} ep best restored    z_std floor  min   NaN  N(v/t/c)   alg1  DR    FAR   match")
for p in sorted(R.glob('*_st.json')):
    d = json.loads(p.read_text())
    tag = p.stem
    log = d['log']
    ep = sum(r['stage'] in ('s0', 's1', 's2', 's3') for r in log)
    b = [r for r in log if r['stage'] == 's2_best']
    rest_ok = bool(b) and abs(b[0]['val_loss'] - b[0]['val_loss_restored']) < 1e-4
    last = [r for r in log if r['stage'] == 's3'][-1]
    z = np.load(L / f'{tag}_llr.npz')
    nan = any(not np.isfinite(z[k]).all() for k in z.files if z[k].dtype.kind == 'f')
    ns = '/'.join(str(len(z[k])) for k in ('val_normal', 'test_normal', 'test_change'))
    loc = CAL.run(L / f'{tag}_llr.npz', nu)
    srv = C[f'ckpt_stable/{tag}']
    match = all(math.isclose(loc['0.05'][w][f], srv['0.05'][w][f], rel_tol=1e-9, abs_tol=1e-12)
                for w in ('h', 'safe') for f in ('h', 'DR', 'FAR_test')) and loc['alg1_ok'] == srv['alg1_ok']
    ok = ep == 45 and rest_ok and not nan and ns == '140/140/140' and match
    bad += not ok
    r = srv['0.05']['h']
    print(f"{tag:48s} {ep} {b[0]['epoch'] if b else '-':>4} {str(rest_ok):8s} {last.get('z_std', float('nan')):6.3f} "
          f"{last.get('floor_frac', float('nan')):5.3f} {d['train_s'] / 60:5.0f} {str(nan):5s} {ns:10s} "
          f"{str(srv['alg1_ok']):5s} {100 * r['DR']:5.1f} {100 * r['FAR_test']:5.1f} {match}")
print('ALL OK' if bad == 0 else f'{bad} PROBLEM(S)')
