"""Fix B (2026-11-21): standardised CUSUM score, then Algorithms 1-4 exactly as in calib.py.
    s'_t = (s_t - mu0) / sd0 - kappa,   mu0, sd0 = mean, std of s_t (t > t0) on the VALIDATION normal flights only
kappa = 0.5 is Page's reference value for a 1-sd shift (the textbook default). On validation normals s' has mean
-0.5 by construction, so Algorithm 1 holds; test data are never used to set mu0, sd0. This changes the detector
(a declared deviation from s_t = log q1 - log q0), so it is reported next to the spec score, not instead of it.
Writes transformed LLRs to <out_llr>/<tag>_llr.npz (new files, sources untouched) and results/calib/calib_centered.json.
    py calib_centered.py <llr dir> [<llr dir> ...]"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault('QCD_DATA', r'C:\Users\karti\IISc_data\qcd_pure')
import calib as CAL  # noqa: E402

KAPPA = 0.5
OUT_LLR = Path(r'C:\Users\karti\IISc_data\qcd_spec_ckpt_centered')
OUT = Path('results/calib/calib_centered.json')


def main():
    OUT_LLR.mkdir(parents=True, exist_ok=True)
    nu = np.load(CAL.DATA / 'test_change_meta.npz')['change_point'].astype(int)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for d in sys.argv[1:]:
        for p in sorted(Path(d).glob('*_llr.npz')):
            z = np.load(p)
            v = z['val_normal'][:, CAL.T0 + 1:]
            mu, sd = float(v.mean()), float(v.std())
            arr = {k: (z[k] - mu) / sd - KAPPA for k in z.files if z[k].ndim == 2}
            q = OUT_LLR / p.name
            np.savez_compressed(q, **arr)
            key = f'ckpt_centered/{p.name[:-8]}'
            res[key] = CAL.run(q, nu)
            res[key].update(mu0=mu, sd0=sd, kappa=KAPPA)
            r = res[key]['0.05']['h']
            print(key, 'alg1', res[key]['alg1_ok'], 'DR %.1f FAR %.1f' % (100 * r['DR'], 100 * r['FAR_test']))
    OUT.write_text(json.dumps(res))


if __name__ == '__main__':
    main()
