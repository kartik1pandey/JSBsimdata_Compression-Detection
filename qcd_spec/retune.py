"""Threshold tuning by binary search on the false-alarm curve (requested 2026-11-18).

FA(h) = fraction of normal flights whose CUSUM ever reaches h. It is monotone non-increasing in h, so the
smallest h with FA(h) <= target can be found by bisection on [0, h_hi] (h_hi doubled until FA(h_hi) = 0).
Bisection runs until the bracket is below 1e-9 relative width, so h is exact to the step of the FA staircase.

For every saved run (<ckpt store>/<tag>_llr.npz) and for target FA in {1, 2, 5, 10} %:
  h_val     bisection on the 140 validation normal flights (the honest choice; test is untouched)
  h_test    bisection on the 140 test normal flights (diagnostic only: uses test data)
  h_pool    bisection on all 280 normal flights (diagnostic only)
  h_boot    bisection on 200 bootstrap resamples of the validation normals -> median and 5-95 % range
At each h: FA on test normals, detection rate / median and mean delay / false alarms before the change on the
140 test change flights. The original rank-quantile threshold of spec_run.py is re-derived as a check.
No training data or checkpoints are modified; only the saved per-step LLRs are read.

    python retune.py --stores ~/qcd/ckpt ~/qcd/ckpt_srv ~/qcd/ckpt_mog ~/qcd/ckpt_lam --out results/retune.json
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

T0, HZ = 40, 4
TARGETS = (0.01, 0.02, 0.05, 0.10)
DATA = Path(os.environ.get('QCD_DATA', Path.home() / 'qcd/data/qcd_pure'))


def cusum_max(s, start=T0 + 1):
    w = np.zeros(len(s))
    m = np.zeros(len(s))
    for t in range(start, s.shape[1]):
        w = np.maximum(0.0, w + s[:, t])
        m = np.maximum(m, w)
    return m


def first_alarm(s, h, start=T0 + 1):
    """sample index of the first alarm (s[j] scores sample j + 1), -1 if none."""
    w = np.zeros(len(s))
    stop = np.full(len(s), -1)
    for t in range(start, s.shape[1]):
        w = np.maximum(0.0, w + s[:, t])
        new = (stop < 0) & (w >= h)
        stop[new] = t + 1
    return stop


def fa(M, h):
    return float((M >= h).mean())


def bisect(M, target, tol=1e-9):
    """smallest h with FA(h) <= target (FA monotone non-increasing in h)."""
    lo, hi = 0.0, 1.0
    while fa(M, hi) > target:
        hi *= 2.0
    if fa(M, lo) <= target:
        return lo
    while hi - lo > tol * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        if fa(M, mid) <= target:
            hi = mid
        else:
            lo = mid
    return hi


def score(s_change, nu, h):
    stop = first_alarm(s_change, h)
    det = (stop >= 0) & (stop >= nu)
    pre = (stop >= 0) & (stop < nu)
    d = (stop[det] - nu[det]) / HZ
    return dict(DR=float(det.mean()), FA_pre=float(pre.mean()),
                med=float(np.median(d)) if det.any() else None, mean=float(d.mean()) if det.any() else None)


def run(path, nu, rng):
    z = np.load(path)
    Mv, Mt = cusum_max(z['val_normal']), cusum_max(z['test_normal'])
    Mp = np.concatenate([Mv, Mt])
    sc = z['test_change']
    out = {}
    for a in TARGETS:
        r = {}
        for name, M in (('val', Mv), ('test', Mt), ('pool', Mp)):
            h = bisect(M, a)
            r[name] = dict(h=h, FA_cal=fa(M, h), FA_test=fa(Mt, h), **score(sc, nu, h))
        hb = np.array([bisect(Mv[rng.integers(0, len(Mv), len(Mv))], a) for _ in range(200)])
        q5, q50, q95 = (float(np.quantile(hb, q)) for q in (0.05, 0.5, 0.95))
        r['boot'] = dict(h=q50, h5=q5, h95=q95, FA_test=fa(Mt, q50), FA_test_h5=fa(Mt, q5), FA_test_h95=fa(Mt, q95),
                         **score(sc, nu, q50))
        out[f'{a:g}'] = r
    N = len(Mv)
    rk = math.ceil((N + 1) * 0.95)
    out['h_rank_quantile'] = float(np.sort(Mv)[min(rk, N) - 1])
    out['Mv_max'], out['Mt_max'] = float(Mv.max()), float(Mt.max())
    # full FA / detection trade-off curve on test with h from validation, for plotting
    curve = []
    for a in (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20):
        h = bisect(Mv, a)
        curve.append(dict(target=a, h=h, FA_test=fa(Mt, h), **score(sc, nu, h)))
    out['curve'] = curve
    return out


def save(outp, res):
    tmp = outp.with_suffix('.tmp')
    tmp.write_text(json.dumps(res))
    os.replace(tmp, outp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stores', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    nu = np.load(DATA / 'test_change_meta.npz')['change_point'].astype(int)
    outp = Path(a.out)
    res = json.loads(outp.read_text()) if outp.exists() else {}
    rng = np.random.default_rng(0)
    for st in a.stores:
        st = Path(st).expanduser()
        for p in sorted(st.glob('*_llr.npz')):
            key = f'{st.name}/{p.name[:-8]}'
            if key in res:
                continue
            res[key] = run(p, nu, rng)
            print(key, {t: round(res[key][t]['val']['DR'], 3) for t in ('0.05',)}, flush=True)
            if len(res) % 25 == 0:
                save(outp, res)
    save(outp, res)
    print('done', len(res))


if __name__ == '__main__':
    main()
