"""Threshold calibration exactly as in threshold_calibration.pdf (supervisor, 18/11/2026), for every saved run.

  Algorithm 1  peaks M(i) = max_{t > t0} W_t on the normal validation flights; assert mean(s_t) < 0 (recorded, not
               aborted, so failing runs are visible in the tables: 'alg1_ok' = False means nothing below is valid)
  Algorithm 2  bidirectional binary search from h = median(M), predicate ok(h) = FAR^(h) <= alpha, stop when no
               peak lies strictly inside the bracket, return h* = h_hi (checked against the closed form M_(r))
  Algorithm 3  exact Clopper-Pearson interval of the FAR at h*, on held-out test_normal (two-sided, delta = 0.05)
               and the one-sided 95 % upper bound
  Algorithm 4  safe threshold: Algorithm 2 with ok_safe(h) = BetaInv(1 - delta; K + 1, N - K) <= alpha
At h* and at h_safe: detection rate, median / mean delay and alarms before the change on test_change.
alpha in {0.05, 0.10} (the PDF suggests 0.10 when fewer than 200 normal flights are available; we have 140).
Only the saved per-step LLRs are read (<store>/<tag>_llr.npz); nothing is retrained or overwritten.

    QCD_DATA=~/qcd/data/qcd_pure python calib.py --stores ~/qcd/ckpt ~/qcd/ckpt_mog ... --out results/calib/calib.json
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.stats import beta

T0, HZ, DELTA = 40, 4, 0.05
DATA = Path(os.environ.get('QCD_DATA', Path.home() / 'qcd/data/qcd_pure'))


def peaks(s, t0=T0):
    """Algorithm 1, lines 4: W <- 0; for t > t0: W <- max(0, W + s_t), M <- max(M, W). s[:, j] scores sample j+1."""
    w = np.zeros(len(s))
    m = np.zeros(len(s))
    for t in range(t0 + 1, s.shape[1]):
        w = np.maximum(0.0, w + s[:, t])
        m = np.maximum(m, w)
    return m


def first_alarm(s, h, t0=T0):
    w = np.zeros(len(s))
    stop = np.full(len(s), -1)
    for t in range(t0 + 1, s.shape[1]):
        w = np.maximum(0.0, w + s[:, t])
        new = (stop < 0) & (w >= h)
        stop[new] = t + 1
    return stop


def far(M, h):
    return float((M >= h).mean())


def far_up(M, h, delta=DELTA):
    """one-sided Clopper-Pearson upper bound of the FAR at h (Algorithm 4)."""
    N, K = len(M), int((M >= h).sum())
    return 1.0 if K == N else float(beta.ppf(1 - delta, K + 1, N - K))


def search(M, ok):
    """Algorithm 2, line by line. Returns h_hi (never the midpoint)."""
    h = float(np.median(M))
    if h <= 0:                                        # 'any positive seed'
        h = float(M[M > 0].min()) if (M > 0).any() else 1.0
    if ok(h):                                         # threshold too high - walk down
        hhi = h
        while ok(hhi / 2) and hhi > 1e-12:
            hhi /= 2
        hlo = hhi / 2
    else:                                             # too many alarms - walk up
        hlo = h
        while not ok(2 * hlo):
            hlo *= 2
        hhi = 2 * hlo
    while ((M > hlo) & (M < hhi)).any():              # line 8: exact stopping rule
        hmid = 0.5 * (hlo + hhi)
        if ok(hmid):
            hhi = hmid
        else:
            hlo = hmid
    return hhi


def cp(K, N, delta=DELTA):
    """Algorithm 3: exact two-sided Clopper-Pearson interval and one-sided upper bound."""
    lo = 0.0 if K == 0 else float(beta.ppf(delta / 2, K, N - K + 1))
    hi = 1.0 if K == N else float(beta.ppf(1 - delta / 2, K + 1, N - K))
    up = 1.0 if K == N else float(beta.ppf(1 - delta, K + 1, N - K))
    return lo, hi, up


def score(sc, nu, h):
    stop = first_alarm(sc, h)
    det = (stop >= 0) & (stop >= nu)
    pre = (stop >= 0) & (stop < nu)
    d = (stop[det] - nu[det]) / HZ
    return dict(DR=float(det.mean()), FA_pre=float(pre.mean()), miss=float((stop < 0).mean()),
                med=float(np.median(d)) if det.any() else None, mean=float(d.mean()) if det.any() else None)


def run(path, nu):
    z = np.load(path)
    sv = z['val_normal']
    Mv, Mt = peaks(sv), peaks(z['test_normal'])
    N, Nt = len(Mv), len(Mt)
    out = dict(N_val=N, N_test=Nt, mean_s_val=float(sv[:, T0 + 1:].mean()))
    out['alg1_ok'] = out['mean_s_val'] < 0
    for a in (0.05, 0.10):
        r = {}
        for name, ok in (('h', lambda h: far(Mv, h) <= a), ('safe', lambda h: far_up(Mv, h) <= a)):
            h = search(Mv, ok)
            K = int((Mt >= h).sum())
            lo, hi, up = cp(K, Nt)
            r[name] = dict(h=h, FAR_val=far(Mv, h), FAR_val_up=far_up(Mv, h), K_test=K, FAR_test=K / Nt,
                           FAR_test_lo=lo, FAR_test_hi=hi, FAR_test_up=up, **score(z['test_change'], nu, h))
        rk = math.ceil((N + 1) * (1 - a))
        r['h_closed_form'] = float(np.sort(Mv)[min(rk, N) - 1])
        out[f'{a:g}'] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stores', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='', help='substring filter on the tag')
    a = ap.parse_args()
    nu = np.load(DATA / 'test_change_meta.npz')['change_point'].astype(int)
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(outp.read_text()) if outp.exists() else {}
    for st in a.stores:
        st = Path(st).expanduser()
        for p in sorted(st.glob('*_llr.npz')):
            key = f'{st.name}/{p.name[:-8]}'
            if key in res or a.only not in key:
                continue
            res[key] = run(p, nu)
            r = res[key]['0.05']['h']
            print(key, 'alg1', res[key]['alg1_ok'], 'DR %.2f FAR_test %.3f [%.3f, %.3f]' %
                  (r['DR'], r['FAR_test'], r['FAR_test_lo'], r['FAR_test_hi']), flush=True)
            if len(res) % 25 == 0:
                tmp = outp.with_suffix('.tmp')
                tmp.write_text(json.dumps(res))
                os.replace(tmp, outp)
    tmp = outp.with_suffix('.tmp')
    tmp.write_text(json.dumps(res))
    os.replace(tmp, outp)
    print('done', len(res))


if __name__ == '__main__':
    main()
