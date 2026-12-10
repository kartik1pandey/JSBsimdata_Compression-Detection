"""Integrity check of the q fine-tune runs (results/ft). Prints OK / FAIL per check.
 1 encoder f and decoder g (incl. BatchNorm statistics) identical to the source model
 2 source checkpoint unchanged (older than every fine-tune output)
 3 test MSE identical to the source run
 4 reloading the saved weights reproduces the saved per-step scores (val_normal, test_change)
 5 Algorithm 1 (mean s_t, t > t0, val_normal < 0), h* = M_(r), test FAR, detection rate and delays
   recomputed from the scores and compared with calib_ft.json and the run JSON"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import models as M
import spec_run as S

FT = Path(r'C:\Users\karti\IISc_data\qcd_spec_ckpt_ft')
SRC = Path(r'C:\Users\karti\IISc_data\qcd_spec_ckpt_reg')
CAL = json.loads(Path('results/calib/calib_ft.json').read_text())
ok_all = True


def check(name, cond, info=''):
    global ok_all
    ok_all &= bool(cond)
    print(('OK   ' if cond else 'FAIL ') + name, info)


def peaks_stop(s, h=None):
    w, m = np.zeros(len(s)), np.zeros(len(s))
    stop = np.full(len(s), -1)
    for t in range(S.T0 + 1, s.shape[1]):
        w = np.maximum(0.0, w + s[:, t])
        m = np.maximum(m, w)
        if h is not None:
            new = (stop < 0) & (w >= h)
            stop[new] = t + 1
    return m, stop


for jf in sorted(Path('results/ft').glob('*.json')):
    r = json.loads(jf.read_text())
    tag, src = r['tag'], r['src']
    print(f'--- {tag}')
    sr = json.loads(Path(f'results/reg/{src}.json').read_text())
    a, b = torch.load(FT / f'{tag}.pt', map_location='cpu'), torch.load(SRC / f'{src}.pt', map_location='cpu')
    same = all(torch.equal(a[n][k], b[n][k]) for n in ('f', 'g') for k in b[n])
    check('1 f, g identical to source (weights + BN stats)', same)
    qd = max(float((a[n][k].float() - b[n][k].float()).abs().max()) for n in ('q0', 'q1') for k in b[n])
    check('1b q0, q1 did change', qd > 0, f'max |diff| {qd:.3g}')
    check('2 source .pt older than fine-tune output',
          (SRC / f'{src}.pt').stat().st_mtime < (FT / f'{tag}.pt').stat().st_mtime)
    check('3 test MSE equal to source', abs(r['D_test_normal'] - sr['D_test_normal']) < 1e-6,
          f"{r['D_test_normal']:.5f} vs {sr['D_test_normal']:.5f}")
    # 4 reload
    ns = argparse.Namespace(**sr['args'])
    M.DROPOUT = ns.dropout
    P = S.Pipe(ns, S.mm('train_normal').shape[-1])
    for n in ('f', 'g', 'q0', 'q1'):
        getattr(P, n).load_state_dict(a[n])
        getattr(P, n).eval()
    L = np.load(FT / f'{tag}_llr.npz')
    for role in ('val_normal', 'test_change'):
        l0, l1, _ = S.scores(P, role)
        d = float(np.abs((l1 - l0) - L[role]).max())
        check(f'4 reload reproduces scores ({role})', d < 1e-3, f'max |diff| {d:.2g}')
    # 5 recompute calibration
    c = CAL[f'qcd_spec_ckpt_ft/{tag}']['0.05']['h']
    ms = float(L['val_normal'][:, S.T0:].mean())
    check('5a Algorithm 1: mean s on val normals < 0', ms < 0, f'{ms:+.3f}')
    Mv, _ = peaks_stop(L['val_normal'])
    N = len(Mv)
    rr = math.ceil((N + 1) * 0.95)
    hc = float(np.sort(Mv)[rr - 1])                     # closed form M_(r)
    h = c['h']                                         # Algorithm 2 (binary search, returns h_hi)
    below = np.sort(Mv)[rr - 2]
    check('5b Algorithm 2 h* in (M_(r-1), M_(r)]: same val FAR as closed form', below < h <= hc and
          (Mv >= h).mean() == (Mv >= hc).mean(), f'h* {h:.2f}, M_(r-1) {below:.2f}, M_(r) {hc:.2f}')
    check('5c val FAR <= 5 %', (Mv >= h).mean() <= 0.05, f'{100 * (Mv >= h).mean():.1f} %')
    Mt, _ = peaks_stop(L['test_normal'])
    check('5d test FAR matches', abs((Mt >= h).mean() - c['FAR_test']) < 1e-9, f'{100 * (Mt >= h).mean():.1f} %')
    nu = S.meta('test_change')['change_point'].astype(int)
    _, stop = peaks_stop(L['test_change'], h)
    det = (stop >= 0) & (stop >= nu)
    dr, med = det.mean(), float(np.median((stop[det] - nu[det]) / S.HZ))
    check('5e detection rate matches', abs(dr - c['DR']) < 1e-9, f'{100 * dr:.1f} %')
    check('5f median delay matches', abs(med - c['med']) < 1e-9, f'{med:.2f} s')
    _, st2 = peaks_stop(L['test_change'], hc)
    d2 = (st2 >= 0) & (st2 >= nu)
    check('5g spec_run.evaluate (threshold M_(r)) matches recomputation', abs(r['detect']['DR'] - d2.mean()) < 1e-9
          and abs(r['FA_test_normal'] - (Mt > hc).mean()) < 1e-9)
print('ALL OK' if ok_all else 'SOME CHECKS FAILED')
