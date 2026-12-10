"""Diagnostics from saved per-step scores (<store>/<tag>_llr.npz); nothing is retrained (2026-12-08).

For every run of a group, before and after the q fine-tune:
  valDR   detection on val_change with h calibrated on val_normal (validation only -> usable to pick a model)
  testDR  same h on test_change (what the tables report)
  h, top5 normal CUSUM peaks (how many outlier normal flights set h), normal flights with mean s > 0,
  median per-step s on normals, fraction of normal steps with s > 0, post-change drift of s.
    py diagnose.py <weights dir> [group]
"""
import glob
import math
import os
import sys
from pathlib import Path

import numpy as np

T0, HZ, ALPHA = 40, 4, 0.05
DATA = Path(os.environ.get('QCD_DATA', r'C:\Users\karti\IISc_data\qcd_pure'))


def cusum_max(s):
    w = np.zeros(len(s)); m = np.zeros(len(s))
    for t in range(T0, s.shape[1]):
        w = np.maximum(0, w + s[:, t]); m = np.maximum(m, w)
    return m


def first_stop(s, h):
    w = np.zeros(len(s)); stop = np.full(len(s), -1)
    for t in range(T0, s.shape[1]):
        w = np.maximum(0, w + s[:, t])
        stop[(stop < 0) & (w >= h)] = t + 1
    return stop


def calib(sn):
    M = np.sort(cusum_max(sn)); r = math.ceil((len(M) + 1) * (1 - ALPHA))
    return float(M[r - 1]), M


def detect(s, h, nu):
    st = first_stop(s, h); det = (st >= 0) & (st >= nu)
    return det.mean(), (np.median((st[det] - nu[det]) / HZ) if det.any() else float('nan'))


def row(f):
    d = np.load(f)
    h, M = calib(d['val_normal'])
    nuv = np.load(DATA / 'val_change_meta.npz')['change_point'].astype(int)
    nut = np.load(DATA / 'test_change_meta.npz')['change_point'].astype(int)
    vdr, _ = detect(d['val_change'], h, nuv)
    tdr, tdl = detect(d['test_change'], h, nut)
    far = (cusum_max(d['test_normal']) >= h).mean()
    sn = d['val_normal'][:, T0:]
    sc = d['val_change']; rel = np.arange(sc.shape[1])[None] + 1 - nuv[:, None]
    return dict(h=h, top=M[-5:], valDR=vdr, testDR=tdr, delay=tdl, FAR=far,
                npos=int((sn.mean(1) > 0).sum()), med_s=float(np.median(sn)), frac_pos=float((sn > 0).mean()),
                drift=float(sc[rel > 0].mean()), pre=float(sc[(rel <= 0) & (rel > -T0 * 10)].mean()))


def main():
    root = Path(sys.argv[1]); grp = sys.argv[2] if len(sys.argv) > 2 else 'j0bm'
    srcs = sorted(glob.glob(str(root / f'ckpt_{grp}' / '*_llr.npz')))
    print(f'{"run":28s} {"ver":5s} {"h":>7s} {"top5 normal peaks":>34s} {"valDR":>6s} {"testDR":>6s} {"delay":>6s} '
          f'{"FAR":>5s} {"n+":>3s} {"med s":>6s} {"%s>0":>5s} {"drift":>6s}')
    for f in srcs:
        tag = Path(f).name[:-8]
        name = tag.split('_s0_')[0].replace('cae_etf_qtf_', '')
        vers = [('src', f)] + [(v, p) for v, p in
                               (('best', root / f'ckpt_ft{grp}' / f'{tag}_ft_b1_m0.5_e10_llr.npz'),
                                ('last', root / f'ckpt_ft{grp}' / f'{tag}_ft_b1_m0.5_e10_last_llr.npz')) if p.exists()]
        for v, p in vers:
            r = row(p)
            print(f'{name:28s} {v:5s} {r["h"]:7.1f} {np.array2string(r["top"], precision=0, separator=","):>34s} '
                  f'{100 * r["valDR"]:6.1f} {100 * r["testDR"]:6.1f} {r["delay"]:6.1f} {100 * r["FAR"]:5.1f} '
                  f'{r["npos"]:3d} {r["med_s"]:6.2f} {100 * r["frac_pos"]:5.1f} {r["drift"]:6.2f}', flush=True)


if __name__ == '__main__':
    main()
