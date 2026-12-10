"""Stable training grid (requested 2026-11-20): transformer encoder + transformer q0/q1, MoG head, k in {8, 64},
lambda in {0, 0.1, 0.25, 0.5, 0.8, 1}, seed 0 (one model each, no seed repeats). Every run (lambda = 0 too) uses the same stabilised recipe:
  --enc-out bn   code scale fixed (no drift of z, no MoG scales stuck at the floor)
  --jcap 5       per-flight soft cap in J (a few easy faults can no longer dominate J)
  --stable       cosine lr decay over S2, keep the S2 epoch with the best validation objective, gentle S3 refit
Output: code_sup/results/stable, checkpoints ~/qcd/ckpt_stable."""
import os
from pathlib import Path

H = Path(os.environ.get('QCD_HOME', Path.home() / 'qcd'))
C = H / 'code_sup'
E = '--e0 10 --e1 10 --e2 15 --e3 10'
jobs = []                                # one full model per (k, lambda), seed 0 only (user, 2026-11-20)
for s in (0,):
    for k in (8, 64):
        for lam in (0.5, 0, 1, 0.25, 0.1, 0.8):   # lambda = 0.5 first: it is checked live before the rest runs
            tag = f'cae_etf_qtf_k{k}_lam{lam:g}_s{s}_hmog4r8_obn' + ('_jc5' if lam else '') + '_st'
            if (H / 'ckpt_stable' / f'{tag}_llr.npz').exists():
                continue
            jobs.append(f'{C / "results/stable"} {H / "ckpt_stable"} st_{tag} spec_run.py --pipeline cae --enc tf '
                        f'--q tf --k {k} --lam {lam} --seed {s} {E} --head mog --mix 4 --rank 8 --enc-out bn --stable'
                        + (' --jcap 5' if lam else ''))
print('\n'.join(jobs))
