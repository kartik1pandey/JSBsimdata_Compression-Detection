"""Supervisor's grid (message 18/11/2026): transformer encoder + transformer q0/q1 with the MoG head only,
λ in {0, 0.1, 0.25, 0.5, 0.8, 1}, d (= k) in {8, 100, 150}, plus the uncompressed MoG model (already done, 3 seeds).
Same spec settings as every earlier MoG run (linear encoder output, 4 components, rank 8, schedule 10/10/15/10).
Existing runs (any checkpoint store) are skipped: at k = 8 only λ = 0.8 is new.
Ordered seed-major, so one complete seed of the whole grid finishes first. Output: results/mog, ~/qcd/ckpt_mog."""
import os
from pathlib import Path

H = Path(os.environ.get('QCD_HOME', Path.home() / 'qcd'))
C = H / 'code_sup'
E = '--e0 10 --e1 10 --e2 15 --e3 10'
STORES = [H / d for d in ('ckpt', 'ckpt_srv', 'ckpt_mog', 'ckpt_lam', 'ckpt_xtra')]
jobs = []
for s in (0, 1, 2):
    for k in (8, 100, 150):
        for lam in (0, 0.1, 0.25, 0.5, 0.8, 1):
            tag = f'cae_etf_qtf_k{k}_lam{lam:g}_s{s}_hmog4r8_olin'
            if any((d / f'{tag}_llr.npz').exists() for d in STORES):
                continue
            jobs.append(f'{C / "results/mog"} {H / "ckpt_mog"} grid_{tag} spec_run.py --pipeline cae --enc tf --q tf '
                        f'--k {k} --lam {lam} --seed {s} {E} --head mog --mix 4 --rank 8 --enc-out linear')
print('\n'.join(jobs))
