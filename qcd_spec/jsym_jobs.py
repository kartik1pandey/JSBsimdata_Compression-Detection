"""Stable recipe + symmetric detection term (2026-11-21). The 12 stable runs trained cleanly but 11 / 12 fail
Algorithm 1: the mean score on normal flights is > 0, growing with lambda, because J only rewards log q1 - log q0 on
ABNORMAL flights. --jsym uses J = (J1 + J0) / 2 with J0 = mean(log q0 - log q1) on normal flights, so the code is
also pushed to keep the score negative on normals. Seed 0, k in {8, 64}; lambda = 0 is the same as the stable run
(T is off), so it is not repeated. PILOT=1: lambda = 0.5 only (checked before the rest).
Output: code_sup/results/jsym, checkpoints ~/qcd/ckpt_jsym."""
import os
from pathlib import Path

H = Path(os.environ.get('QCD_HOME', Path.home() / 'qcd'))
C = H / 'code_sup'
E = '--e0 10 --e1 10 --e2 15 --e3 10'
PILOT = os.environ.get('PILOT') == '1'
jobs = []
for k in (8, 64):
    for lam in ((0.5,) if PILOT else (0.5, 1, 0.25, 0.1, 0.8)):
        tag = f'cae_etf_qtf_k{k}_lam{lam:g}_s0_hmog4r8_obn_jc5_st_js'
        if (H / 'ckpt_jsym' / f'{tag}_llr.npz').exists():
            continue
        jobs.append(f'{C / "results/jsym"} {H / "ckpt_jsym"} js_{tag} spec_run.py --pipeline cae --enc tf --q tf '
                    f'--k {k} --lam {lam} --seed 0 {E} --head mog --mix 4 --rank 8 --enc-out bn --jcap 5 --stable '
                    f'--jsym')
print('\n'.join(jobs))
