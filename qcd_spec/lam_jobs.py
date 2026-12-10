"""λ × code-size sweep for the three best models so far (requested 2026-11-18):
  mog  transformer encoder (linear output) + transformer q0/q1 with the MoG head      [supervisor spec]
  tcn  TCN encoder + TCN q0/q1, diagonal Gaussian head                              [best valid old head]
  gru  GRU encoder + TCN q0/q1, diagonal Gaussian head                              [2nd best valid old head]
λ in {0, 0.25, 0.5, 0.75, 1}, k in {4, 8, 16, 32}, seeds 0-2. Combinations that already exist in any checkpoint
store (laptop ckpt, ckpt_srv, ckpt_mog, ckpt_lam) are skipped, so only the gaps are trained.
Output: code_sup/results/lam, checkpoints ~/qcd/ckpt_lam (MoG runs go to results/mog + ckpt_mog as before).
Order: k = 8 first (completes the λ curves), then 16, 4, 32; cheap old-head runs interleaved with MoG runs."""
import os
from pathlib import Path

H = Path(os.environ.get('QCD_HOME', Path.home() / 'qcd'))
C = H / 'code_sup'
E = '--e0 10 --e1 10 --e2 15 --e3 10'
MOG = '--head mog --mix 4 --rank 8 --enc-out linear'
STORES = [H / d for d in ('ckpt', 'ckpt_srv', 'ckpt_mog', 'ckpt_lam')]
MODELS = {'mog': ('tf', 'tf', MOG, '_hmog4r8_olin', 'results/mog', 'ckpt_mog'),
          'tcn': ('tcn', 'tcn', '', '', 'results/lam', 'ckpt_lam'),
          'gru': ('gru', 'tcn', '', '', 'results/lam', 'ckpt_lam')}


def have(tag):
    return any((d / f'{tag}_llr.npz').exists() for d in STORES)


jobs = []
for k in (8, 16, 4, 32):
    for s in (0, 1, 2):
        for lam in (0, 0.25, 0.5, 0.75, 1):
            for name, (enc, q, extra, suf, res, ck) in MODELS.items():
                tag = f'cae_e{enc}_q{q}_k{k}_lam{lam:g}_s{s}{suf}'
                if have(tag):
                    continue
                args = f'--pipeline cae --enc {enc} --q {q} --k {k} --lam {lam} --seed {s} {E} {extra}'.strip()
                jobs.append(f'{C / res} {H / ck} lam_{tag} spec_run.py {args}')
print('\n'.join(jobs))
