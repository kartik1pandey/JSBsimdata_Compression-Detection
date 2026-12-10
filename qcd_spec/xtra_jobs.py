"""Extra experiments (requested 2026-11-18), each answering one open question from the results so far.
Existing flags only (no code change). Output: code_sup/results/xtra, checkpoints ~/qcd/ckpt_xtra. In priority order:

  X1  Does the linear encoder output also help the old (diagonal-Gaussian) models?
      TCN→TCN and GRU→TCN with --enc-out linear, k 8, λ 0 / 0.1 / 0.25, seeds 0-2                     (18 runs)
  X2  Best encoder + best head: TCN encoder + TCN q0/q1 with the MoG head and linear output,
      k 8, λ 0 / 0.1 / 0.25, seeds 0-2                                                                  (9 runs)
  X3  Do the 4 mixture components matter? MoG transformer with 1 component (--mix 1),
      k 8, λ 0 / 0.1 / 0.25, seeds 0-2                                                                  (9 runs)
  X4  More seeds for the headline MoG settings: k 8 λ 0 / 0.1 / 0.25 and k 16 λ 0.25, seeds 3-4          (8 runs)
  X5  λ = 0.1 (best at k 8) at the other code sizes: 3 best models, k 4 / 16 / 32, seeds 0-2             (27 runs)
Combinations that already exist in any checkpoint store are skipped."""
import os
from pathlib import Path

H = Path(os.environ.get('QCD_HOME', Path.home() / 'qcd'))
C = H / 'code_sup'
E = '--e0 10 --e1 10 --e2 15 --e3 10'
STORES = [H / d for d in ('ckpt', 'ckpt_srv', 'ckpt_mog', 'ckpt_lam', 'ckpt_xtra')]
MOG = '--head mog --mix 4 --rank 8 --enc-out linear'
jobs = []


def add(group, enc, q, k, lam, s, extra=''):
    head = 'mog' if '--head mog' in extra else 'gauss'
    mix = extra.split('--mix ')[1].split()[0] if '--mix' in extra else '4'
    out = 'linear' if '--enc-out linear' in extra else 'ln'
    tag = f'cae_e{enc}_q{q}_k{k}_lam{lam:g}_s{s}' + ('' if head == 'gauss' else f'_hmog{mix}r8') + \
        ('' if out == 'ln' else '_olin')
    if any((d / f'{tag}_llr.npz').exists() for d in STORES):
        return
    jobs.append(f'{C / "results/xtra"} {H / "ckpt_xtra"} {group}_{tag} spec_run.py '
                f'--pipeline cae --enc {enc} --q {q} --k {k} --lam {lam} --seed {s} {E} {extra}'.rstrip())


for s in (0, 1, 2):
    for lam in (0, 0.1, 0.25):
        add('X1', 'tcn', 'tcn', 8, lam, s, '--enc-out linear')
        add('X1', 'gru', 'tcn', 8, lam, s, '--enc-out linear')
        add('X2', 'tcn', 'tcn', 8, lam, s, MOG)
        add('X3', 'tf', 'tf', 8, lam, s, '--head mog --mix 1 --rank 8 --enc-out linear')
for s in (3, 4):
    for lam in (0, 0.1, 0.25):
        add('X4', 'tf', 'tf', 8, lam, s, MOG)
    add('X4', 'tf', 'tf', 16, 0.25, s, MOG)
for s in (0, 1, 2):
    for k in (16, 4, 32):
        add('X5', 'tcn', 'tcn', k, 0.1, s)
        add('X5', 'gru', 'tcn', k, 0.1, s)
        add('X5', 'tf', 'tf', k, 0.1, s, MOG)
print('\n'.join(jobs))
