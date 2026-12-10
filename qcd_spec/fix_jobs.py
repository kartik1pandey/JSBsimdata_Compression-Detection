"""Fix experiments (requested 2026-11-20). The loss itself was verified against the spec (verify_loss.py, all pass);
the sweep showed two problems the spec's own guards do not stop:
  (a) J is a plain mean, so a few easy abnormal flights with huge LLR dominate it (93-99 % of the evidence from the
      top 10 % of flights at lambda = 0.25), and detection stops rising with lambda;
  (b) with the linear encoder output the code scale drifts (z std 0.3 -> 296) and 50-95 % of the MoG scales sit at
      the floor (slide 16.2 manifold collapse).
Fixes, both off by default in spec_run.py:  --jcap 5  (per-flight soft cap c tanh(J_j / c))  and  --enc-out bn.

  F1  TCN -> TCN  (LayerNorm out) + jcap 5                    λ 0.25 0.5 0.75 1      seeds 0-2   12
  F2  GRU -> TCN  (LayerNorm out) + jcap 5                    λ 0.25 0.5 0.75 1      seeds 0-2   12
  F3  MoG transformer, bn out + jcap 5                        λ 0 0.25 0.5 0.75 1    seeds 0-2   15
  F4  MoG transformer, bn out only (is the scale fix enough?) λ 0.25 0.5 0.75 1      seeds 0-2   12
  F5  MoG transformer, linear out + jcap 5 (is the cap enough?) λ 0.25 0.5 0.75 1    seeds 0-2   12
k = 8 for all.  λ = 0 with jcap is identical to the existing λ = 0 runs (T is off), so it is not rerun.
Output: code_sup/results/fix, checkpoints ~/qcd/ckpt_fix."""
import os
from pathlib import Path

H = Path(os.environ.get('QCD_HOME', Path.home() / 'qcd'))
C = H / 'code_sup'
E = '--e0 10 --e1 10 --e2 15 --e3 10'
MOG = '--head mog --mix 4 --rank 8'
jobs = []


def add(group, enc, q, lam, s, out, cap, extra=''):
    tag = f'cae_e{enc}_q{q}_k8_lam{lam:g}_s{s}' + ('_hmog4r8' if 'mog' in extra else '') + \
        {'ln': '', 'linear': '_olin', 'bn': '_obn'}[out] + (f'_jc{cap:g}' if cap else '')
    if (H / 'ckpt_fix' / f'{tag}_llr.npz').exists():
        return
    jobs.append(f'{C / "results/fix"} {H / "ckpt_fix"} {group}_{tag} spec_run.py --pipeline cae --enc {enc} --q {q} '
                f'--k 8 --lam {lam} --seed {s} {E} --enc-out {out}' + (f' --jcap {cap}' if cap else '') +
                (f' {extra}' if extra else ''))


for lam in (0.25, 0.5, 0.75, 1, 0):          # most informative λ first
    for s in (0, 1, 2):
        if lam:
            add('F1', 'tcn', 'tcn', lam, s, 'ln', 5)
            add('F2', 'gru', 'tcn', lam, s, 'ln', 5)
        add('F3', 'tf', 'tf', lam, s, 'bn', 5 if lam else 0, MOG)
        if lam:
            add('F4', 'tf', 'tf', lam, s, 'bn', 0, MOG)
            add('F5', 'tf', 'tf', lam, s, 'linear', 5, MOG)
print('\n'.join(jobs))
