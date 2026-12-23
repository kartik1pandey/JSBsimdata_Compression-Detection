# Reproducing the current best results (2026-12-23)

Everything here runs on the `qcd_pure` dataset (1,960 flights, T = 1200 at 4 Hz, D = 297). Build it with
`python -m lab.qcd_pure`. The data and the model weights are not in this repository.

## 1. Pipeline in one paragraph

- f: transformer encoder 297 → d = 8, BatchNorm output.
- g: conv decoder.
- q0, q1: causal-transformer densities with a 4-component, rank-8 mixture-of-Gaussians head.
- Score: s_t = log q1 − log q0, accumulated by CUSUM.
- Threshold: h = M_(r) on 140 validation normal flights, with r = ⌈(N+1)(1−α)⌉ and α = 0.05.
- Loss: L = (1−λ)·D + λ·(−log max(ε, Ĵ1) − log max(ε, Ĵ0)) + η·H
  - η = 0.1 and ε = 1e-3.
  - Ĵ is soft-capped per flight, 5·tanh(Ĵ/5) (`--jcap 5`).
  - Normal and fault flights are encoded in one batch (`--bnmix`).
- Stages:
  - S0: 10 epochs.
  - S1: 10 epochs.
  - S2: constant lr 1e-3 until the loss settles.
  - S3: 10 epochs.
  - F2 fine-tune: 20 epochs (`finetune_q2.py`). It freezes f and g and trains q0/q1 on NLL plus mean-score hinges plus a hinge on each normal flight's worst 50 s window. The epoch kept is the one with the best validation detection rate.
- **10q** = 10 q0/q1 steps per encoder step in S2 (`--inner 10`); **baseline** = 3.

## 2. Environment

```
export QCD_DATA=/path/to/qcd_pure
export QCD_RES=results/settled  QCD_CKPT=/path/to/ckpt_settled
export QCD_RES_FT=results/ft2_settled  QCD_CKPT_FT=/path/to/ckpt_ft2settled
export PYTHONUTF8=1
```

## 3. One run (best setting: 10q, λ = 0.5)

```
B="--pipeline cae --enc tf --q tf --e0 10 --e1 10 --e3 10 --bnmix --head mog --mix 4 --rank 8 --enc-out bn \
   --stable --dropout 0.1 --wd 0.01 --sel sep --jcap 5 --j0term --k 8"
# S2 until settled: val loss has not improved by 0.01 for 15 epochs (min 30, max 200; rerun with --e2 400 if not settled)
python spec_run.py $B --e2 200 --e2-min 30 --plateau 15 --pl-tol 0.01 --pl-cuts 0 --seed 0 --lam 0.5 --inner 10
python finetune_q2.py \
  --src $QCD_RES/cae_etf_qtf_k8_lam0.5_s0_hmog4r8_obn_jc5_st_j0_bm_do0.1_wd0.01_sep2_in10_pl15c0m200.json \
  --ckpt $QCD_CKPT --epochs 20 --keep valdr --peak 1 --win 200
```

- For the baseline, drop `--inner 10`. The tag then has no `_in10`.
- Full sweep, 10 λ × 2 methods × seeds 0–2, with the retry and fallback logic: `python srv10.py`.
  - It reads `~/qcd/...` paths; edit `H` at the top.
  - Each run takes about 1–3 h on an RTX A4000. Four workers share one GPU.
- **Trend stop rule** (the RunPod sweep, seed 0): `bash runpod_job.sh <λ>`.
  - S2 runs at least 150 epochs.
  - It then stops when the 30-epoch slope of both the train and val loss is flatter than −0.01 per 10 epochs.
  - Maximum 400 epochs.

## 4. Tables and figures

```
python make_settled.py            # results/SETTLED_*.md + S1–S5 figures (env RES_DIR / FT_DIR / SUF_10Q / SUF_BASE)
python make_deck_figs.py results docs/figs/deck_final     # D1 trend sweep, D2 loss curves, D3 3-seed sweep
```

## 5. Current numbers

These are test-set results after F2, d = 8. The figures are in `docs/figs/settled_final/` and `docs/figs/deck_final/`.

**3 seeds, plateau stop rule (`results/SETTLED_20261219.md`):** mean ± sd

| λ | method | MSE | DR % | median delay s | FAR % |
|---|---|---|---|---|---|
| 0.5 | **10q** | 0.204 ± 0.015 | **81.9 ± 4.7** | 25.3 ± 4.8 | 7.1 ± 2.5 |
| 1 | 10q | 0.338 ± 0.029 | 80.5 ± 2.4 | 32.8 ± 11.7 | 7.6 ± 2.6 |
| 0.9 | 10q | 0.319 ± 0.040 | 78.3 ± 8.2 | 26.6 ± 4.5 | 9.0 ± 4.2 |
| 0.8 | 10q | 0.301 ± 0.031 | 76.9 ± 5.4 | 22.3 ± 1.6 | 5.0 ± 2.1 |
| 0.5 | baseline | 0.224 ± 0.036 | 73.1 ± 0.9 | 26.0 ± 8.1 | 5.5 ± 3.0 |
| — | uncompressed (297 features, same detector) | 0 | 70.7 | 39.5 | 2.9 |

The 3-seed DR at λ = 0.5 is pooled as 81.9 % with a 95 % Clopper–Pearson interval of [77.9, 85.5].

**Seed 0, trend stop rule (RunPod, `results/runpod/`, figures in `docs/figs/runpod_trend/`):**
- 10q: λ 0.25 77.9 %; λ 0.1 73.6 %; λ 0.5 72.9 %; λ 1 71.4 %.
- The 10q run at λ = 0.8 was lost when the pod's host went down at S2 epoch 209.

**Caveats:**
- The test FAR is above the 5 % target for several settings (7–9 %).
  - The threshold comes from only 140 validation normal flights.
  - The test set also has only 140 normal flights, so FAR is uncertain by about ±4 points.
- Simulation data only.
- The bit rate of the 8-number code has not been measured end to end.
