# Trend-rule λ sweep (RunPod, seed 0): baseline vs 10 q steps

d = 8, j0bm recipe, seed 0, RunPod RTX 4090. S2 at a constant learning rate (1e-3, no cuts, no decay) for at least 150 epochs, then until the 30-epoch linear trend of BOTH train and val loss is flatter than -0.01 per 10 epochs (max 400); best S2 epoch by validation separation; S3 10 epochs; F2 = q fine-tune (20 epochs, kept by validation DR). DR pooled with Clopper-Pearson 95 % CI. Uncompressed reference: DR 70.7 %, median delay 39.5 s, FAR 2.9 %. λ 0.8 10q missing (pod closed before its result was saved locally).

Runs found: 10 q steps: 4 runs, baseline (3 q steps): 5 runs.

| λ | method | n | MSE | DR no FT % | DR F2 % | DR F2 pooled [95 % CI] | delay F2 s | FAR F2 % | S2 epochs | jumps % | val J1 | val L | train min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | baseline (3 q steps) | 1 | 0.130 | 57.9 | 56.4 | 56.4 [47.8, 64.8] | 78.0 | 2.1 | 150 | 5 | 2.75 | -0.59 | 44 |
| 0.1 | **10 q steps** | 1 | 0.106 | 63.6 | 73.6 | 73.6 [65.5, 80.7] | 29.0 | 6.4 | 150 | 1 | 3.48 | -0.66 | 78 |
| 0.25 | baseline (3 q steps) | 1 | 0.136 | 57.9 | 73.6 | 73.6 [65.5, 80.7] | 62.0 | 6.4 | 150 | 12 | 3.52 | -0.85 | 47 |
| 0.25 | **10 q steps** | 1 | 0.162 | 75.7 | 77.9 | 77.9 [70.1, 84.4] | 44.0 | 5.0 | 154 | 1 | 2.81 | -0.86 | 93 |
| 0.5 | baseline (3 q steps) | 1 | 0.209 | 66.4 | 77.9 | 77.9 [70.1, 84.4] | 31.0 | 5.7 | 152 | 58 | 0.16 | 2.03 | 43 |
| 0.5 | **10 q steps** | 1 | 0.216 | 65.7 | 72.9 | 72.9 [64.7, 80.0] | 57.9 | 5.7 | 241 | 0 | 4.46 | -1.89 | 105 |
| 0.8 | baseline (3 q steps) | 1 | 0.314 | 70.7 | 75.0 | 75.0 [67.0, 81.9] | 42.0 | 5.7 | 151 | 15 | 5.79 | -2.32 | 45 |
| 1 | baseline (3 q steps) | 1 | 0.349 | 57.9 | 72.9 | 72.9 [64.7, 80.0] | 67.5 | 2.1 | 150 | 3 | 3.34 | -3.04 | 46 |
| 1 | **10 q steps** | 1 | 0.327 | 46.4 | 71.4 | 71.4 [63.2, 78.7] | 90.0 | 6.4 | 302 | 9 | 3.24 | -3.37 | 152 |

## 10 q steps minus baseline, same λ and seed (paired)

| λ | pairs | Δ DR no FT | Δ DR F2 | Δ delay F2 s | Δ FAR F2 | Δ MSE |
|---|---|---|---|---|---|---|
| 0.1 | 1 | +5.7 | +17.1 | -49.0 | +4.3 | -0.023 |
| 0.25 | 1 | +17.9 | +4.3 | -18.0 | -1.4 | +0.026 |
| 0.5 | 1 | -0.7 | -5.0 | +26.9 | +0.0 | +0.007 |
| 1 | 1 | -11.4 | -1.4 | +22.5 | +4.3 | -0.022 |

## Every run

| method | λ | seed | S2 epochs | settled | lr cuts at | kept epoch | MSE | DR no FT | DR F2 | delay F2 | FAR F2 | jumps | train min | F2 min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 q steps | 0.1 | 0 | 150 | yes | – | 137 | 0.106 | 63.6 | 73.6 | 29.0 | 6.4 | 1 | 78 | 1 |
| 10 q steps | 0.25 | 0 | 154 | yes | – | 103 | 0.162 | 75.7 | 77.9 | 44.0 | 5.0 | 2 | 93 | 2 |
| 10 q steps | 0.5 | 0 | 241 | yes | – | 143 | 0.216 | 65.7 | 72.9 | 57.9 | 5.7 | 1 | 105 | 1 |
| 10 q steps | 1 | 0 | 302 | yes | – | 165 | 0.327 | 46.4 | 71.4 | 90.0 | 6.4 | 28 | 152 | 2 |
| baseline (3 q steps) | 0.1 | 0 | 150 | yes | – | 98 | 0.130 | 57.9 | 56.4 | 78.0 | 2.1 | 7 | 44 | 2 |
| baseline (3 q steps) | 0.25 | 0 | 150 | yes | – | 122 | 0.136 | 57.9 | 73.6 | 62.0 | 6.4 | 18 | 47 | 2 |
| baseline (3 q steps) | 0.5 | 0 | 152 | yes | – | 74 | 0.209 | 66.4 | 77.9 | 31.0 | 5.7 | 88 | 43 | 2 |
| baseline (3 q steps) | 0.8 | 0 | 151 | yes | – | 121 | 0.314 | 70.7 | 75.0 | 42.0 | 5.7 | 22 | 45 | 2 |
| baseline (3 q steps) | 1 | 0 | 150 | yes | – | 149 | 0.349 | 57.9 | 72.9 | 67.5 | 2.1 | 4 | 46 | 2 |
