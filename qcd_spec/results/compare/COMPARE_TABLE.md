# Model comparison (all numbers: mean ± sd over 3 seeds, test set)

Threshold: smallest h with ≤ 5 % false alarms on the 140 validation normal flights (binary search). False alarm % = test normal flights that alarm. Detected % and median delay on the 140 test change flights. MSE = reconstruction error on test normal flights (normalised units). Seeds valid = seeds whose q0/q1 pass the sign check (CE01 > CE00 and CE10 > CE11). Raw = same detector on all 297 channels.

## k = 8 numbers per time step

| model | setting | MSE | false alarm % | detected % | median delay s | seeds valid |
|---|---|---|---|---|---|---|
| Transformer + MoG q (supervisor spec) | none (raw transformer + MoG q, 297 ch) | 0 (no compression) | 5.5 ± 1.9 | 68 ± 3 | 41 ± 6 | 2/3 |
| Transformer + MoG q (supervisor spec) | λ = 0 | 0.141 ± 0.003 | 5.7 ± 2.0 | 32 ± 7 | 53 ± 4 | 3/3 |
| Transformer + MoG q (supervisor spec) | λ = 0.25 | 0.175 ± 0.015 | 1.9 ± 0.7 | 33 ± 10 | 34 ± 16 | 3/3 |
| Transformer + MoG q (supervisor spec) | λ = 0.5 | 0.448 ± 0.187 | 6.7 ± 3.6 | 21 ± 3 | 75 ± 17 | 2/3 |
| Transformer + MoG q (supervisor spec) | λ = 0.75 | 0.382 ± 0.005 | 5.5 ± 0.3 | 13 ± 4 | 96 ± 5 | 0/3 |
| Transformer + MoG q (supervisor spec) | λ = 1 | 0.392 ± 0.011 | 8.1 ± 1.9 | 10 ± 3 | 91 ± 33 | 0/3 |
| TCN encoder + TCN q | none (raw TCN q, 297 ch) | 0 (no compression) | 8.8 ± 0.9 | 61 ± 2 | 44 ± 2 | 3/3 |
| TCN encoder + TCN q | λ = 0 | 0.157 ± 0.002 | 3.6 ± 1.5 | 13 ± 3 | 55 ± 8 | 3/3 |
| TCN encoder + TCN q | λ = 0.25 | 0.178 ± 0.002 | 4.8 ± 1.7 | 25 ± 6 | 6 ± 2 | 3/3 |
| TCN encoder + TCN q | λ = 0.5 | 0.240 ± 0.013 | 3.3 ± 1.9 | 26 ± 4 | 12 ± 14 | 2/3 |
| TCN encoder + TCN q | λ = 0.75 | 0.303 ± 0.041 | 5.2 ± 1.5 | 18 ± 10 | 79 ± 55 | 0/3 |
| TCN encoder + TCN q | λ = 1 | 0.375 ± 0.008 | 4.8 ± 1.5 | 13 ± 5 | 101 ± 50 | 0/3 |
| GRU encoder + TCN q | none (raw TCN q, 297 ch) | 0 (no compression) | 8.8 ± 0.9 | 61 ± 2 | 44 ± 2 | 3/3 |
| GRU encoder + TCN q | λ = 0 | 0.145 ± 0.004 | 3.8 ± 0.7 | 12 ± 2 | 57 ± 13 | 3/3 |
| GRU encoder + TCN q | λ = 0.25 | 0.184 ± 0.004 | 6.7 ± 0.9 | 27 ± 2 | 20 ± 16 | 3/3 |
| GRU encoder + TCN q | λ = 0.5 | 0.217 ± 0.002 | 4.3 ± 1.2 | 26 ± 8 | 20 ± 21 | 1/3 |
| GRU encoder + TCN q | λ = 0.75 | 0.255 ± 0.020 | 5.5 ± 0.7 | 23 ± 4 | 31 ± 11 | 0/3 |
| GRU encoder + TCN q | λ = 1 | 0.314 ± 0.006 | 4.0 ± 1.3 | 12 ± 2 | 40 ± 27 | 0/3 |

## Detected % by code size k

| model | λ | k = 4 | k = 8 | k = 16 | k = 32 |
|---|---|---|---|---|---|
| Transformer + MoG q (supervisor spec) | 0 | 19 ± 4 | 32 ± 7 | 38 ± 1 | 35 ± 4 * |
| Transformer + MoG q (supervisor spec) | 0.25 | 14 ± 6 * | 33 ± 10 | 45 ± 4 | 36 ± 16 * |
| Transformer + MoG q (supervisor spec) | 0.5 | 11 ± 4 * | 21 ± 3 * | 34 ± 13 * | 43 ± 3 |
| Transformer + MoG q (supervisor spec) | 0.75 | 9 ± 3 * | 13 ± 4 * | 19 ± 6 | 32 ± 8 |
| Transformer + MoG q (supervisor spec) | 1 | 6 ± 4 * | 10 ± 3 * | 5 ± 2 * | 28 ± 7 * |
| TCN encoder + TCN q | 0 | 11 ± 3 | 13 ± 3 | 24 ± 2 | 24 ± 2 |
| TCN encoder + TCN q | 0.25 | 8 ± 2 * | 25 ± 6 | 30 ± 3 * | 26 ± 3 |
| TCN encoder + TCN q | 0.5 | 6 ± 3 * | 26 ± 4 * | 28 ± 3 | 32 ± 3 * |
| TCN encoder + TCN q | 0.75 | 5 ± 1 * | 18 ± 10 * | 25 ± 14 * | 25 ± 1 * |
| TCN encoder + TCN q | 1 | 3 ± 1 * | 13 ± 5 * | 8 ± 1 * | 10 ± 2 * |
| GRU encoder + TCN q | 0 | 11 ± 1 | 12 ± 2 | 30 ± 2 * | 30 ± 6 * |
| GRU encoder + TCN q | 0.25 | 18 ± 8 * | 27 ± 2 | 26 ± 4 | 27 ± 4 * |
| GRU encoder + TCN q | 0.5 | 9 ± 5 * | 26 ± 8 * | 23 ± 7 * | 26 ± 3 * |
| GRU encoder + TCN q | 0.75 | 5 ± 2 * | 23 ± 4 * | 21 ± 9 * | 31 ± 15 * |
| GRU encoder + TCN q | 1 | 6 ± 1 * | 12 ± 2 * | 16 ± 6 * | 19 ± 10 * |

\* = at least one seed fails the sign check.

## MSE by code size k

| model | λ | k = 4 | k = 8 | k = 16 | k = 32 |
|---|---|---|---|---|---|
| Transformer + MoG q (supervisor spec) | 0 | 0.189 ± 0.004 | 0.141 ± 0.003 | 0.091 ± 0.003 | 0.079 ± 0.002 * |
| Transformer + MoG q (supervisor spec) | 0.25 | 0.278 ± 0.052 * | 0.175 ± 0.015 | 0.108 ± 0.022 | 0.086 ± 0.004 * |
| Transformer + MoG q (supervisor spec) | 0.5 | 0.333 ± 0.009 * | 0.448 ± 0.187 * | 0.246 ± 0.126 * | 0.107 ± 0.041 |
| Transformer + MoG q (supervisor spec) | 0.75 | 0.361 ± 0.022 * | 0.382 ± 0.005 * | 0.552 ± 0.170 | 0.247 ± 0.117 |
| Transformer + MoG q (supervisor spec) | 1 | 0.418 ± 0.075 * | 0.392 ± 0.011 * | 0.384 ± 0.000 * | 0.338 ± 0.033 * |
| TCN encoder + TCN q | 0 | 0.242 ± 0.003 | 0.157 ± 0.002 | 0.115 ± 0.003 | 0.105 ± 0.009 |
| TCN encoder + TCN q | 0.25 | 0.314 ± 0.039 * | 0.178 ± 0.002 | 0.151 ± 0.013 * | 0.125 ± 0.004 |
| TCN encoder + TCN q | 0.5 | 0.322 ± 0.033 * | 0.240 ± 0.013 * | 0.195 ± 0.009 | 0.173 ± 0.008 * |
| TCN encoder + TCN q | 0.75 | 0.352 ± 0.022 * | 0.303 ± 0.041 * | 0.303 ± 0.025 * | 0.263 ± 0.030 * |
| TCN encoder + TCN q | 1 | 0.370 ± 0.021 * | 0.375 ± 0.008 * | 0.372 ± 0.014 * | 0.347 ± 0.013 * |
| GRU encoder + TCN q | 0 | 0.234 ± 0.002 | 0.145 ± 0.004 | 0.114 ± 0.004 * | 0.105 ± 0.002 * |
| GRU encoder + TCN q | 0.25 | 0.257 ± 0.005 * | 0.184 ± 0.004 | 0.146 ± 0.005 | 0.143 ± 0.010 * |
| GRU encoder + TCN q | 0.5 | 0.290 ± 0.012 * | 0.217 ± 0.002 * | 0.211 ± 0.008 * | 0.167 ± 0.016 * |
| GRU encoder + TCN q | 0.75 | 0.353 ± 0.036 * | 0.255 ± 0.020 * | 0.242 ± 0.009 * | 0.253 ± 0.020 * |
| GRU encoder + TCN q | 1 | 0.344 ± 0.021 * | 0.314 ± 0.006 * | 0.316 ± 0.017 * | 0.305 ± 0.026 * |

\* = at least one seed fails the sign check.

## False alarm % by code size k

| model | λ | k = 4 | k = 8 | k = 16 | k = 32 |
|---|---|---|---|---|---|
| Transformer + MoG q (supervisor spec) | 0 | 7.4 ± 0.9 | 5.7 ± 2.0 | 7.4 ± 1.8 | 8.6 ± 2.1 * |
| Transformer + MoG q (supervisor spec) | 0.25 | 5.7 ± 1.5 * | 1.9 ± 0.7 | 7.9 ± 1.5 | 6.4 ± 1.2 * |
| Transformer + MoG q (supervisor spec) | 0.5 | 6.0 ± 1.8 * | 6.7 ± 3.6 * | 5.5 ± 1.8 * | 6.4 ± 1.7 |
| Transformer + MoG q (supervisor spec) | 0.75 | 6.7 ± 1.2 * | 5.5 ± 0.3 * | 5.2 ± 0.7 | 4.8 ± 1.9 |
| Transformer + MoG q (supervisor spec) | 1 | 2.6 ± 1.5 * | 8.1 ± 1.9 * | 5.5 ± 0.3 * | 6.2 ± 2.4 * |
| TCN encoder + TCN q | 0 | 9.0 ± 3.4 | 3.6 ± 1.5 | 5.7 ± 1.0 | 4.8 ± 0.7 |
| TCN encoder + TCN q | 0.25 | 5.2 ± 1.2 * | 4.8 ± 1.7 | 5.5 ± 0.7 * | 4.0 ± 0.3 |
| TCN encoder + TCN q | 0.5 | 6.0 ± 2.0 * | 3.3 ± 1.9 * | 2.9 ± 1.2 | 6.2 ± 1.3 * |
| TCN encoder + TCN q | 0.75 | 5.7 ± 1.2 * | 5.2 ± 1.5 * | 4.3 ± 1.2 * | 6.2 ± 2.0 * |
| TCN encoder + TCN q | 1 | 3.8 ± 1.9 * | 4.8 ± 1.5 * | 5.0 ± 1.5 * | 5.0 ± 1.2 * |
| GRU encoder + TCN q | 0 | 6.7 ± 2.0 | 3.8 ± 0.7 | 4.5 ± 0.9 * | 5.0 ± 0.0 * |
| GRU encoder + TCN q | 0.25 | 7.4 ± 2.0 * | 6.7 ± 0.9 | 5.0 ± 1.5 | 5.0 ± 1.0 * |
| GRU encoder + TCN q | 0.5 | 3.6 ± 2.5 * | 4.3 ± 1.2 * | 5.5 ± 1.9 * | 3.3 ± 1.3 * |
| GRU encoder + TCN q | 0.75 | 5.5 ± 2.2 * | 5.5 ± 0.7 * | 5.2 ± 2.0 * | 4.5 ± 0.7 * |
| GRU encoder + TCN q | 1 | 8.8 ± 2.4 * | 4.0 ± 1.3 * | 5.0 ± 1.5 * | 3.3 ± 2.6 * |

\* = at least one seed fails the sign check.

## Median delay s by code size k

| model | λ | k = 4 | k = 8 | k = 16 | k = 32 |
|---|---|---|---|---|---|
| Transformer + MoG q (supervisor spec) | 0 | 74 ± 8 | 53 ± 4 | 44 ± 5 | 52 ± 8 * |
| Transformer + MoG q (supervisor spec) | 0.25 | 78 ± 44 * | 34 ± 16 | 26 ± 3 | 40 ± 12 * |
| Transformer + MoG q (supervisor spec) | 0.5 | 87 ± 30 * | 75 ± 17 * | 37 ± 21 * | 29 ± 8 |
| Transformer + MoG q (supervisor spec) | 0.75 | 117 ± 50 * | 96 ± 5 * | 74 ± 36 | 37 ± 15 |
| Transformer + MoG q (supervisor spec) | 1 | 102 ± 29 * | 91 ± 33 * | 131 ± 13 * | 43 ± 8 * |
| TCN encoder + TCN q | 0 | 86 ± 38 | 55 ± 8 | 49 ± 7 | 53 ± 5 |
| TCN encoder + TCN q | 0.25 | 103 ± 15 * | 6 ± 2 | 9 ± 2 * | 14 ± 9 |
| TCN encoder + TCN q | 0.5 | 77 ± 8 * | 12 ± 14 * | 7 ± 3 | 5 ± 3 * |
| TCN encoder + TCN q | 0.75 | 96 ± 12 * | 79 ± 55 * | 48 ± 28 * | 16 ± 10 * |
| TCN encoder + TCN q | 1 | 78 ± 40 * | 101 ± 50 * | 117 ± 13 * | 105 ± 17 * |
| GRU encoder + TCN q | 0 | 61 ± 14 | 57 ± 13 | 47 ± 3 * | 57 ± 8 * |
| GRU encoder + TCN q | 0.25 | 57 ± 40 * | 20 ± 16 | 52 ± 17 | 65 ± 11 * |
| GRU encoder + TCN q | 0.5 | 104 ± 19 * | 20 ± 21 * | 47 ± 57 * | 48 ± 21 * |
| GRU encoder + TCN q | 0.75 | 65 ± 52 * | 31 ± 11 * | 52 ± 53 * | 41 ± 21 * |
| GRU encoder + TCN q | 1 | 74 ± 29 * | 40 ± 27 * | 66 ± 31 * | 52 ± 29 * |

\* = at least one seed fails the sign check.
