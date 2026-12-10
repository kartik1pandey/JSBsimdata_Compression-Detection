# Final table: transformer + MoG, thresholds from Algorithms 1-4 (alpha = 0.05)

Mean over 3 seeds (± sd). Test FAR CI: Clopper-Pearson on the pooled test normals of the 3 seeds (3 x 140 = 420 flights). Alg. 1 pass = seeds with mean LLR < 0 on validation normals.

| model | d | λ | MSE | detected % | median delay s | test FAR % [95 % CI] | Alg. 1 pass |
|---|---|---|---|---|---|---|---|
| Uncompressed MoG | 297 | – | 0 | 68 ± 3 | 41 | 5.5 [3.5, 8.1] | 2/3 |
| Transformer + MoG | 2 | 0 | 0.238 | 14 ± 2 | 93 | 6.7 [4.5, 9.5] | 3/3 |
| Transformer + MoG | 2 | 0.25 | 0.285 | 18 ± 10 | 68 | 5.0 [3.1, 7.5] | 2/3 |
| Transformer + MoG | 4 | 0 | 0.189 | 19 ± 4 | 74 | 7.4 [5.1, 10.3] | 3/3 |
| Transformer + MoG | 4 | 0.1 | 0.178 | 38 ± 10 | 41 | 6.9 [4.7, 9.8] | 3/3 |
| Transformer + MoG | 4 | 0.25 | 0.278 | 14 ± 6 | 78 | 5.7 [3.7, 8.4] | 1/3 |
| Transformer + MoG | 4 | 0.5 | 0.333 | 11 ± 4 | 87 | 6.0 [3.9, 8.7] | 2/3 |
| Transformer + MoG | 4 | 0.75 | 0.361 | 9 ± 3 | 117 | 6.7 [4.5, 9.5] | 0/3 |
| Transformer + MoG | 4 | 1 | 0.418 | 6 ± 4 | 102 | 2.6 [1.3, 4.6] | 1/3 |
| Transformer + MoG | 8 | 0 | 0.141 | 32 ± 7 | 53 | 5.7 [3.7, 8.4] | 3/3 |
| Transformer + MoG | 8 | 0.1 | 0.130 | 51 ± 7 | 34 | 4.8 [2.9, 7.3] | 3/3 |
| Transformer + MoG | 8 | 0.25 | 0.175 | 33 ± 10 | 34 | 1.9 [0.8, 3.7] | 2/3 |
| Transformer + MoG | 8 | 0.5 | 0.448 | 21 ± 3 | 75 | 6.7 [4.5, 9.5] | 2/3 |
| Transformer + MoG | 8 | 0.75 | 0.382 | 13 ± 4 | 96 | 5.5 [3.5, 8.1] | 0/3 |
| Transformer + MoG | 8 | 1 | 0.392 | 10 ± 3 | 91 | 8.1 [5.7, 11.1] | 1/3 |
| Transformer + MoG | 16 | 0 | 0.091 | 38 ± 1 | 44 | 7.4 [5.1, 10.3] | 3/3 |
| Transformer + MoG | 16 | 0.1 | 0.094 | 42 ± 10 | 36 | 7.1 [4.9, 10.0] | 3/3 |
| Transformer + MoG | 16 | 0.25 | 0.108 | 45 ± 4 | 26 | 7.9 [5.5, 10.9] | 3/3 |
| Transformer + MoG | 16 | 0.5 | 0.246 | 34 ± 13 | 37 | 5.5 [3.5, 8.1] | 2/3 |
| Transformer + MoG | 16 | 0.75 | 0.552 | 19 ± 6 | 74 | 5.2 [3.3, 7.8] | 3/3 |
| Transformer + MoG | 16 | 1 | 0.384 | 5 ± 2 | 131 | 5.5 [3.5, 8.1] | 1/3 |
| Transformer + MoG | 32 | 0 | 0.079 | 35 ± 4 | 52 | 8.6 [6.1, 11.7] | 2/3 |
| Transformer + MoG | 32 | 0.1 | 0.089 | 37 ± 7 | 54 | 5.5 [3.5, 8.1] | 2/3 |
| Transformer + MoG | 32 | 0.25 | 0.086 | 36 ± 16 | 40 | 6.4 [4.3, 9.2] | 3/3 |
| Transformer + MoG | 32 | 0.5 | 0.107 | 43 ± 3 | 29 | 6.4 [4.3, 9.2] | 3/3 |
| Transformer + MoG | 32 | 0.75 | 0.247 | 32 ± 8 | 37 | 4.8 [2.9, 7.3] | 3/3 |
| Transformer + MoG | 32 | 1 | 0.338 | 28 ± 7 | 43 | 6.2 [4.1, 8.9] | 2/3 |
| Transformer + MoG | 64 | 0 | 0.074 | 31 ± 0 | 49 | 5.2 [3.3, 7.8] | 3/3 |
| Transformer + MoG | 64 | 0.25 | 0.081 | 36 ± 4 | 51 | 5.5 [3.5, 8.1] | 2/3 |
| Transformer + MoG | 128 | 0 | 0.078 | 37 ± 7 | 74 | 7.9 [5.5, 10.9] | 1/3 |
| Transformer + MoG | 128 | 0.25 | 0.098 | 34 ± 2 | 59 | 8.8 [6.3, 11.9] | 2/3 |
