| variant (k = 8) | λ | seeds | valid | detected % | median delay s | test FA % | MSE |
|---|---|---|---|---|---|---|---|
| TCN enc, LayerNorm out, diagonal q | 0 | 3 | 3/3 | 13 ± 3 | 55 | 3.6 | 0.157 |
| TCN enc, LayerNorm out, diagonal q | 0.1 | 3 | 3/3 | 20 ± 3 | 25 | 4.5 | 0.173 |
| TCN enc, LayerNorm out, diagonal q | 0.25 | 3 | 3/3 | 25 ± 6 | 6 | 4.8 | 0.178 |
| TCN enc, linear out, diagonal q  [X1] | 0 | 3 | 3/3 | 17 ± 2 | 42 | 4.3 | 0.135 |
| TCN enc, linear out, diagonal q  [X1] | 0.1 | 3 | 3/3 | 25 ± 9 | 44 | 5.7 | 0.145 |
| TCN enc, linear out, diagonal q  [X1] | 0.25 | 3 | 3/3 | 23 ± 6 | 26 | 4.3 | 0.164 |
| GRU enc, LayerNorm out, diagonal q | 0 | 3 | 3/3 | 12 ± 2 | 57 | 3.8 | 0.145 |
| GRU enc, LayerNorm out, diagonal q | 0.25 | 3 | 3/3 | 27 ± 2 | 20 | 6.7 | 0.184 |
| GRU enc, linear out, diagonal q  [X1] | 0 | 3 | 3/3 | 23 ± 4 | 48 | 5.7 | 0.136 |
| GRU enc, linear out, diagonal q  [X1] | 0.1 | 3 | 3/3 | 20 ± 3 | 53 | 4.3 | 0.156 |
| GRU enc, linear out, diagonal q  [X1] | 0.25 | 3 | 3/3 | 32 ± 10 | 28 | 4.3 | 0.173 |
| TCN enc + TCN q, MoG head, linear out  [X2] | 0 | 3 | 3/3 | 36 ± 2 | 41 | 9.0 | 0.141 |
| TCN enc + TCN q, MoG head, linear out  [X2] | 0.1 | 3 | 3/3 | 57 ± 13 | 22 | 3.1 | 0.127 |
| TCN enc + TCN q, MoG head, linear out  [X2] | 0.25 | 3 | 1/3 | 32 ± 14 | 51 | 5.5 | 0.188 |
| Transformer, MoG with 1 component  [X3] | 0 | 3 | 3/3 | 27 ± 2 | 64 | 4.0 | 0.138 |
| Transformer, MoG with 1 component  [X3] | 0.1 | 3 | 3/3 | 25 ± 5 | 39 | 3.8 | 0.143 |
| Transformer, MoG with 1 component  [X3] | 0.25 | 3 | 3/3 | 24 ± 3 | 32 | 3.6 | 0.168 |
| Transformer, MoG with 4 components (spec) | 0 | 5 | 5/5 | 31 ± 6 | 52 | 5.9 | 0.141 |
| Transformer, MoG with 4 components (spec) | 0.1 | 5 | 5/5 | 50 ± 6 | 35 | 3.9 | 0.127 |
| Transformer, MoG with 4 components (spec) | 0.25 | 5 | 4/5 | 34 ± 12 | 43 | 4.3 | 0.202 |
