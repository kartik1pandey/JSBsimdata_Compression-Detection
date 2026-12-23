# Cruise Lab

Minimal JSBSim generator and viewer for synthetic B747 **cruise-phase** flight data. Each flight is either normal or carries an **observation anomaly** (a sensor corrupted before the autopilot reads it) or a **control anomaly** (a command corrupted after the autopilot issues it).

```
..\.venv\Scripts\python -m lab.generate          # demo: 20 flights + normal twins, ~1 min
..\.venv\Scripts\python viewer\server.py         # open http://localhost:8050
```

- Every flight logs all ~680 JSBSim properties at 4 Hz, of which ~329 change in flight. It also logs the 9 sensor readings the autopilot uses, the autopilot commands and the flight plan.
- Each anomalous flight also has a normal twin: same seed, same turbulence, no anomaly. Before onset the twin is identical to the flight, sample for sample.
- The viewer has a flight drop-down and four chart panels with any channel. It shows the anomaly window, the twin and true-value overlays, and per-channel roles (injection point, strong, moderate or weak response).

Training data for the task-aware QCD code: `..\.venv\Scripts\python -m lab.qcd_dataset`, then `-m lab.qcd_check` (see [docs/06_qcd_dataset.md](docs/06_qcd_dataset.md)).

Full documentation: [docs/README.md](docs/README.md), also served at http://localhost:8050/docs.html.

## Task-aware compression + change detection (`qcd_spec/`)

The supervisor's task-aware compression method, implemented from the spec and trained on the `qcd_pure` dataset
(built with `python -m lab.qcd_pure`; the data itself is not in this repository):

- `qcd_spec/spec_run.py`: one training run (encoder f, decoder g, likelihood models q0/q1, CUSUM calibration and test).
- `qcd_spec/models.py`: transformer / GRU / TCN / linear backbones, diagonal-Gaussian and mixture-of-Gaussians heads.
- `qcd_spec/report_full.py`: pools every result into `qcd_spec/results/FULL_TABLES.md` and `qcd_spec/docs/figs/full/`.
- `qcd_spec/plot_runs.py`: per-run dashboards (train vs validation losses, codes, CUSUM).
- `qcd_spec/docs/GUIDE.md`, `EXPLAIN.md` and `FIGURES.md`: what every term, figure and number means.
- `qcd_spec/make_more_figures.py`: architecture diagrams and the cross-variation result figures (`docs/figs/more/`).

```
set QCD_DATA=path\to\qcd_pure
python qcd_spec\spec_run.py --pipeline cae --enc tf --q tf --k 8 --lam 0.1 --head mog --enc-out linear --seed 0
python qcd_spec\report_full.py
```

### Progress up to 2026-12-23 (current best: see `qcd_spec/REPRODUCE.md`)

New since 2026-12-09:

- **10q**: q0/q1 take 10 steps per encoder step in S2 (`--inner 10`), instead of 3.
- **Training runs until the loss settles**, using one of two stop rules:
  - plateau (`--plateau 15 --pl-cuts 0`, driver `srv10.py`);
  - trend (`--trend-min 150`, `runpod_job.sh`).
- **Full 3-seed λ sweep**: 10 λ values × {10q, baseline} = 60 runs, each followed by the F2 fine-tune.
  - Table: `qcd_spec/results/SETTLED_20261219.md`.
  - Figures: `qcd_spec/docs/figs/settled_final/` and `deck_final/`.
- **Best result**: 10q at λ = 0.5 detects 81.9 ± 4.7 % of faults (3 seeds), with median delay 25 s, MSE 0.204 and test FAR 7.1 %. The uncompressed reference detects 70.7 %.
- **Also tried and kept for the record**: learning-rate pairs and other fixes (`results/alpha`, `results/fixes`, `KEY_FIXES_20261216.md`).

### Progress up to 2026-12-09

Main pipeline: a transformer encoder compresses 297 channels to d = 8 or 64 numbers, a conv decoder reconstructs
them, and two causal-transformer mixture-of-Gaussians densities q0/q1 give the score s_t = log q1 − log q0. A CUSUM
on s_t raises the alarm. The threshold h is calibrated on 140 validation normal flights (α = 0.05, Algorithms 1–4,
`qcd_spec/calib.py`). False alarms are checked on 140 test normal flights and detection on 140 test fault flights.

What was fixed, in order:

1. **BatchNorm shortcut** (`--bnmix`, test: `bn_check.py`): normal and fault batches were encoded separately, so
   the BatchNorm statistics leaked the class. They are now encoded in one batch.
2. **Supervisor loss** with the J1 and J0 terms (`--j0term`), plus a per-flight J soft cap (`--jcap 5`).
3. **q fine-tune** (`finetune_q.py` → `finetune_q2.py`): encoder and decoder are frozen, so MSE does not change.
   q0/q1 are retrained with the NLL plus a hinge on each flight's mean score, and F2 adds a hinge on each normal
   flight's worst 50 s window. The kept epoch is the one with the best validation detection rate; the old rule
   kept epoch −1.
4. **Three seeds** per setting (`srv4.py`, `srv5.py`, `srv6.py`) to separate real effects from training noise.

Results for d = 8, F2 fine-tune, mean ± sd over 3 seeds (`qcd_spec/results/SEEDS_20261209.md`, figures in
`qcd_spec/docs/figs/seeds/` and `tradeoff/`):

| λ | MSE | Detection % | Median delay (s) | Test false alarms % |
|---|---|---|---|---|
| 0.1 | 0.128 | 60.5 ± 5.0 | 26.2 | 3.1 |
| 0.35 | 0.163 | 71.7 ± 11.3 | 27.8 | 3.3 |
| 0.65 | 0.243 | 73.6 ± 5.1 | 34.4 | 5.0 |
| 0.8 | 0.301 | 74.0 ± 4.9 | 26.0 | 6.4 |
| 1 | 0.344 | 66.9 ± 2.4 | 32.3 | 7.4 |
| uncompressed (297 ch., 1 seed) | – | 70.7 | 39.5 | 2.9 |

MSE rises steadily with λ. Detection rises to about λ 0.35, stays flat at about 72–74 % up to 0.8, then falls. With
140 test flights the 95 % interval is about ±8 points, so smaller zig-zags are noise.

Known issues:
- A few turning or gusty normal flights set h.
- The validation loss jumps whenever validation J1 ≤ 0, because the log barrier hits its cap.

See `presentation/progress_20261209/` (deck and figures) and `qcd_spec/results/SUMMARY_20261126.md`.

| Path | What it is |
|---|---|
| `qcd_spec/finetune_q2.py`, `diagnose.py` | fine-tune with validation-DR epoch choice and window hinge; per-model threshold diagnostics |
| `qcd_spec/make_seed_table.py`, `make_seed_figs.py`, `make_tradeoff.py` | seed table, λ plots, delay-vs-MSE trade-off |
| `qcd_spec/results/{j0bm,regbm,j0ln,j0}_grid/`, `ft_*/`, `ft2_j0bm/`, `calib/` | run JSONs (metrics, config, per-epoch log) and calibrations |
| `presentation/qcd_20261130/` | 35-slide Beamer deck (2026-11-30) |
| `presentation/progress_20261209/` | progress deck (PPTX/PDF), built by `build_deck.js` from `make_progress_figs.py` figures |
| `demo/` | flight replay animation, narrated video builder, FlightGear 3-D replay/showcase scripts (videos not tracked) |
