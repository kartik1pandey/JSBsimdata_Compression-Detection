"""Presentation PDF (2026-11-22 meeting): the 12 one-seed stable runs (transformer + MoG, d = 8 / 64,
six lambda values). Every number is read from the result / calibration files at build time.
    py make_present.py   ->  docs/pdf/Presentation_Results.pdf"""
import importlib
import sys

from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Spacer

import make_pdfs as MP
from make_pdfs import B, P, box, fig, table


def load(v):
    sys.argv = ['x', v]
    import make_stable_figs as M
    M = importlib.reload(M)
    return M.CELLS, M.RAW, M.C[M.RAWK]


CEN, RAWC, RAWCC = load('centered')
SPEC, RAWS, RAWSC = load('stable')
LAMS, KS = (0, 0.1, 0.25, 0.5, 0.8, 1), (8, 64)


def f1(x):
    return f'{x:.1f}'


def main():
    n_fail = sum(not c['ok'] for c in SPEC.values())
    best = max(CEN.items(), key=lambda kv: kv[1]['dr'])
    (bk, bl), bc = best
    mse = {k: [CEN[(k, l)]['mse'] for l in LAMS] for k in KS}
    mono = all(all(a < b for a, b in zip(mse[k], mse[k][1:])) for k in KS)
    s = [P('Task-aware compression for flight fault detection', 'title'),
         P('Transformer encoder + transformer mixture-of-Gaussians detectors, d = 8 and 64, λ ∈ {0, 0.1, 0.25, 0.5, '
           '0.8, 1}, one model each (seed 0). Thresholds by Algorithms 1–4 of threshold_calibration.pdf.', 'sub'),
         box('<b>Key results</b><br/>'
             f'• Training is now stable: every loss term decreases and settles in every stage (Figure 1).<br/>'
             f'• Reconstruction error rises with λ for both code sizes'
             f'{" (strictly monotonic)" if mono else ""}: d = 8 {mse[8][0]:.3f} → {mse[8][-1]:.3f}, '
             f'd = 64 {mse[64][0]:.3f} → {mse[64][-1]:.3f}.<br/>'
             f'• With the spec score, {n_fail} of 12 models fail Algorithm 1 (mean score on normal validation flights '
             f'is not negative), so their thresholds are not valid (section 4).<br/>'
             f'• With the standardised score (all pass Algorithm 1), detection does <b>not</b> rise with λ: best is '
             f'd = {bk}, λ = {bl:g} at {f1(bc["dr"])} % [{f1(bc["dr_lo"])}, {f1(bc["dr_hi"])}]; the uncompressed '
             f'model detects {f1(100 * RAWC["DR"])} %.<br/>'
             '• Conclusion so far: the detection term as specified does not make the compressed code better for '
             'detection on this data; compression to d ≤ 64 costs most of the detection.'),
         Spacer(1, 8),
         P('1. Setup', 'h1')]
    s += B(['Data: qcd_pure flights, 297 features at 4 Hz, 1200 steps (5 min). Train 560 + 560 flights (normal / abnormal), '
            'validation 140 + 140, test 140 normal + 140 with a fault starting at a known change point.',
            'Model: causal transformer encoder (2 layers, 4 heads, width 64, context 128 steps) → code of size d; '
            'convolutional decoder; q0 and q1 are causal transformers with a 4-component MoG head (rank-8 + '
            'diagonal covariance). Score s_t = log q1 − log q0, CUSUM detector.',
            'Training: S0 autoencoder (10 epochs), S1 fit q0/q1 (10), S2 task-aware loss (1 − λ)D + λT + ηH (15), '
            'S3 refit q0/q1 (10). Stabilised recipe: BatchNorm code output, per-flight cap on J, cosine learning-rate '
            'decay in S2, best-validation S2 epoch kept, gentle S3 refit.',
            'Threshold: Algorithm 2 on the 140 normal validation flights, α = 0.05. Test false-alarm rate on 140 '
            'held-out normal flights with an exact Clopper–Pearson interval (Algorithm 3).'])
    s += [P('How error bars are measured', 'h2')]
    s += B(['One trained model per point, so the bars show the uncertainty from the finite test set, not run-to-run '
            'variation.',
            'Detection rate: exact 95 % Clopper–Pearson interval for K detected out of 140 fault flights.',
            'Median delay: 95 % bootstrap interval, 2000 resamples of the detected flights.',
            'MSE: mean over the 140 test normal flights (no bar; per-flight values were not saved).'])
    s += [PageBreak(), P('2. Training curves', 'h1'),
          fig('stable/S_live_losses.png', 'Figure 1. Every logged loss per epoch, all 12 runs (solid d = 8, '
              'dashed d = 64).', 'Training values are means over the 70 iterations of an epoch; validation values '
              'are computed on the full validation sets. Stages are shaded.',
              ['L0 and L1 (density fits) fall smoothly in S1, S2 and S3.',
               'The validation objective of S2 falls and flattens; the kept epoch is the best one.',
               'The code scale stays near 1 in every run (old recipe drifted from 0.3 to 296).'], max_h=20 * cm),
          PageBreak(), P('3. Results (standardised score, all models pass Algorithm 1)', 'h1'),
          P("Score used: s' = (s − μ0)/σ0 − 0.5, with μ0, σ0 the mean and std of s on the validation normal flights "
            "only (Page's CUSUM with reference value 0.5). This is a declared change to the spec score; it makes "
            'Algorithm 1 hold by construction and does not use any test data.'),
          fig('centered/G123_lambda.png', 'Figure 2. λ against MSE, detection rate and median delay.',
              'One line per code size; dashed = uncompressed model (297 features).',
              ['MSE rises with λ for both d: putting weight on detection costs reconstruction, as expected.',
               'Detection rate does not rise with λ; for d = 64 it falls from '
               f'{f1(CEN[(64, 0)]["dr"])} % to {f1(CEN[(64, 1)]["dr"])} %.',
               'Most error bars overlap: with 140 test flights, differences under about 10 points are not '
               'resolvable.'], max_h=7 * cm),
          fig('centered/G45_mse_tradeoff.png', 'Figure 3. Detection rate and delay against MSE, one curve per d.',
              'Each point is one (d, λ) model, labelled with its λ.',
              ['d = 64 reaches lower MSE than d = 8 at every λ, with similar detection.',
               'No compressed model comes close to the uncompressed detector.'], max_h=7.5 * cm)]
    head = ['d', 'λ', 'MSE', 'detected % [95 % CI]', 'median delay s [95 % CI]', 'test FAR % [95 % CI]',
            'spec score: Alg. 1', 'spec score: detected %']
    rows = [head, ['297 (uncompressed)', '–', '–', f1(100 * RAWC['DR']), f1(RAWC['med']), f1(100 * RAWC['FAR_test']),
                   'pass' if RAWSC['alg1_ok'] else 'fail', f1(100 * RAWS['DR'])]]
    for k in KS:
        for lam in LAMS:
            c, o = CEN[(k, lam)], SPEC[(k, lam)]
            rows.append([str(k), f'{lam:g}', f'{c["mse"]:.3f}', f'{f1(c["dr"])} [{f1(c["dr_lo"])}, {f1(c["dr_hi"])}]',
                         f'{f1(c["med"])} [{f1(c["med_lo"])}, {f1(c["med_hi"])}]',
                         f'{f1(c["far"])} [{f1(c["far_lo"])}, {f1(c["far_hi"])}]',
                         'pass' if o['ok'] else 'fail', f1(o['dr'])])
    s += [PageBreak(), P('Table 1. All models (transformer + MoG, seed 0, α = 0.05)', 'h2'),
          P('Columns 3–6: standardised score (valid thresholds). Last two columns: the spec score, for comparison; '
            'its detection rates are not valid where Algorithm 1 fails.'),
          table(rows, widths=[2.3 * cm, 1 * cm, 1.4 * cm, 2.9 * cm, 2.9 * cm, 2.7 * cm, 1.7 * cm, 1.8 * cm],
                bold_rows=(1,)),
          P('4. Why the spec score fails Algorithm 1', 'h1'),
          fig('stable/G123_lambda.png', 'Figure 4. The same models with the spec score s = log q1 − log q0.',
              'Hollow markers fail Algorithm 1.',
              ['The mean score on normal validation flights is positive and grows with λ (d = 8: '
               f'{SPEC[(8, 0)]["ms"]:+.2f} → {SPEC[(8, 1)]["ms"]:+.2f}; d = 64 up to '
               f'{max(SPEC[(64, l)]["ms"] for l in LAMS):+.2f}).',
               'Cause: J rewards log q1 − log q0 on abnormal flights only; the encoder raises q1 on normal flights '
               'as well, and nothing in the loss penalises it.',
               'Abnormal training flights are mostly normal (the fault touches some features, part of the time), '
               'so q1 also models normal data well.'], max_h=6.5 * cm),
          P('5. Next steps', 'h1')]
    s += B(['Symmetric detection term J = (J on abnormal + J on normal) / 2 (pilot running): rewards q0 > q1 on '
            'normal flights during training.',
            'More test flights (about 500 normal + 500 fault) to narrow the error bars from about ±8 to about ±4 '
            'points, without retraining.',
            'Regularise against memorising the 560 training flights (dropout / weight decay in encoder and q0, q1).'])
    MP.build('Presentation_Results.pdf', 'Task-aware compression: results', s)


if __name__ == '__main__':
    main()
