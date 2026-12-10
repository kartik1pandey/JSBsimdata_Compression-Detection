// Progress deck, 9 Dec 2026. Run: NODE_PATH=<dir with pptxgenjs> node build_deck.js
const path = require('path');
const fs = require('fs');
const pptxgen = require('pptxgenjs');
const { applyTheme } = require(process.env.PPTX_SKILL + '/scripts/apply_theme.js');

const HERE = __dirname;
const ROOT = path.resolve(HERE, '..', '..');
const FIG = (p) => path.join(ROOT, p);
const OUT = path.join(HERE, 'Progress_2026-12-09.pptx');

const THEME = {
  name: 'Flight QCD', headFontFace: 'Cambria', bodyFontFace: 'Calibri',
  colors: {
    dk1: '0F172A', lt1: 'FFFFFF', dk2: '1E2761', lt2: 'F1F5F9',
    accent1: '2563EB', accent2: 'DC2626', accent3: '16A34A', accent4: 'F59E0B', accent5: '64748B', accent6: 'CADCFC',
    hlink: '2563EB', folHlink: '7C3AED',
  },
};

// seed table (F2 etc.) read from the CSV so no number is typed by hand
const csv = fs.readFileSync(path.join(ROOT, 'results', 'SEEDS_20261209.csv'), 'utf8').trim().split(/\r?\n/);
const hdr = csv[0].split(',');
const rows = csv.slice(1).map((l) => Object.fromEntries(l.split(',').map((v, i) => [hdr[i], v])));
const get = (d, lam, ver) => rows.find((r) => r.d === String(d) && Number(r.lambda) === lam && r.version === ver);
const pm = (m, s, p = 1) => `${Number(m).toFixed(p)} ± ${Number(s).toFixed(p)}`;

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE'; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = 'Progress update, 9 Dec 2026';
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: 'TITLE_DARK',
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.8, y: 2.2, w: 11.7, h: 1.6, fontSize: 38,
      color: C.background1, bold: true, valign: 'bottom', align: 'left', margin: 0 }, text: '' } },
    { placeholder: { options: { name: 'body', type: 'body', x: 0.8, y: 4.0, w: 11.7, h: 1.2, fontSize: 18,
      color: 'CADCFC', valign: 'top', margin: 0 }, text: '' } },
  ],
});
function contentLayout(name, tx) {
  pres.defineSlideMaster({
    title: name,
    background: { color: C.background1 },
    margin: [0.4, 0.5, 0.5, 0.5],
    objects: [
      { placeholder: { options: { name: 'title', type: 'title', x: tx, y: 0.3, w: 12.8 - tx, h: 0.8, fontSize: 26,
        color: C.text2, bold: true, valign: 'middle', align: 'left', margin: 0 }, text: '' } },
      { text: { text: 'Task-aware compression for quickest fault detection · progress 9 Dec 2026',
        options: { x: 0.5, y: 7.05, w: 9, h: 0.3, fontSize: 9, color: C.accent5, margin: 0 } } },
    ],
    slideNumber: { x: 12.3, y: 7.05, w: 0.6, h: 0.3, fontSize: 9, color: C.accent5, align: 'right' },
  });
}
contentLayout('CONTENT', 0.5);
contentLayout('CONTENT_NUM', 1.25);

let sec = '';
function slide(master, section) {
  if (section && section !== sec) { pres.addSection({ title: section }); sec = section; }
  return pres.addSlide({ masterName: master, sectionTitle: sec });
}
function badge(s, n, x, y, color) {
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.55, h: 0.55, fill: { color: color || C.accent2 }, line: { type: 'none' },
    objectName: `badge ${n}` });
  s.addText(String(n), { x, y, w: 0.55, h: 0.55, align: 'center', valign: 'middle', fontSize: 18, bold: true,
    color: C.background1, margin: 0, isTextBox: true });
}
function title(s, t, n) {
  if (n !== undefined) {
    badge(s, n, 0.5, 0.42);
    s.addText(t, { placeholder: 'title' });
  } else s.addText(t, { placeholder: 'title' });
}
function simpleBox(s, x, y, w, h, head, lines, color) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 },
    line: { color: color || C.accent1, width: 1.5 }, objectName: 'explain box' });
  const runs = [{ text: head, options: { bold: true, color: color || C.accent1, fontSize: 15, breakLine: true } }];
  lines.forEach((l, i) => runs.push({ text: l, options: { bullet: true, fontSize: 14, color: C.text1,
    breakLine: i < lines.length - 1, paraSpaceAfter: 4 } }));
  s.addText(runs, { x: x + 0.15, y: y + 0.1, w: w - 0.3, h: h - 0.2, valign: 'top', margin: 0, isTextBox: true });
}
function img(s, file, x, y, w, aspect, name) {
  s.addImage({ path: FIG(file), x, y, w, h: w / aspect, altText: name, objectName: name });
}

// 1 title
let s = slide('TITLE_DARK', 'Intro');
s.addText('Progress update: task-aware compression for quickest fault detection', { placeholder: 'title' });
s.addText('What we found, what we fixed, and the new results with 3 seeds per λ  ·  9 December 2026',
  { placeholder: 'body' });
s.addNotes('This deck covers the work since the 30 November snapshot. Four findings, two fixes to the q fine-tune, and a full lambda sweep with three seeds each. Everything is simulation (JSBSim B747), 140 test fault flights and 140 test normal flights per model.');

// 2 system
s = slide('CONTENT', 'Intro');
title(s, 'The system in one picture');
img(s, 'report/assets/fig_framework.png', 0.5, 1.3, 8.4, 2.28, 'pipeline diagram');
simpleBox(s, 9.2, 1.3, 3.65, 3.05, 'In simple words', [
  'Squeeze 297 telemetry channels into a code of 8 (or 64) numbers.',
  'Two small models, q0 (normal) and q1 (faulty), score every step: s > 0 means "looks faulty".',
  'CUSUM adds up the scores; alarm when the sum passes h.',
  'h is set so only 5 % of normal flights ever alarm.']);
s.addText([
  { text: 'λ', options: { bold: true, color: C.accent2 } },
  { text: ' decides what the encoder cares about: λ = 0 only reconstruction (MSE), λ = 1 only detection. ' },
  { text: 'Fine-tune', options: { bold: true, color: C.accent2 } },
  { text: ' = after training, freeze the encoder and retrain only q0, q1 so the scores have the right sign.' },
], { x: 0.5, y: 5.25, w: 12.3, h: 1.2, fontSize: 15, color: C.text1, margin: 0, isTextBox: true });
s.addNotes('Top row of the picture is what runs on each flight. Bottom row is how one model is trained: S0 autoencoder only, S1 fit q0 and q1, S2 joint training with the lambda loss, S3 refit q, then calibrate h. The fine-tune is an extra step after S3: encoder and decoder frozen, only q0 and q1 change, so the MSE does not change.');

// 3 where we were
s = slide('CONTENT', 'Intro');
title(s, 'Where we were on 30 November');
const stat = (x, big, small, color) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.4, w: 3.8, h: 2.1, rectRadius: 0.1, fill: { color: C.background2 },
    line: { type: 'none' }, objectName: 'stat card' });
  s.addText(big, { x, y: 1.5, w: 3.8, h: 1.1, align: 'center', fontSize: 48, bold: true, color, margin: 0, isTextBox: true });
  s.addText(small, { x: x + 0.2, y: 2.6, w: 3.4, h: 0.8, align: 'center', fontSize: 14, color: C.text1, margin: 0,
    isTextBox: true });
};
stat(0.5, '77.9 %', 'best detection (d = 8, λ = 0.8)\nbut only ONE training run', C.accent2);
stat(4.75, '70.7 %', 'uncompressed model\n(all 297 channels)', C.text2);
stat(9.0, '1 seed', 'every number came from a single model per setting', C.accent5);
simpleBox(s, 0.5, 3.9, 12.3, 1.95, 'Open questions we had', [
  'Why do the validation curves jump up and down while the training loss goes down smoothly?',
  'Why does reconstruction get worse at high λ? (the supervisor saw this too)',
  'Which fine-tune epoch should we keep? "best" gave 41 %, "last" gave 78 % for the same model.',
  'Is 77.9 % real, or a lucky seed?'], C.accent2);
s.addNotes('These four questions are what the next four slides answer, in the same order.');

// 4 finding 1
s = slide('CONTENT_NUM', 'Findings');
title(s, 'The jumpy validation loss is the log term, not the training failing', 1);
img(s, 'presentation/progress_20261209/figs/P1_valjump.png', 0.5, 1.3, 7.6, 1.511, 'validation J1 and loss per epoch');
simpleBox(s, 8.4, 1.3, 4.45, 3.75, 'In simple words', [
  'The loss contains −log max(ε, J1). J1 = how well fault flights score above normal ones.',
  'When J1 drops to 0 or below, the log hits its cap and the loss jumps up by a fixed step.',
  'So the validation loss flips between two levels. Training is not diverging: the training loss falls smoothly.',
  'The real issue: at d = 64, validation J1 sits near 0, i.e. faults are not well separated on unseen flights.']);
s.addNotes('Example: d = 64, lambda 0.8, seed 0. Every red band is an epoch where validation J1 is at or below zero, and exactly those epochs have the high validation loss. So when you see a jumpy validation curve, look at J1, not the total loss.');

// 5 finding 2
s = slide('CONTENT_NUM', 'Findings');
title(s, 'At high λ the reconstruction gets worse: this is what the loss asks for', 2);
img(s, 'presentation/progress_20261209/figs/P2_recon.png', 0.5, 1.25, 12.3, 2.727, 'reconstruction and combined loss');
simpleBox(s, 0.5, 5.9, 12.3, 1.05, 'In simple words', [
  'D is weighted by (1 − λ). At λ = 1 nothing holds the reconstruction, so the encoder trades it for detection. Same as the supervisor saw. Idea to discuss: fix an MSE budget instead (D ≤ limit).']);
s.addNotes('Left: reconstruction error during joint training. lambda 0.1 and 0.25 go down; 0.5, 0.8 and 1 go up (lambda 1: 0.35 to 0.82). Right: the combined loss falls for every lambda, because the detection term is what dominates at high lambda. So this is expected behaviour, not a bug. A constraint version (minimise detection loss subject to MSE below a budget) would put each model at a chosen MSE.');

// 6 finding 3
s = slide('CONTENT_NUM', 'Findings');
title(s, 'The old fine-tune rule kept the model it was meant to improve', 3);
img(s, 'presentation/progress_20261209/figs/P3_ftrule.png', 0.5, 1.25, 12.3, 2.794, 'fine-tune epoch rule');
simpleBox(s, 0.5, 5.8, 6.0, 1.15, 'Why', [
  'The hinge stops pushing at 0.5, so after fine-tuning the old score can never beat the untouched model.'], C.accent2);
simpleBox(s, 6.8, 5.8, 6.05, 1.15, 'Fix (F1)', [
  'Keep the epoch with the best detection rate on validation flights. Test is never used to choose.'], C.accent3);
s.addNotes('Old rule: keep the epoch with the largest min(minus mean s on normal flights, mean s on faulty flights). The fine-tune hinge only asks for -0.5 and +0.5, so the score settles around 0.5, while the untouched model already had 1.36. So the old rule kept epoch -1. The new rule picks the epoch with the best validation detection rate (h calibrated on validation normals, detection on validation fault flights). Validation and test detection agree within about 3 points, so the choice is fair.');

// 7 finding 4
s = slide('CONTENT_NUM', 'Findings');
title(s, 'A few normal flights decide the alarm threshold', 4);
img(s, 'presentation/progress_20261209/figs/P4_normal_cusum.png', 0.5, 1.25, 12.3, 2.854, 'normal flight CUSUM paths');
simpleBox(s, 0.5, 5.7, 6.0, 1.05, 'Why', [
  'Some normal flights have long stretches where s > 0. These are flights with lots of turning or gusts (rudder, aileron, yaw rate).'], C.accent2);
simpleBox(s, 6.8, 5.7, 6.05, 1.05, 'Fix (F2)', [
  'Fine-tune also penalises each normal flight\'s worst 50 s window, not just its average.'], C.accent3);
s.addNotes('The threshold h is the 95th-percentile CUSUM peak over the 140 validation normal flights, so the handful of flights with the highest peaks set it. Their peaks correlate with lateral activity, Spearman about 0.49: turning and gusty flights look like control-surface faults to q. Clipping the per-step score did not help, because the problem is long stretches, not single spikes. F2 adds a hinge on the worst 50-second average of s on each normal flight. For the best model h drops from 862 to 341.');

// 8 lambda sweep
s = slide('CONTENT', 'Results');
title(s, 'Results: λ sweep at d = 8, three seeds for every λ');
img(s, 'figures/seeds/S1_lambda.png', 0.4, 1.2, 12.5, 4.147, 'lambda sweep three seeds');
const f2_08 = get(8, 0.8, 'F2'), tr_08 = get(8, 0.8, 'trained');
simpleBox(s, 0.5, 4.45, 12.3, 1.8, 'What to read from it', [
  'MSE rises smoothly with λ (0.13 → 0.34): the clean trade-off.',
  `The fine-tune is the big win: +15 to +25 points at every λ (λ = 0.8: ${Number(tr_08.DR_mean).toFixed(1)} % → ${Number(f2_08.DR_mean).toFixed(1)} %).`,
  'Detection peaks at λ 0.35 to 0.8 (72 to 74 %), just above the uncompressed 70.7 %, then drops at λ 0.9 and 1.',
  'F2 cuts the median delay from about 40 s to 26 to 34 s. False alarms stay mostly 3 to 7 % (target 5 %).']);
s.addNotes('Each point is the mean over 3 seeds, the bar is the standard deviation. Grey is the trained model before any fine-tune, blue is F1, red is F2. The uncompressed model (dashed) is one seed only. With 140 normal test flights, a 5 percent target can easily read anywhere from 3 to 10 percent.');

// 9 trade-off
s = slide('CONTENT', 'Results');
title(s, 'Trade-off: detection and delay against reconstruction');
img(s, 'figures/seeds/S2_tradeoff.png', 0.5, 1.2, 9.0, 2.606, 'trade-off plots');
simpleBox(s, 9.75, 1.2, 3.1, 2.75, 'In simple words', [
  'Detection rises with MSE up to about 0.3, then falls.',
  'Delay is flat (26 to 34 s with F2): no clean delay-vs-MSE trade-off.',
  'The delay gain comes from the fine-tune, not from λ.']);
const f2_035 = get(8, 0.35, 'F2');
simpleBox(s, 0.5, 4.85, 12.3, 1.35, 'Two good operating points', [
  `λ = 0.8: detection ${pm(f2_08.DR_mean, f2_08.DR_sd)} %, delay ${Number(f2_08.delay_mean).toFixed(0)} s, MSE ${Number(f2_08.MSE_mean).toFixed(2)}, false alarms ${Number(f2_08.FAR_mean).toFixed(1)} %.`,
  `λ = 0.35: detection ${pm(f2_035.DR_mean, f2_035.DR_sd)} %, delay ${Number(f2_035.delay_mean).toFixed(0)} s, at about half the MSE (${Number(f2_035.MSE_mean).toFixed(2)}) and fewer false alarms (${Number(f2_035.FAR_mean).toFixed(1)} %); but its seeds vary a lot.`], C.accent3);
s.addNotes('This answers the supervisor question on delay vs MSE. Both axes have error bars over 3 seeds. Lower-left is better on the left plot, upper-left on the right plot.');

// 10 table
s = slide('CONTENT', 'Results');
title(s, 'Numbers at a glance (F2 fine-tune, mean ± sd over 3 seeds)');
const H = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align: 'center' } });
const cellOpt = { align: 'center', color: C.text1 };
const T = [[H('Model'), H('MSE / σ²'), H('Detection rate %'), H('Median delay s'), H('False alarms %')]];
T.push([{ text: 'Uncompressed, 297 channels (1 seed)', options: { bold: true } }, { text: '–', options: cellOpt },
  { text: '70.7', options: cellOpt }, { text: '39.5', options: cellOpt }, { text: '2.9', options: cellOpt }]);
for (const [d, lam] of [[8, 0.1], [8, 0.35], [8, 0.65], [8, 0.8], [8, 1], [64, 0.25]]) {
  const r = get(d, lam, 'F2');
  const best = d === 8 && lam === 0.8;
  const o = Object.assign({}, cellOpt, best ? { bold: true, fill: { color: 'FEF3C7' } } : {});
  T.push([{ text: `d = ${d}, λ = ${lam}`, options: Object.assign({}, best ? { bold: true, fill: { color: 'FEF3C7' } } : {}) },
    { text: pm(r.MSE_mean, r.MSE_sd, 3), options: o }, { text: pm(r.DR_mean, r.DR_sd), options: o },
    { text: pm(r.delay_mean, r.delay_sd), options: o }, { text: pm(r.FAR_mean, r.FAR_sd), options: o }]);
}
s.addTable(T, { x: 0.8, y: 1.35, w: 11.7, colW: [3.9, 1.9, 2.1, 1.9, 1.9], fontSize: 14, rowH: 0.48,
  border: { type: 'solid', pt: 0.75, color: 'CBD5E1' }, fontFace: THEME.bodyFontFace });
s.addText([
  { text: 'Pooled over the 3 seeds, d = 8, λ = 0.8 detects ', options: {} },
  { text: `${Number(f2_08.DR_pooled).toFixed(1)} % [${Number(f2_08.DR_lo).toFixed(1)}, ${Number(f2_08.DR_hi).toFixed(1)}]`, options: { bold: true } },
  { text: ' (95 % interval, 420 flights): about the same as uncompressed, with ~13 s earlier alarms, from only 8 numbers instead of 297.' },
], { x: 0.8, y: 5.55, w: 11.7, h: 0.9, fontSize: 15, color: C.text1, margin: 0, isTextBox: true });
s.addNotes('Full table with every lambda, F1, and the untuned models: results/SEEDS_20261209.md. d = 64 is still behind d = 8; only lambda 0.25 and 1 have 3 seeds there.');

// 11 meaning
s = slide('CONTENT', 'Wrap-up');
title(s, 'What this means');
const pts = [
  ['The 8-number code works as well as the full data', 'about 74 % vs 70.7 % detected, at the same 5 % false-alarm target, confirmed on 3 seeds.'],
  ['Alarms come earlier', 'median 26 to 34 s with F2 vs 39.5 s uncompressed.'],
  ['The fine-tune matters more than λ', 'it adds 15 to 25 points; λ mainly moves the MSE.'],
  ['The training curves are understood', 'validation jumps = log term at J1 ≈ 0; MSE rising at high λ = (1 − λ) weight.'],
];
pts.forEach(([h, t], i) => {
  const y = 1.35 + i * 1.3;
  badge(s, i + 1, 0.6, y + 0.1, C.accent1);
  s.addText([{ text: h, options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
    { text: t, options: { fontSize: 15, color: C.text1 } }], { x: 1.4, y, w: 11.3, h: 1.1, valign: 'top', margin: 0,
    isTextBox: true });
});
s.addNotes('Keep the claim honest: "about the same as uncompressed, with earlier alarms". The difference in detection rate is inside the confidence interval.');

// 12 next
s = slide('CONTENT', 'Wrap-up');
title(s, 'Limits and next steps');
simpleBox(s, 0.5, 1.3, 6.0, 3.0, 'Limits (be honest about these)', [
  'Only 140 normal flights per split: false-alarm rate reads 3 to 10 % around a 5 % target.',
  'Uncompressed baseline is one seed.',
  'F2 runs slightly above 5 % false alarms at λ ≥ 0.8.',
  'd = 64 is behind d = 8 and not fully on 3 seeds.',
  'Simulation only; loss-of-effectiveness faults are still mostly missed (autopilot hides them).'], C.accent2);
simpleBox(s, 6.8, 1.3, 6.05, 3.0, 'Next steps', [
  'Generate more normal flights (≥ 300 per split) to pin the false-alarm rate.',
  'Uncompressed baseline on 3 seeds.',
  'Discuss with supervisor: MSE budget (D ≤ limit) instead of a fixed λ.',
  'Finish d = 64 with F2 on 3 seeds.',
  'Add commanded vs actual surface position, to catch loss-of-effectiveness faults.'], C.accent3);
s.addNotes('All runs are on the lab server; code: finetune_q2.py (F1, F2), srv4.py, srv5.py, srv6.py, diagnose.py, make_seed_table.py, make_seed_figs.py.');

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log('wrote', OUT);
})();
