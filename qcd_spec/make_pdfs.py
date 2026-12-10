"""Build two PDFs in docs/pdf/:
  1. Results_and_Progress.pdf - the essential figures, each with what it shows and what to notice, plus progress.
  2. Explained_Simply.pdf     - every part of the project explained in plain language (no figures needed).
Numbers are copied from results/FULL_TABLES.md (regenerated 2026-11-18) and the result JSONs."""
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

HERE = Path(__file__).resolve().parent
FIG = HERE / 'docs' / 'figs'
OUT = HERE / 'docs' / 'pdf'
OUT.mkdir(parents=True, exist_ok=True)

F = r'C:\Windows\Fonts'
pdfmetrics.registerFont(TTFont('Ar', F + r'\arial.ttf'))
pdfmetrics.registerFont(TTFont('ArB', F + r'\arialbd.ttf'))
pdfmetrics.registerFont(TTFont('ArI', F + r'\ariali.ttf'))
pdfmetrics.registerFont(TTFont('ArBI', F + r'\arialbi.ttf'))
from reportlab.pdfbase.pdfmetrics import registerFontFamily  # noqa: E402
registerFontFamily('Ar', normal='Ar', bold='ArB', italic='ArI', boldItalic='ArBI')

INK, MUTED, ACCENT, SOFT = colors.HexColor('#1f2937'), colors.HexColor('#6b7280'), colors.HexColor('#1d4ed8'), \
    colors.HexColor('#eef2ff')
S = dict(
    title=ParagraphStyle('t', fontName='ArB', fontSize=21, leading=26, textColor=INK, spaceAfter=6),
    sub=ParagraphStyle('s', fontName='Ar', fontSize=11, leading=15, textColor=MUTED, spaceAfter=14),
    h1=ParagraphStyle('h1', fontName='ArB', fontSize=15, leading=19, textColor=ACCENT, spaceBefore=10,
                      spaceAfter=6),
    h2=ParagraphStyle('h2', fontName='ArB', fontSize=11.5, leading=15, textColor=INK, spaceBefore=8, spaceAfter=3),
    body=ParagraphStyle('b', fontName='Ar', fontSize=9.8, leading=13.6, textColor=INK, spaceAfter=4),
    bul=ParagraphStyle('bl', fontName='Ar', fontSize=9.8, leading=13.4, textColor=INK, leftIndent=12,
                       bulletIndent=2, spaceAfter=1.5),
    cap=ParagraphStyle('c', fontName='ArI', fontSize=8.5, leading=11, textColor=MUTED, alignment=TA_CENTER,
                       spaceAfter=4),
    cell=ParagraphStyle('ce', fontName='Ar', fontSize=8.4, leading=10.6, textColor=INK),
    cellb=ParagraphStyle('cb', fontName='ArB', fontSize=8.4, leading=10.6, textColor=INK),
    box=ParagraphStyle('bx', fontName='Ar', fontSize=9.8, leading=13.6, textColor=INK),
)
W = A4[0] - 3.6 * cm


def P(t, s='body'):
    return Paragraph(t, S[s])


def B(items):
    return [Paragraph(i, S['bul'], bulletText='•') for i in items]


def box(text, fill=SOFT):
    t = Table([[Paragraph(text, S['box'])]], colWidths=[W])
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), fill), ('BOX', (0, 0), (-1, -1), 0.6, ACCENT),
                           ('LEFTPADDING', (0, 0), (-1, -1), 8), ('RIGHTPADDING', (0, 0), (-1, -1), 8),
                           ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6)]))
    return t


def table(rows, widths=None, bold_rows=()):
    data = [[Paragraph(str(c), S['cellb' if (r == 0 or r in bold_rows) else 'cell']) for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#d1d5db')),
          ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e5e7eb')), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
          ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5)]
    for r in bold_rows:
        st.append(('BACKGROUND', (0, r), (-1, r), colors.HexColor('#dbeafe')))
    t.setStyle(TableStyle(st))
    return t


def fig(rel, caption, shows, notice, max_h=11.5 * cm):
    p = FIG / rel
    w, h = PILImage.open(p).size
    dw = W
    dh = dw * h / w
    if dh > max_h:
        dh, dw = max_h, max_h * w / h
    parts = [Image(str(p), width=dw, height=dh), P(caption, 'cap'), P('<b>What it shows.</b> ' + shows)]
    parts += [P('<b>What to notice:</b>')] + B(notice)
    return KeepTogether(parts + [Spacer(1, 8)])


def footer(c, doc):
    c.saveState()
    c.setFont('Ar', 7.5)
    c.setFillColor(MUTED)
    c.drawString(1.8 * cm, 1.1 * cm, doc.title)
    c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f'page {doc.page}')
    c.restoreState()


def build(name, title, story):
    doc = SimpleDocTemplate(str(OUT / name), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.8 * cm, title=title, author='Kartik Pandey')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print('wrote', OUT / name)


# ======================================================================================== PDF 1: results
def results_pdf():
    s = [P('Task-aware compression for quickest change detection', 'title'),
         P('Results and progress, 18 November 2026. Boeing 747 flights simulated in JSBSim; transformer, GRU, '
           'TCN and linear models; the supervisor\'s mixture-of-Gaussians specification.', 'sub'),
         P('1. Progress at a glance', 'h1'),
         table([['part', 'status'],
                ['Dataset qcd_pure: 1,960 flights, 297 channels, 14 fault types (normal, pure-abnormal, change)',
                 'done'],
                ['Spec loss L = (1 − λ)·D-bar + λ·T + η·H, 4-stage training, CUSUM calibration and scoring', 'done'],
                ['Old-head grid: transformer / GRU / TCN / linear, λ = 0 … 1, 3 seeds', 'done'],
                ['Extra experiments: code size k = 2 … 128, bits per number, encoder × q pairing, decoder type, '
                 '2× longer schedule, laptop-vs-server repeat', 'done'],
                ['Supervisor spec: transformer + mixture-of-multivariate-Gaussians q0/q1, linear encoder output, '
                 'all losses logged (train and validation, every term)', '54 of 54 done'],
                ['LayerNorm-output ablation of the supervisor spec (k = 8, λ = 0 and 0.25)', 'done'],
                ['MoG on raw data (the "ceiling"), seeds 0 and 2', 'done (3 seeds)'],
                ['Tables (FULL_TABLES.md), figure guide (FIGURES.md), dashboards for every run', 'regenerated today'],
                ['Code and results on GitHub (phased commits, author: you only)', 'pushed up to yesterday']],
               widths=[W * 0.75, W * 0.25]),
         Spacer(1, 6),
         P('In total, 315 trained runs (101 laptop + 214 server), plus 48 long-schedule runs, 2 repeat runs and '
           '157 quantisation evaluations.'),
         P('2. Headline numbers (k = 8 numbers per time step, test set)', 'h1'),
         table([['model', 'λ', 'detected %', 'median delay s', 'false alarm %', 'valid seeds'],
                ['Raw data, diagonal Gaussian transformer (no compression)', 'raw', '52 ± 1', '49', '2.6', '2/3'],
                ['Raw data, MoG transformer (no compression)', 'raw', '67 ± 3', '41', '4.8', '2/3'],
                ['Old: diagonal Gaussian q, LayerNorm output', '0', '12 ± 4', '58', '4.5', '3/3'],
                ['Old: diagonal Gaussian q, LayerNorm output', '0.25', '20 ± 3', '28', '4.3', '1/3'],
                ['Best old head with all seeds valid (TCN)', '0.25', '23 ± 6', '6', '3.8', '3/3'],
                ['<b>Supervisor spec: MoG q, linear output</b>', '0', '32 ± 7', '53', '5.2', '3/3'],
                ['<b>Supervisor spec: MoG q, linear output</b>', '<b>0.1</b>', '<b>50 ± 8</b>', '<b>34</b>',
                 '<b>4.0</b>', '<b>3/3</b>'],
                ['<b>Supervisor spec: MoG q, linear output</b>', '0.25', '33 ± 10', '37', '1.9', '3/3'],
                ['Ablation: MoG q, LayerNorm output', '0', '21 ± 3', '72', '6.0', '3/3'],
                ['Ablation: MoG q, LayerNorm output', '0.25', '18 ± 1', '65', '4.0', '3/3'],
                ['Supervisor spec at k = 16', '0.25', '45 ± 5', '28', '6.4', '3/3']],
               widths=[W * 0.43, W * 0.08, W * 0.12, W * 0.13, W * 0.12, W * 0.12], bold_rows=(7,)),
         P('"± " is the spread over seeds (3 seeds unless stated). False alarms are measured on 140 unseen normal '
           'flights with a 5 % target; ± 1.8 % is normal scatter at that size.', 'cap'),
         box('<b>Three take-home messages.</b><br/>'
             '1. The supervisor\'s setup is the best compressed model: at λ = 0.1 it catches half of the faults '
             '(50 %) from only 8 numbers per step, close to the 52 % of the uncompressed diagonal transformer.<br/>'
             '2. The gain needs <b>both</b> the linear encoder output and the 4-component mixture: with LayerNorm '
             'output the MoG head drops to 18–21 %, and with 1 component (20 Nov run) to 24–27 %.<br/>'
             '3. A small task weight helps (λ = 0.1), but too much hurts (λ = 0.25 is worse at k = 8). '
             'The mixture mostly weights one component, but removing the others drops detection to 25 %.'),
         PageBreak()]

    s += [P('3. The system', 'h1'),
          fig('more/A1_pipeline.png', 'Figure A1. The whole pipeline at k = 8.',
              'The 297 sensor channels go into the encoder f, which outputs 8 numbers per time step. Those 8 '
              'numbers are what would be sent over the link. Two predictors, q0 (normal) and q1 (abnormal), '
              'score each step, and CUSUM adds up the evidence until an alarm fires. The decoder g sits on the '
              'side.',
              ['Only f runs on the aircraft. g is only used to measure reconstruction error (D-bar), never for '
               'detection.',
               'Parameter counts: f 86,536, g 125,609, q0 = q1 88,580 each (the MoG head; the old diagonal '
               'head has 68,560).']),
          fig('more/A2_mog_head.png', 'Figure A2. The supervisor\'s mixture-of-multivariate-Gaussians head.',
              'Instead of one bell curve per number, the predictor outputs 4 bell curves (components), each with '
              'its own mean, spread and correlations, plus a weight π for each.',
              ['Covariance Σ = W·Wᵀ + diag(d²) with rank 8. This lets the 8 code numbers be correlated, which '
               'the old diagonal head could not do.',
               '324 outputs per step at k = 8. A full covariance at large k would be too big (20,100 numbers '
               'per component at k = 200), which is why it is low-rank.']),
          fig('more/A4_loss_terms.png', 'Figure A4. Every loss term and what it trains.',
              'D-bar (reconstruction), L0 and L1 (how well q0 and q1 fit), H = L0 + L1, J (the evidence the '
              'detector sees on abnormal flights), T = −log J, and the combined loss.',
              ['The encoder minimises L = (1 − λ)·D-bar + λ·T + η·H with η = 0.1.',
               'q0 and q1 are always fitted by plain maximum likelihood on their own class, so the encoder '
               'cannot "cheat" by changing the predictors.']),
          fig('more/A5_schedule.png', 'Figure A5. The four training stages.',
              'Stage 0 (10 epochs) trains f and g to reconstruct. Stage 1 (10) fits q0 and q1. Stage 2 (15) '
              'trains everything together while λ ramps in over 5 epochs. Stage 3 (10) refits q0 and q1 with a '
              'decaying learning rate.',
              ['70 iterations per epoch, batches of 8 normal + 8 abnormal flights, Adam with lr 1e-3, gradient '
               'clip 1.0.',
               'In stage 2, q0 and q1 take 3 steps for every encoder step, so they keep up with the changing '
               'code.']),
          PageBreak()]

    s += [P('4. Main result: the supervisor spec at k = 8', 'h1'),
          fig('full/F9_mog_k8.png', 'Figure F9. Supervisor spec against the old head at k = 8.',
              'Detection rate, delay, false alarms and reconstruction error for the old diagonal head, the '
              'MoG head with LayerNorm output, and the MoG head with linear output (the spec), at each λ.',
              ['The linear-output MoG is clearly highest: 32 / 50 / 33 % detected at λ = 0 / 0.1 / 0.25.',
               'It also reconstructs better (D-bar 0.130 at λ = 0.1 against 0.165 for the old head).',
               'The LayerNorm-output MoG is not much better than the old head, so the output layer matters (and so do the 4 components, see Showcase S7).']),
          fig('more/R7_mog_curves_by_lambda.png', 'Figure R7. Training curves of the supervisor spec, k = 8.',
              'Validation D-bar, L0, J, combined loss, code scale (std of z) and the largest mixture weight, '
              'epoch by epoch, for every λ and seed. Coloured bands are the four stages.',
              ['Code scale drifts: at λ = 0 the codes shrink (std 2.3 → 0.3), at λ = 0.1 they grow to 12–15, '
               'at λ = 0.25 to about 96. A linear output has nothing to hold the scale fixed.',
               'Because of that, L0, L1, H and T values cannot be compared between runs with different scales.',
               'Largest mixture weight goes to about 1: the mixture collapses to one component.']),
          PageBreak()]

    s += [P('5. How much to compress: code size k', 'h1'),
          fig('full/F10_mog_code_size.png', 'Figure F10. Supervisor spec for k = 2 … 128 (3 seeds each).',
              'Detection, delay, false alarms and reconstruction error against the number of code numbers k, '
              'for λ = 0 and λ = 0.25.',
              ['At λ = 0, detection rises from 12 % (k = 2) to about 32–36 % at k = 8–16, then stays flat.',
               'At λ = 0.25, k = 16 is best: 45 ± 5 % with a 28 s median delay, all 3 seeds valid.',
               'At very small k (2, 4) with λ = 0.25, only 1 of 3 seeds passes the validity check.',
               'Reconstruction error keeps falling with k (0.24 → 0.08); detection does not, so more numbers '
               'help reconstruction more than detection.']),
          fig('more/R8_mog_curves_by_k.png', 'Figure R8. Training curves for each k (λ = 0).',
              'The same panels as R7, one line per code size.',
              ['Larger k gives lower D-bar, as expected.',
               'Training is stable for every k: train and validation track each other.']),
          PageBreak()]

    s += [P('6. The earlier grid: four model families, old head', 'h1'),
          fig('full/F1_main_lambda.png', 'Figure F1. Old head: each family against λ at k = 8 (3 seeds).',
              'Detection, delay, false alarms and D-bar against λ for transformer, GRU and TCN encoders.',
              ['A small λ (0.1–0.25) shortens the delay a lot (TCN: 6 s median at λ = 0.25, all seeds valid).',
               'Large λ (0.5–1) breaks the sign check: the encoder starts making normal flights look abnormal.',
               'With the old head, detection stays at 10–26 %.']),
          fig('more/R10_family_lambda_heat.png', 'Figure R10. Family × λ heatmaps.',
              'Detection, delay and the fraction of seeds that pass the validity check, for each family and λ.',
              ['Best region: λ = 0.1–0.25.', 'Validity falls apart for λ ≥ 0.5 in every family.']),
          PageBreak()]

    s += [P('7. Everything together', 'h1'),
          fig('more/R4_R5_all_runs.png', 'Figure R4/R5. All runs in one picture.',
              'Left: detection against false alarms. Right: detection against reconstruction error. Each marker '
              'is one run; hollow markers failed the validity check; diamonds are the supervisor-spec runs.',
              ['The diamonds sit top left in R5: better detection and better reconstruction at the same time.',
               'False alarms cluster around the 5 % target for almost every run, so the calibration works.']),
          fig('more/R1_detect_per_type.png', 'Figure R1. Detection for each of the 14 fault types.',
              'Detection % per fault type (10 test flights each) for 15 key settings.',
              ['Throttle faults and surface oscillation are easy for every model.',
               'Sensor drift and loss of control-surface effectiveness are hard for every model.',
               'The supervisor spec at λ = 0.1 reaches 90 % on pitot blockage and 100 % on throttle lever bias '
               'and thrust loss.']),
          fig('more/R6_sign_check.png', 'Figure R6. The validity (sign) check.',
              'A run is valid if each predictor fits its own class better than the other class does: '
              'CE01 > CE00 and CE10 > CE11. Left: validation against test. Right: the four cross-entropies for '
              'three example runs.',
              ['In 14 of the earlier 131 runs, validation and test disagree on validity. The check is fragile '
               'when the evidence on normal flights is close to 0.',
               'All 9 supervisor-spec runs at k = 8 with linear output pass on test.']),
          PageBreak()]

    s += [P('8. Cost', 'h1'),
          fig('more/R11_cost.png', 'Figure R11. Size and training time.',
              'Parameters per component and wall-clock minutes per run.',
              ['GRU about 7 min, TCN about 8 min, transformer 13–27 min on the laptop.',
               'MoG runs 47–144 min on the shared server GPU (k = 128 is the slowest); the raw MoG needs '
               '5 GB of GPU memory, which is why it had to run alone.'], max_h=8 * cm),
          P('9. Honest caveats', 'h1')]
    s += B(['<b>Mixture collapse.</b> The largest mixture weight ends at ≥ 0.99 in 30 of 52 supervisor-spec runs, '
            'and at ≥ 0.90 in 47 of 52. Yet a 1-component model detects only 25 % at λ = 0.1 (vs 51 %), so the extra components still matter.',
            '<b>Code-scale drift</b> with the linear output (see R7). It is a real effect of the spec, not a bug, '
            'but it makes loss values incomparable across runs.',
            '<b>Raw TCN is higher.</b> The uncompressed TCN detects 61 ± 2 % but with 8.6 % false alarms, above '
            'the 5 % target; the comparisons above use the transformer, which is the spec model.',
            '<b>Few seeds.</b> Numbers are means over 3 seeds; one of the 3 raw MoG seeds fails the sign check.',
            '<b>Delay is over detected flights only.</b> The median delay of a setting that detects 20 % is '
            'computed on those 20 %, so it is noisy.',
            '<b>False alarms.</b> The threshold is set on 140 normal validation flights; one flight is 0.7 %, so '
            '3–7 % is consistent with the 5 % target.'])
    s += [P('10. What is left', 'h1')]
    s += B(['All 54 supervisor-spec runs and all server queues are finished.',
            'Then: pull, regenerate tables and figures, update FIGURES.md, commit in phases and push.',
            'Possible next experiments (to discuss): fix the code scale (e.g. a scale penalty or a learned norm) '
            'to keep the linear-output gain without the drift; try fewer mixture components.'])
    build('Results_and_Progress.pdf', 'Task-aware compression: results and progress (18 Nov 2026)', s)


# ======================================================================================== PDF 2: explainer
def explain_pdf():
    s = [P('The whole project, explained simply', 'title'),
         P('A plain-language walk through every part: the problem, the data, each model, the loss, training, '
           'scoring, the experiments and what they found. Read it top to bottom once; then use the questions at '
           'the end to practise.', 'sub'),
         box('<b>The story in five sentences.</b> A plane produces about 300 sensor readings four times a second. '
             'We want to notice a fault as soon as it starts, but we can only send a small compressed version of '
             'the data (8 numbers per step instead of 297). Normally a compressor is trained to rebuild the data '
             'well; the supervisor\'s idea is to also train it to keep the <i>evidence of a fault</i>. We built a '
             'new flight dataset, implemented that training, and tried several model types. The supervisor\'s '
             'version (a transformer with a mixture-of-Gaussians predictor and a linear output) catches 50 % of '
             'faults with only 8 numbers, about as many as the uncompressed diagonal transformer (52 %).')]

    s += [P('1. The problem', 'h1'),
          P('Imagine a black box on a plane that has to radio its readings to the ground, but the radio is slow. '
            'We cannot send all 297 channels, so we squeeze them into a few numbers first. On the ground, a '
            'detector watches those numbers and raises an alarm when something goes wrong.'),
          P('Two things pull against each other:'),
          *B(['<b>Reconstruction:</b> the ground wants to rebuild the original readings from the few numbers.',
              '<b>Detection:</b> the ground wants to spot faults fast, with few false alarms.']),
          P('A compressor trained only for reconstruction may throw away exactly the small signals that show a '
            'fault. The question is: <b>if we tell the compressor about the detection task, does detection get '
            'faster, and how much reconstruction do we lose?</b>'),
          P('"Quickest change detection" (QCD) is the name of this kind of problem: the data is normal, then at '
            'some unknown moment ν it changes, and we want to detect the change with the smallest delay while '
            'keeping false alarms rare.')]

    s += [P('2. The data (qcd_pure)', 'h1'),
          P('All flights are simulated with JSBSim, a flight simulator, for a Boeing 747 in cruise.'),
          table([['item', 'value', 'in simple words'],
                 ['length', '1,200 steps = 300 s at 4 Hz', 'five minutes of flight per sample'],
                 ['channels D', '297', 'every sensor and control value; angles as sin/cos'],
                 ['normal (D0)', '560 train / 140 val / 140 test', 'nothing goes wrong'],
                 ['pure abnormal (D1)', '560 / 140 / 140', 'faulty from the very first step'],
                 ['change', '140 val / 140 test', 'normal, then a fault starts at ν (between 25 s and 200 s)'],
                 ['fault types', '14', 'e.g. throttle faults, pitot blockage, sensor drift, surface oscillation'],
                 ['normalisation', 'z-score with train-normal mean/std', 'every channel put on the same scale']],
                widths=[W * 0.2, W * 0.33, W * 0.47]),
          Spacer(1, 4),
          P('<b>Why three kinds?</b> The normal model q0 must learn only normal flights and the abnormal model q1 '
            'only faulty flights, so we need "pure" examples of each. Change flights are only used to measure '
            'how fast we detect. The old dataset had no pure-abnormal flights, so q1 also learned normal '
            'behaviour, which weakened the evidence. That is why we built a new one.'),
          P('<b>Rule we kept:</b> everything (normalisation, thresholds) is fitted on train/validation only; the '
            'test set is only for the final numbers. Seeds are fixed so runs can be repeated.')]

    s += [P('3. The pipeline, step by step', 'h1'),
          table([['step', 'block', 'what it does', 'analogy'],
                 ['1', 'encoder f', 'turns 297 readings into k = 8 numbers per step (the "code" z)',
                  'writing a short summary of a long report'],
                 ['2', 'link', 'only the 8 numbers are sent', 'the slow radio'],
                 ['3', 'q0 and q1', 'each predicts what the next code should look like, if the flight is normal '
                  '(q0) or faulty (q1)', 'two experts: "what normal looks like" and "what faulty looks like"'],
                 ['4', 'evidence s<sub>t</sub>', 's<sub>t</sub> = log q1(z<sub>t</sub>) − log q0(z<sub>t</sub>): '
                  'positive if the faulty expert explains the step better', 'one vote per step'],
                 ['5', 'CUSUM', 'W<sub>t</sub> = max(0, W<sub>t−1</sub> + s<sub>t</sub>); alarm when W ≥ h',
                  'a running score that forgets quiet periods'],
                 ['side', 'decoder g', 'rebuilds the 297 readings from the code; only to measure D-bar',
                  'checking the summary against the report']],
                widths=[W * 0.07, W * 0.14, W * 0.47, W * 0.32]),
          Spacer(1, 4),
          P('<b>Raw pipeline</b> = no compression: q0 and q1 look at all 297 channels. It is the "ceiling" that '
            'shows how much evidence exists at all.')]

    s += [P('4. The encoder f and decoder g', 'h1'),
          *B(['<b>Encoder f</b> is causal: at time t it only uses readings up to t, like a real aircraft would. '
              'Families tried: transformer (2 layers, width 64, 4 attention heads, looks back 128 steps = 32 s), '
              'GRU (a recurrent network that keeps a running memory), TCN (dilated 1-D convolutions that see 128 '
              'steps).',
              '<b>Output layer.</b> The old setup put a LayerNorm at the end, which forces the 8 numbers to have a '
              'fixed scale. The supervisor asked for a plain <b>linear</b> output. This turned out to be the '
              'single most important change (section 11).',
              '<b>Decoder g</b> is not causal (it may look at the whole flight) because it is only used to measure '
              'how much information the code keeps: 3 conv layers (kernel 5, width 128). Variants tried: MLP and '
              'BiGRU.',
              '<b>D-bar</b> = average reconstruction error, measured on normalised data. Lower is better.'])]

    s += [P('5. The predictors q0 and q1', 'h1'),
          P('A predictor looks at the past codes and says "the next code will probably be around here, with this '
            'much uncertainty". It outputs a probability distribution, not a single number. Then we ask: how '
            'likely was the code that actually came? That likelihood is what goes into the evidence.'),
          *B(['<b>Old head: diagonal Gaussian.</b> One bell curve per code number, each independent. Simple, but '
              'it cannot say "if number 1 goes up, number 2 usually goes down".',
              '<b>Supervisor head: mixture of multivariate Gaussians (MoG).</b> 4 bell curves in 8-D, each with '
              'its own centre, spread and correlations, mixed with weights π. It can describe correlated numbers '
              'and several possible "modes" of behaviour.',
              '<b>Low-rank covariance.</b> Correlations are stored as Σ = W·Wᵀ + diag(d²) with rank 8. This keeps '
              'the number of outputs small when k is large.',
              '<b>Safety guards.</b> A minimum spread so no curve collapses to a spike; a small ε inside logs; and '
              '(added this week) a float64 fallback when the covariance maths fails in float32.',
              '<b>q0</b> is trained only on normal flights, <b>q1</b> only on pure-abnormal flights, always by '
              'plain maximum likelihood ("make the observed data as likely as possible").',
              '<b>Families for q:</b> transformer, GRU, TCN, and a linear AR(4) baseline that predicts from the '
              'last 4 steps only.'])]

    s += [P('6. Evidence, CUSUM and the threshold h', 'h1'),
          *B(['Each step gives a vote s<sub>t</sub>. On normal flights the votes should be negative on average; '
              'after a fault they should be positive.',
              'CUSUM adds votes but never drops below 0. Before the fault it hovers near 0; after it, it climbs '
              'roughly in a straight line. Delay ≈ threshold ÷ climb rate.',
              '<b>Choosing h (calibration):</b> run CUSUM on the 140 normal validation flights, record the highest '
              'value each one reached, and set h so that only 5 % of them (α = 0.05) would ever raise an alarm. '
              'No labels or assumptions needed.',
              'Then the false-alarm rate is checked on the 140 unseen normal <b>test</b> flights.'])]

    s += [P('7. The loss: every term in plain words', 'h1'),
          table([['term', 'formula', 'in plain words', 'trains'],
                 ['D-bar', 'mean (x − g(f(x)))²', 'how badly the decoder rebuilds the readings', 'f, g'],
                 ['L0', '−log q0(z) on normal flights', 'how surprised the normal expert is by normal codes', 'q0'],
                 ['L1', '−log q1(z) on abnormal flights', 'how surprised the faulty expert is by faulty codes',
                  'q1'],
                 ['H', 'L0 + L1', 'keeps the codes predictable for both experts', 'f (weight η)'],
                 ['J', 'mean of log q1 − log q0 on abnormal flights, after t0 = 40 steps (10 s)',
                  'how much evidence per step the detector gets on faulty flights', '(measured)'],
                 ['T', '−log J (normalised by a running average of J)', 'small when J is big: rewards evidence',
                  'f'],
                 ['L', '(1 − λ)·D-bar + λ·T + η·H, η = 0.1', 'the encoder\'s total objective', 'f, g']],
                widths=[W * 0.09, W * 0.32, W * 0.41, W * 0.18]),
          Spacer(1, 4),
          *B(['<b>λ (lambda)</b> is the dial between the two goals: λ = 0 means "only reconstruct" (a normal '
              'autoencoder); larger λ means "care more about detection".',
              '<b>Why T = −log J and not just −J?</b> The log makes the gradient scale-free: doubling J always '
              'gives the same improvement, so huge J values do not dominate.',
              '<b>Why q0, q1 are not trained with L:</b> if the encoder could also move the experts, it could '
              'cheat (make the experts disagree artificially). Keeping them as honest maximum-likelihood fits '
              'prevents that.'])]

    s += [P('8. Training stages', 'h1'),
          table([['stage', 'epochs', 'what trains', 'why'],
                 ['s0', '10', 'f and g on D-bar', 'first learn a code that keeps information'],
                 ['s1', '10', 'q0 and q1 (f frozen)', 'give the experts a good start'],
                 ['s2', '15', 'all; λ ramps up over 5 epochs; 3 q-steps per f-step',
                  'add the detection goal slowly; experts keep up with the moving code'],
                 ['s3', '10', 'q0 and q1 again, learning rate decays to 0 (cosine)',
                  'let the experts settle so the final answer does not depend on when we stopped']],
                widths=[W * 0.08, W * 0.09, W * 0.4, W * 0.43]),
          P('70 iterations per epoch; each batch has 8 normal + 8 abnormal flights; Adam optimiser, learning rate '
            '0.001, gradient clipping 1.0.')]

    s += [P('9. How a run is scored', 'h1'),
          table([['metric', 'meaning', 'good value'],
                 ['detected %', 'share of the 140 test change flights where the alarm fires after the fault starts',
                  'high'],
                 ['median delay (s)', 'time from fault start to alarm, over detected flights', 'low'],
                 ['false alarm %', 'share of 140 unseen normal flights that raise an alarm', 'about 5 %'],
                 ['D-bar', 'reconstruction error', 'low'],
                 ['E0[s]', 'average vote on normal flights', 'negative'],
                 ['sign check (valid)', 'CE01 > CE00 and CE10 > CE11: each expert fits its own class better '
                  'than the other expert does', 'pass']],
                widths=[W * 0.2, W * 0.62, W * 0.18]),
          Spacer(1, 4),
          P('<b>CE<sub>ij</sub></b> is the cross-entropy (average surprise) when data of class i is scored by '
            'expert j. If the check fails, the detector is "upside down" for that run, so we count it as '
            'invalid. The report uses the test-set check.')]

    s += [P('10. The experiments and the question each answers', 'h1'),
          table([['experiment', 'question', 'answer in one line'],
                 ['main grid (λ = 0 … 1, 3 families, 3 seeds)', 'does the task term help?',
                  'yes at λ = 0.1–0.25; λ ≥ 0.5 breaks validity'],
                 ['code size k = 2 … 128', 'how much compression is OK?', 'detection saturates around k = 8–16'],
                 ['bits per number', 'can the code be quantised?', 'yes if q0/q1 are refit: 4–6 bits (128–192 bit/s vs 38,016 raw) keep detection; frozen q0/q1 fail the sign check'],
                 ['encoder × q pairing', 'does mixing families help?', 'TCN + TCN is the best valid pair (23 %, 6 s at λ 0.25); linear AR(4) q is weakest'],
                 ['decoder type', 'does the decoder matter?', 'no decoder is clearly better; the default conv is fine'],
                 ['2× longer schedule', 'is training long enough?', 'detection moves only a few points; delay and validity at λ > 0 shift, so seed noise is large'],
                 ['laptop vs server repeat', 'are results reproducible?', 'raw run agrees (64 % both); a task-aware run differs a little (16 vs 12 %) and its validity flips'],
                 ['supervisor spec (MoG + linear)', 'does the spec beat the old head?', 'yes: 50 % vs 14 % at λ 0.1'],
                 ['LayerNorm ablation', 'is it the head or the output?', 'both: linear output and 4 components (1 component: 25 %)']],
                widths=[W * 0.31, W * 0.3, W * 0.39])]

    s += [P('11. What we found, explained', 'h1'),
          P('<b>Finding 1. The supervisor\'s setup works best.</b> At k = 8 and λ = 0.1 it detects 50 ± 8 % '
            'with a 34 s median delay and 4.0 % false alarms, all 3 seeds valid. The old head at the same λ '
            'detects 14 %.'),
          P('<b>Finding 2. The linear output matters.</b> Keep the MoG head but put LayerNorm back: '
            'detection drops to 21 % (λ = 0) and 18 % (λ = 0.25). So the answer to "is the linear output '
            'necessary?" is <b>yes</b>. A likely reason: LayerNorm forces every code vector to the same size, which '
            'throws away "how big" information that the predictors could use.'),
          P('<b>Finding 3. But the linear output lets the code scale drift.</b> Nothing holds the size of the '
            'numbers fixed. At λ = 0 the η·H term shrinks the codes (smaller numbers look more "predictable"), '
            'and at λ > 0 the task term blows them up. That is a real behaviour of the loss, worth discussing.'),
          P('<b>Finding 4. The mixture mostly collapses.</b> In 30 of 52 runs one component takes ≥ 99 % of the weight (≥ 90 % in 47 of 52). '
            'But the 20 Nov test with only 1 component detects 25 % instead of 51 % (λ = 0.1), so the small extra '
            'components still matter, perhaps for the rare flights the main one fits badly.'),
          P('<b>Finding 5. A little task weight helps, a lot hurts.</b> λ = 0.1 is best at k = 8; at λ = 0.25 '
            'detection falls back to 33 %. At k = 16, λ = 0.25 works well (45 %).'),
          P('<b>Finding 6. Without compression, the MoG is even stronger.</b> On raw data it detects 67 ± 3 % (3 '
            'seeds), compared with 52 % for the diagonal raw model. Compression to 8 numbers costs '
            'about 17 points of detection.'),
          P('<b>Finding 7. Some faults are hard for everyone.</b> Sensor drift and loss of control-surface '
            'effectiveness change the data very slowly, so all models struggle; throttle faults are easy.')]

    s += [P('12. Problems we hit and how they were fixed', 'h1'),
          table([['problem', 'fix'],
                 ['GPU out of memory on the shared server', 'automatic retry up to 6 times; the big raw runs are '
                  're-run alone at the end'],
                 ['covariance maths (Cholesky) failed in float32 for one run', 'float64 fallback inside the head; '
                  'differs from float32 by at most 2e-6'],
                 ['two runners could start the same job', 'a run lock file per job'],
                 ['the last queues waited for themselves (tmux name "qcd" also matched "qcd2", "mog" matched '
                  '"mogfinal")', 'found today; started the final reruns directly'],
                 ['live log files were committed to GitHub', 'removed and added to .gitignore']],
                widths=[W * 0.5, W * 0.5])]

    s += [P('13. Glossary', 'h1'),
          table([['word', 'meaning'],
                 ['k', 'how many numbers per time step the code has (8 in the main runs)'],
                 ['λ', 'weight of the detection goal in the loss (0 = plain autoencoder)'],
                 ['η', 'weight of the predictability term H (0.1)'],
                 ['ν', 'the moment the fault starts'],
                 ['nats', 'unit of log-likelihood (natural log)'],
                 ['seed', 'the random starting point; 3 seeds = the run is repeated 3 times'],
                 ['causal', 'only uses the past, never the future'],
                 ['ablation', 'remove or change one part to see how much it matters'],
                 ['epoch', 'one round of 70 training iterations here'],
                 ['MoG', 'mixture of Gaussians: several bell curves added with weights']],
                widths=[W * 0.18, W * 0.82])]

    s += [P('14. Questions you may be asked', 'h1')]
    qa = [('Why not just use the raw data?', 'The link cannot carry 297 channels; the raw runs show the best '
           'possible detection, so we can say how much compression costs.'),
          ('Is 50 % detection good?', 'With 8 numbers instead of 297 it is close to the 52 % of the uncompressed '
           'diagonal model, and 3.5× the plain autoencoder at the same λ (14 %). The MoG on raw data shows '
           'there is more to gain (67 %).'),
          ('Why do false alarms vary between 2 % and 7 %?', 'Only 140 test normal flights; the expected '
           'scatter at 5 % is about ± 1.8 %.'),
          ('Why is λ = 0.25 worse than λ = 0.1 at k = 8?', 'The task term pushes the code scale up strongly '
           '(about 96) and the code becomes harder to predict; more weight is not always better.'),
          ('Do 4 mixture components help?', 'Yes. One component usually carries most of the weight, but a 1-component model drops from 51 % to 25 %.'),
          ('Is training converged?', 'Mostly: train and validation losses track each other, and doubling the '
           'schedule moves detection by only a few points. But delays and validity at λ > 0 shift between the '
           'two schedules, so differences of a few points are within noise.'),
          ('What would you do next?', 'Keep the linear output but stop the scale drift (e.g. a scale penalty), '
           'and try the MoG head on other encoders (a TCN encoder with it already reaches 57 %).')]
    for q, a in qa:
        s += [P('<b>Q: ' + q + '</b>'), P('A: ' + a)]
    build('Explained_Simply.pdf', 'Task-aware compression: explained simply', s)


# ======================================================================================== PDF 3: showcase
def showcase_pdf():
    """numbers below are copied from results/LAM_SWEEP_TABLE.md, results/XTRA_TABLE.md and the S-figure titles
    (all from retune.json, bisection threshold at 5 % FA on validation normals)."""
    s = [P('Task-aware compression: the results in 8 figures', 'title'),
         P('20 November 2026. 554 trained runs, every threshold re-tuned by binary search to 5 % false alarms on '
           'validation flights. Detection, delay and false alarms are measured on unseen test flights.', 'sub'),
         P('The answer in one table (k = 8 numbers per time step out of 297)', 'h1'),
         table([['model', 'λ', 'seeds valid', 'detected %', 'median delay s', 'false alarm %', 'MSE'],
                ['Raw data, MoG transformer (no compression, the ceiling)', 'raw', '3 seeds', '68', '', '', ''],
                ['Raw data, diagonal transformer (no compression)', 'raw', '3 seeds', '53', '', '', ''],
                ['<b>NEW: TCN encoder + TCN q, MoG head, linear output (X2)</b>', '<b>0.1</b>', '<b>3/3</b>',
                 '<b>57 ± 13</b>', '<b>22</b>', '<b>3.1</b>', '<b>0.127</b>'],
                ['Supervisor spec: transformer, MoG head, linear output (5 seeds)', '0.1', '5/5', '50 ± 6', '35',
                 '3.9', '0.127'],
                ['Same supervisor spec, plain autoencoder (5 seeds)', '0', '5/5', '31 ± 6', '52', '5.9', '0.141'],
                ['Supervisor spec with 1 mixture component instead of 4 (X3)', '0.1', '3/3', '25 ± 5', '39', '3.8',
                 '0.143'],
                ['Old head: GRU encoder, linear output (X1)', '0.25', '3/3', '32 ± 10', '28', '4.3', '0.173'],
                ['Old head: TCN encoder, LayerNorm output', '0.25', '3/3', '25 ± 6', '6', '4.8', '0.178']],
               widths=[W * 0.44, W * 0.07, W * 0.1, W * 0.11, W * 0.11, W * 0.1, W * 0.07], bold_rows=(3,)),
         Spacer(1, 6),
         box('<b>Four conclusions.</b><br/>'
             '1. <b>A small detection weight is the key.</b> λ = 0.1 lifts the supervisor spec from 31 % to 50 % '
             'detected (5 seeds, all valid) <i>and</i> lowers the reconstruction error (0.141 → 0.127). '
             'At k = 8, λ ≥ 0.5 breaks the detector in every model.<br/>'
             '2. <b>The MoG head with 4 components is what makes the difference</b>, not the encoder. Swapping the '
             'transformer for a TCN keeps it (57 %); dropping to 1 component loses it (25 %); the old diagonal head '
             'stays at 20–32 % whatever the encoder.<br/>'
             '3. <b>8 numbers per step are enough.</b> k = 8 is the best code size for the MoG model at λ = 0.1; '
             'larger k rebuilds better but does not detect more.<br/>'
             '4. <b>Compression costs about 11–18 points of detection</b> against the uncompressed MoG transformer '
             '(68 %), while sending 37× fewer numbers.'),
         PageBreak()]

    s += [P('1. Does the detection term help?', 'h1'),
          fig('show/S1_detection_vs_lambda.png', 'Figure S1. Detection against λ at k = 8 (3 seeds each).',
              'Each line is one model. λ = 0 is a plain autoencoder; λ = 1 trains only for detection. Dashed lines '
              'are the uncompressed models.',
              ['Every model gains from a small λ: MoG 32 → 51 % (λ 0.1), TCN 13 → 25 %, GRU 12 → 27 % (λ 0.25).',
               'Beyond λ = 0.25 detection falls and seeds fail the sign check (hollow markers).',
               'The supervisor spec is ahead at every λ ≤ 0.25.']),
          fig('show/S2_mse_and_delay_vs_lambda.png', 'Figure S2. What the detection term costs.',
              'Left: reconstruction error. Right: median detection delay.',
              ['For the MoG model, λ = 0.1 is free: MSE goes down (0.141 → 0.130) while delay drops 53 → 34 s.',
               'From λ = 0.5 on, MSE rises 2–3× and delay gets longer again.']),
          PageBreak(),
          P('2. Which settings are worth using?', 'h1'),
          fig('show/S3_tradeoff_front.png', 'Figure S3. Every (model, k, λ) as one point.',
              'x: reconstruction error, y: median delay, marker size: % detected. The black line joins the settings '
              'that no other valid setting beats on both axes.',
              ['The front is made of MoG settings at k = 16–32 (good reconstruction) and TCN settings at λ = 0.1–'
               '0.25 (6–25 s delay but only about 25 % detected).',
               'Hollow (invalid) points cluster top right: high λ is worse on everything.']),
          fig('show/S4_code_size.png', 'Figure S4. Code size k = 4, 8, 16, 32 at each model\'s best λ.',
              'Left: detection; right: reconstruction error.',
              ['Reconstruction always improves with k; detection does not.',
               'MoG peaks at k = 8 (51 %), so the extra numbers at k = 16–32 do not help detection.']),
          PageBreak(),
          P('3. Which ingredient matters? (new experiments)', 'h1'),
          fig('show/S7_ingredients.png', 'Figure S7. Encoder, output layer and q head, k = 8, 3 seeds each.',
              'Each colour is one combination; groups are λ = 0, 0.1 and 0.25. [X1], [X2], [X3] are the runs added '
              'on 18 November.',
              ['The two MoG-4 bars (purple, dark blue) are far above everything else at λ = 0.1: 57 % and 51 %.',
               'Linear output on the old head helps a little (TCN 20 → 25 %, GRU at λ 0.25 27 → 32 %).',
               '1 mixture component: 25 %. So 4 components matter even though one usually carries most of the weight.',
               'TCN + MoG at λ = 0.25: only 1 of 3 seeds valid, so λ = 0.1 is the safe choice.']),
          fig('show/S8_five_seeds.png', 'Figure S8. The headline with 5 seeds instead of 3 (X4).',
              'Each dot is one seed of the supervisor spec at k = 8.',
              ['λ = 0.1: all 5 seeds between 42 and 60 %, all valid. The gain over λ = 0 is not seed luck.',
               'λ = 0.25 is spread out (19–49 %) with one invalid seed: unstable.']),
          PageBreak(),
          P('4. How the threshold is set, and how much to trust it', 'h1'),
          fig('lam/L4_threshold_binary_search.png', 'Figure L4. Binary search for the threshold h.',
              'False alarms FA(h) fall in steps as h grows, so the smallest h with FA ≤ 5 % is found by bisection.',
              ['Any h between the 133rd and 134th largest normal CUSUM gives exactly 5 % on validation.',
               'Bisection and the old rank-quantile rule pick the two ends of this step.']),
          fig('show/S5_threshold_reliability.png', 'Figure S5. How reliable a 5 % threshold is.',
              'Blue: validation normals (threshold chosen here). Orange: test normals. Shaded: bootstrap range.',
              ['With 140 normal flights the 5 % threshold is only known to within a factor of about 5.',
               'On new flights this means 5–8 % false alarms, so more normal validation flights would help.']),
          PageBreak(),
          P('5. Scorecard', 'h1'),
          fig('show/S6_scorecard.png', 'Figure S6. Each model family at its best valid setting.',
              'Best = highest detection with every seed passing the sign check, chosen over k and λ.',
              ['TCN is the fastest detector (7 s median) but catches only 28 %.',
               'The MoG transformer catches the most (51 %) with all seeds valid.'], max_h=8 * cm),
          P('Caveats', 'h1')]
    s += B(['3 seeds per setting (5 for the headline); ± is the spread between seeds.',
            'Median delay is over detected flights only, so it is noisy when few flights are detected.',
            'Test false alarms scatter by ± 1.8 % around the target with 140 flights.',
            'Raw-data ceilings use 3 seeds; one raw MoG seed fails the sign check.'])
    build('Showcase_Results.pdf', 'Task-aware compression: results in 8 figures (20 Nov 2026)', s)


# ======================================================================================== PDF 4: comparison
def compare_pdf():
    """numbers from results/compare/COMPARE_TABLE.md and results/compare/perflight_k8.json (make_compare.py)."""
    s = [P('Model comparison: λ, code size and the uncompressed reference', 'title'),
         P('20 November 2026. λ = 0, 0.25, 0.5, 0.75, 1 and k = 4, 8, 16, 32 for the three models; 3 seeds each. '
           'Threshold set by binary search to 5 % false alarms on validation flights; all numbers are on unseen '
           'test flights.', 'sub'),
         P('1. The full table at k = 8', 'h1'),
         fig('compare/C1_table_k8.png', 'Table C1. One line per model and λ, uncompressed model in grey.',
             'MSE = reconstruction error (0 for raw data, nothing is compressed). False alarm % = test normal flights '
             'that alarm. Detected % and median delay on the 140 test change flights. Seeds valid = how many of the 3 '
             'trained detectors pass the sign check (q0 fits normal data better than q1, and q1 fits abnormal data '
             'better than q0).',
             ['MSE rises with λ in every model, as the loss intends (TCN 0.157 → 0.375, MoG 0.141 → 0.392).',
              'Detection does <b>not</b> rise with λ: it improves up to λ = 0.25–0.5 and then falls.',
              'At λ = 0.75 and 1, no seed of any model passes the sign check: those detectors are broken.',
              'Raw data: MoG transformer 68 %, 41 s, 5.5 % false alarms; TCN q 61 %, 44 s, 8.8 % false alarms.'],
             max_h=13 * cm),
         PageBreak(),
         P('2. Everything against λ in one picture', 'h1'),
         fig('compare/C2_vs_lambda.png', 'Figure C2. k = 8: MSE, detection, false alarms and delay against λ.',
             'Lines are the three compressed models; dashed lines are the same detector on uncompressed data.',
             ['False alarms stay around the 5 % target (1.9–8.1 %) at every λ, so the comparison is fair.',
              'Best delay: TCN at λ = 0.25 (6 s), much faster than raw (44 s), but it detects only 25 %.',
              'The compressed models detect 25–33 % at best, against 61–68 % on raw data.']),
         P('3. Why does a larger λ not give more detection?', 'h1'),
         P('λ moves weight from reconstruction to the detection term T = −log J, where J is the <b>average</b> '
           'log-likelihood ratio over all abnormal flights and time steps. Figure C3 measures this per flight, on '
           'the saved test outputs.'),
         fig('compare/C3_why_lambda.png', 'Figure C3. What the detection term actually optimises.',
             'Left: the average evidence on abnormal flights (what T rewards). Middle: how much of it comes from the '
             '10 % most obvious abnormal flights. Right: how much the CUSUM varies on normal flights.',
             ['λ > 0 makes the average evidence explode (TCN 6 → 6,155), so the training objective is met.',
              'But at λ = 0.25, 96–99 % of it comes from the top 10 % of flights: the encoder makes the easy faults extremely '
              'obvious instead of making the hard faults visible. A detected flight only needs to cross the threshold '
              'once, so this extra evidence buys nothing.',
              'The CUSUM on normal flights also spreads out (TCN 877 → 9,363), so the 5 % threshold has to go up '
              'and the moderate faults no longer reach it.',
              'At λ ≥ 0.75 normal flights start to look abnormal (sign check fails), so detection falls further.',
              'So more λ means more of the <i>average</i>, not more <i>detected flights</i>: the loss and the '
              'metric measure different things.']),
         PageBreak(),
         P('4. Why does detection not rise with code size k?', 'h1'),
         fig('compare/C4_vs_k.png', 'Figure C4. Detection (top) and MSE (bottom) against k, one panel per model.',
             'Each line is one λ; the dashed line is the uncompressed detector.',
             ['MSE always falls with k (MoG, λ = 0: 0.189 → 0.079).',
              'Detection rises from k = 4 to 8–16, then levels off (MoG, λ = 0: 19 → 32 → 38 → 35 %).',
              'Likely reason: the extra numbers are spent on reconstructing the large normal motions of the flight '
              '(they lower MSE most), while fault signatures are small. Raw data keeps everything, which is why it '
              'reaches 61–68 %.',
              'Best compressed result in this grid: MoG transformer, k = 16, λ = 0.25: 45 %, all seeds valid.'],
             max_h=12 * cm),
         P('Caveats', 'h1')]
    s += B(['3 seeds per setting; ± is the spread between seeds.',
            'Median delay is computed over detected flights only, so it is noisy when few flights are detected.',
            'With 140 normal test flights, one false alarm is 0.7 %; 3–8 % is consistent with a 5 % target.',
            'The raw TCN q has 8.8 % false alarms, above target, so its 61 % is slightly flattered.',
            'λ = 0.1 runs exist (left out here as requested); for the MoG transformer they give 51 % at k = 8.'])
    build('Comparison.pdf', 'Model comparison (20 Nov 2026)', s)


if __name__ == '__main__':
    import sys
    if 'compare' in sys.argv:
        compare_pdf()
    elif 'show' in sys.argv:
        showcase_pdf()
    else:
        results_pdf()
        explain_pdf()
        showcase_pdf()
