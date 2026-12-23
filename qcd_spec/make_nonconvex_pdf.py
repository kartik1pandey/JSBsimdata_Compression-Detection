"""Short PDF: why our loss is not convex (2026-12-15). Uses figures/nonconvex/N1-N3 and the numbers from
check_nonconvex.py. Writes reports/Why_Loss_Not_Convex.pdf.  py make_nonconvex_pdf.py"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / 'figures' / 'nonconvex'
OUT = ROOT / 'reports' / 'Why_Loss_Not_Convex.pdf'
pdfmetrics.registerFont(TTFont('Ar', 'C:/Windows/Fonts/arial.ttf'))
pdfmetrics.registerFont(TTFont('ArB', 'C:/Windows/Fonts/arialbd.ttf'))
from reportlab.lib.fonts import addMapping
addMapping('Ar', 0, 0, 'Ar'); addMapping('Ar', 1, 0, 'ArB'); addMapping('Ar', 0, 1, 'Ar'); addMapping('Ar', 1, 1, 'ArB')

# numeric figure for our model (values from check_nonconvex.py)
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
for a, (vals, t) in zip(ax, [((0.998821, 0.998821, 2.246989), 'Decoder: reconstruction D'),
                             ((1.061198, 1.061198, 1.069672), 'q0 = q1: density fit H')]):
    a.bar(['setting A', 'setting B', 'midpoint'], vals, color=['#2f6f9f', '#2f6f9f', '#d9534f'])
    a.axhline(vals[0], color='k', ls='--', lw=1)
    lo = min(vals) * (0.0 if 'Decoder' in t else 0.995)
    a.set_ylim(lo, max(vals) * (1.08 if 'Decoder' in t else 1.003))
    for i, v in enumerate(vals):
        a.text(i, v, f'{v:.4f}', ha='center', va='bottom', fontsize=9)
    a.set_title(t, fontsize=11)
fig.suptitle('Our real model code: midpoint worse than both equal ends (convex would forbid this)', fontsize=11)
fig.tight_layout()
fig.savefig(F / 'N4_our_model_check.png', dpi=150)
plt.close(fig)

ss = getSampleStyleSheet()
H1 = ParagraphStyle('h1', parent=ss['Title'], fontName='ArB', fontSize=18, spaceAfter=6)
H2 = ParagraphStyle('h2', parent=ss['Heading2'], fontName='ArB', fontSize=12.5, spaceBefore=8, spaceAfter=3)
P = ParagraphStyle('p', parent=ss['BodyText'], fontName='Ar', fontSize=10, leading=13.5)
S = ParagraphStyle('s', parent=P, fontSize=8.5, textColor=colors.HexColor('#555555'))
W = 17 * cm


def img(name, h):
    return Image(str(F / name), width=W, height=h)


story = [
    Paragraph('Why our training loss is not convex', H1),
    Paragraph('<b>Loss:</b> L = (1 − λ)·D + λ·T + η·H. D = reconstruction error, T = −log max(ε, J1) − log max(ε, J0) '
              '(detection term, ε = 0.001), H = −log q0 / −log q1 (density fit). Parameters: encoder, decoder, q0, q1.', P),
    Paragraph('<b>Convex means:</b> for any two parameter settings A and B, the midpoint is never worse than the '
              'average: L(½A + ½B) ≤ ½L(A) + ½L(B). One counter-example is enough to prove "not convex".', P),
    Paragraph('<b>In short:</b> each of the three terms breaks this rule, for three different reasons.', P),

    Paragraph('1. Layers multiply weights (inside D)', H2),
    Paragraph('Smallest case: L = (w<sub>1</sub>w<sub>2</sub> − 1)². A = (1, 1) and B = (−1, −1) both give L = 0, '
              'but the midpoint (0, 0) gives L = 1. Its second-derivative matrix there is [[0, −2], [−2, 0]] with '
              'eigenvalues +2 and −2, a saddle. A convex function never has a negative eigenvalue.', P),
    img('N1_product.png', 6.4 * cm),

    Paragraph('2. Swapping parts gives the same model (inside H, and in every network)', H2),
    Paragraph('Swap two Gaussian components of q (or two hidden units of a network): the model, and so the loss, '
              'is unchanged. That gives two different minima of equal loss. If L were convex, their midpoint would be '
              'a minimum too, but the midpoint merges the two components into one, a worse model. Example below: '
              'loss 1.40 at both ends, 8.62 at the midpoint.', P),
    img('N3_mixture_swap.png', 6.4 * cm),
    PageBreak(),

    Paragraph('3. The detection term has a plateau and a kink (T)', H2),
    Paragraph('T(J) = −log max(ε, J) is flat at 6.9 for J ≤ ε (no gradient), then slopes down. At J = ε the slope '
              'drops from 0 to −1000. A convex function\'s slope can only increase, so T is not convex even in J. '
              'J itself depends non-linearly on the weights, which bends it further.', P),
    img('N2_T_term.png', 6.0 * cm),

    Paragraph('Numerical check on our real model code', H2),
    Paragraph('We built both counter-examples with the actual Decoder and ARMoG (q) classes from the project and ran '
              'forward passes only.', P),
    Paragraph('<b>Decoder.</b> Two decoders that differ only by swapping two hidden channels both output the data '
              'mean exactly. Their midpoint outputs the mean plus u·(GELU(1) − GELU(2)), which reconstructs worse.', P),
    Paragraph('<b>q side.</b> Set q0 = q1, so J = 0 and T is constant. Then use two mixtures that differ only by '
              'swapping components. Their midpoint collapses the mixture into a single Gaussian, which fits worse. '
              'This holds for every λ, including λ = 1.', P),
    img('N4_our_model_check.png', 5.6 * cm),
]
rows = [['', 'Setting A', 'Setting B', 'Midpoint', 'Midpoint − average', 'Convex allows'],
        ['Decoder D', '0.998821', '0.998821', '2.246989', '+1.248167 (formula: +1.248167)', '≤ 0'],
        ['q-side H (T fixed)', '1.061198', '1.061198', '1.069672', '+0.008473', '≤ 0']]
t = Table(rows, colWidths=[3.1 * cm, 2.1 * cm, 2.1 * cm, 2.1 * cm, 5.2 * cm, 2.4 * cm])
t.setStyle(TableStyle([('FONT', (0, 0), (-1, -1), 'Ar', 8.8), ('FONT', (0, 0), (-1, 0), 'ArB', 8.8),
                       ('LINEBELOW', (0, 0), (-1, 0), 0.8, colors.black), ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black),
                       ('TEXTCOLOR', (4, 1), (4, -1), colors.HexColor('#c0392b'))]))
story += [t, Spacer(1, 8),
          Paragraph('What it means', H2),
          Paragraph('Gradient descent is only guaranteed to reach a point where the slope is zero (a local valley or a '
                    'saddle), not the best one. So the same recipe with a different seed lands in a different valley '
                    '(our λ = 0.8 seeds: detection without fine-tune 38.6 / 60.7 / 49.3 %). Smaller or separate '
                    'learning rates can make training steadier, but they cannot make the loss convex.', P),
          Paragraph('Full proof: docs/NONCONVEX_PROOF.md. Code: code/qcd_spec/check_nonconvex.py, '
                    'make_nonconvex_figs.py, make_nonconvex_pdf.py.', S)]
SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm,
                  bottomMargin=1.6 * cm, title='Why our training loss is not convex').build(story)
print(OUT)
