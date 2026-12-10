"""Autopilot pitch loop (code/lab/autopilot.py) and what a stuck vertical-speed sensor does to it (test flight PC1732).
Writes figs/fig_autopilot_cycle.png (loop + traces, for the report) and figs/fig_autopilot_loop.png (loop only)."""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'demo'))
import fg_replay as R

OUT = Path(__file__).resolve().parent / 'figs'
NL = chr(10)


def box(ax, x, y, w, h, lines, fc, ec='#334155', fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x, y, NL.join(lines), ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal')


def arrow(ax, p, q, text=None, color='#334155', off=(0, 0.08), fs=8.5):
    ax.annotate('', q, p, arrowprops=dict(arrowstyle='-|>', lw=1.5, color=color))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha='center', va='bottom', fontsize=fs,
                color=color)


def loop(ax):
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6.4)
    ax.axis('off')
    y = 4.4
    box(ax, 1.05, y, 1.8, 1.15, ['altitude', 'target'], '#e2e8f0')
    box(ax, 4.0, y, 2.9, 1.15, ['vertical-speed command', '= altitude error x gain'], '#dbeafe')
    box(ax, 7.75, y, 3.5, 1.15, ['PI on (VS command', '- VS reading) = pitch', 'command, limited -8..+12 deg'],
        '#fde68a')
    box(ax, 11.4, y, 2.7, 1.15, ['elevator: pitch error', '+ pitch-rate damping'], '#dbeafe')
    box(ax, 14.65, y, 2.3, 1.15, ['aircraft', '(JSBSim B747)'], '#dcfce7', bold=True)
    arrow(ax, (1.95, y), (2.55, y))
    arrow(ax, (5.45, y), (6.0, y))
    arrow(ax, (9.5, y), (10.05, y))
    arrow(ax, (12.75, y), (13.5, y))
    box(ax, 11.4, 1.7, 3.4, 1.0, ['vertical-speed SENSOR', 'fault: stuck near 0 ft/min'], '#fecaca', ec='#b91c1c')
    ax.plot([14.65, 14.65], [y - 0.58, 1.7], color='#334155', lw=1.5)
    arrow(ax, (14.65, 1.7), (13.1, 1.7), 'true climb rate')
    ax.plot([9.7, 7.75], [1.7, 1.7], color='#b91c1c', lw=1.5, ls='--')
    arrow(ax, (7.75, 1.7), (7.75, y - 0.58), color='#b91c1c')
    ax.text(5.6, 0.75, 'the PI term no longer sees the real climb rate: the loop loses its damping', color='#b91c1c',
            fontsize=8.5, ha='center')
    ax.plot([15.8, 15.8, 4.0], [y, 5.85, 5.85], color='#2563eb', lw=1.5)
    arrow(ax, (4.0, 5.85), (4.0, y + 0.58), color='#2563eb')
    ax.text(9.9, 5.92, 'altitude (healthy sensor) is the only feedback left: slow, so it overshoots both ways',
            color='#2563eb', fontsize=8.5, ha='center', va='bottom')


def traces(axs, F):
    t = np.arange(F['n']) / R.HZ
    nu, st = F['nu'] / R.HZ, F['stop'] / R.HZ
    vs_sens = F['x'][:, F['cols'].index('sensor/VS')].astype(float)
    data = [(vs_sens, 'VS reading' + NL + '(ft/min)', '#b91c1c'),
            (F['hdot'] * 60, 'true climb' + NL + 'rate (ft/min)', '#0f766e'),
            (F['theta'], 'pitch (deg)', '#7c3aed'), (F['alt'], 'altitude (ft)', '#1d4ed8')]
    for ax, (v, lab, c) in zip(axs, data):
        ax.plot(t, v, color=c, lw=1.3)
        ax.set_ylabel(lab, fontsize=9)
        ax.axvline(nu, color='#d97706', lw=1.6)
        ax.axvline(st, color='#dc2626', lw=1.6, ls='--')
        ax.grid(alpha=.3)
        ax.tick_params(labelsize=8)
    axs[0].text(nu + 2, axs[0].get_ylim()[1], 'fault: reading sticks near 0', color='#d97706', fontsize=8.5, va='top')
    axs[0].text(st + 2, axs[0].get_ylim()[0], 'ALARM', color='#dc2626', fontsize=8.5, va='bottom')
    axs[-1].set_xlabel('flight time (s)')


def main():
    F = R.load_flight('PC1732')
    fig = plt.figure(figsize=(13, 10), dpi=130)
    gs = fig.add_gridspec(5, 1, height_ratios=[2.6, 1, 1, 1, 1], hspace=0.35)
    loop(fig.add_subplot(gs[0]))
    axs = [fig.add_subplot(gs[i]) for i in range(1, 5)]
    for a in axs[:-1]:
        a.sharex(axs[-1])
        a.tick_params(labelbottom=False)
    traces(axs, F)
    fig.suptitle('Autopilot pitch loop and a stuck vertical-speed sensor (test flight PC1732)', fontsize=14,
                 fontweight='bold', y=0.995)
    fig.savefig(OUT / 'fig_autopilot_cycle.png', bbox_inches='tight')
    fig2, ax = plt.subplots(figsize=(13, 4.6), dpi=130)
    loop(ax)
    fig2.savefig(OUT / 'fig_autopilot_loop.png', bbox_inches='tight')
    print('ok', F['nu'] / R.HZ, F['stop'] / R.HZ)


if __name__ == '__main__':
    main()
