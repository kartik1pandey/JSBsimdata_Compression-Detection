"""Detection replay animation (2026-11-30): one real test flight, the best model's per-step score and CUSUM.
Every number comes from saved files: raw telemetry from the dataset cache, s_t from the model's _llr.npz,
threshold h from Algorithm 2 (calibration JSON). Nothing is retrained.
    py make_demo_anim.py <flight_id> [out.mp4]        (flight_id from test_change or test_normal)
Model: d = 8, lambda = 0.8, supervisor loss + BatchNorm fix + q fine-tune (last epoch)."""
import json
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
import matplotlib.animation as A
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(r'C:\Users\karti\IISc_data\qcd_pure')
TAG = 'cae_etf_qtf_k8_lam0.8_s0_hmog4r8_obn_jc5_st_j0_bm_do0.1_wd0.01_sep2_ft_b1_m0.5_e10_last'
LLR = np.load(ROOT / 'weights' / 'ckpt_ftj0bm' / f'{TAG}_llr.npz')
H = json.loads((ROOT / 'results' / 'calibration' / 'calib_ckpt_ftj0bm.json').read_text())[f'ckpt_ftj0bm/{TAG}']['0.05']['h']['h']
T0, HZ = 40, 4
CH = {'surface': [('fcs/elevator-pos-deg', 'elevator (deg)'), ('attitude/theta-deg', 'pitch (deg)'),
                  ('velocities/h-dot-fps', 'climb rate (ft/s)')],
      'sensor': [('sensor/PITCH', 'pitch SENSOR (deg)'), ('attitude/theta-deg', 'pitch TRUE (deg)'),
                 ('fcs/elevator-pos-deg', 'elevator (deg)')],
      'throttle': [('propulsion/engine[1]/n1', 'engine 2 N1 (%)'), ('propulsion/engine[0]/n1', 'engine 1 N1 (%)'),
                   ('velocities/vc-kts', 'airspeed (kt)')]}


def load(fid):
    for role in ('test_change', 'test_normal'):
        m = dict(np.load(DATA / f'{role}_meta.npz', allow_pickle=True))
        ids = list(m['flight_id'].astype(str))
        if fid in ids:
            i = ids.index(fid)
            return role, i, {k: (v[i].item() if hasattr(v[i], 'item') else v[i]) for k, v in m.items()}
    raise SystemExit(f'{fid} not in test_change / test_normal')


def main():
    fid = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / 'demo' / f'replay_{fid}.mp4')
    role, i, meta = load(fid)
    z = np.load(DATA / 'cache' / f'{fid}.npz', allow_pickle=True)
    cols = list(z['cols'].astype(str))
    x = z['x'][0]
    s = LLR[role][i]                                   # s[j] scores sample j + 1
    W = np.zeros(len(s))
    w, stop = 0.0, -1
    for t in range(T0 + 1, len(s)):
        w = max(0.0, w + s[t])
        W[t] = w
        if stop < 0 and w >= H:
            stop = t + 1
    nu = int(meta['change_point']) if role == 'test_change' else None
    typ = str(meta['anomaly_type'])
    var = str(meta.get('variable', ''))
    kind = 'throttle' if typ.startswith('throttle') else 'sensor' if typ.startswith(('sensor', 'pitot')) else 'surface'
    chans = CH[kind]
    if var == 'VS':
        chans = [('sensor/VS', 'vertical speed SENSOR'), ('velocities/h-dot-fps', 'TRUE climb rate (ft/s)'),
                 ('position/h-sl-ft', 'altitude (ft)')]
    t_s = np.arange(x.shape[0]) / HZ
    ts = (np.arange(len(s)) + 1) / HZ

    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor='white')
    gs = fig.add_gridspec(5, 1, hspace=0.45, left=0.07, right=0.97, top=0.86, bottom=0.11)
    axs = [fig.add_subplot(gs[k]) for k in range(5)]
    title = (f'Flight {fid}: ' + ('NORMAL flight (no fault)' if nu is None else
             f'{typ.replace("_", " ")} on {var} — fault starts at {nu / HZ:.1f} s'))
    fig.suptitle(title, fontsize=17, fontweight='bold', y=0.975)
    sub = fig.text(0.5, 0.905, 'Model: d = 8 numbers per step (from 297), λ = 0.8, supervisor loss + BatchNorm fix + q '
                   f'fine-tune.   Threshold h = {H:.0f} (Algorithms 1–2, α = 0.05)', ha='center', fontsize=11.5,
                   color='0.3')
    lines = []
    for a, (c, lab) in zip(axs[:3], chans):
        y = x[:, cols.index(c)]
        a.set_xlim(0, t_s[-1])
        pad = 0.1 * (np.ptp(y) + 1e-6)
        a.set_ylim(y.min() - pad, y.max() + pad)
        a.set_ylabel(lab, fontsize=10)
        lines.append((a.plot([], [], color='#1d4ed8', lw=1.2)[0], y))
    axs[3].set_xlim(0, t_s[-1])
    axs[3].set_ylim(np.percentile(s, 0.5) - 1, np.percentile(s, 99.5) + 1)
    axs[3].axhline(0, color='k', lw=.8)
    axs[3].set_ylabel('score s_t\n= log q1 − log q0', fontsize=10)
    ls_ = axs[3].plot([], [], color='#7c3aed', lw=.8)[0]
    axs[4].set_xlim(0, t_s[-1])
    axs[4].set_ylim(0, 3 * H)                            # threshold readable; W may leave the top
    axs[4].axhline(H, color='#dc2626', ls='--', lw=1.5)
    axs[4].text(2, H * 1.04, 'alarm threshold h', color='#dc2626', fontsize=10)
    axs[4].set_ylabel('CUSUM W_t', fontsize=10)
    axs[4].set_xlabel('time (s)', fontsize=11)
    lw_ = axs[4].plot([], [], color='#059669', lw=2)[0]
    for a in axs:
        a.grid(alpha=.3)
        if nu is not None:
            a.axvspan(nu / HZ, t_s[-1], color='#fee2e2', alpha=.0)
    status = fig.text(0.5, 0.025, '', ha='center', fontsize=15, fontweight='bold')
    marks = {'nu': None, 'alarm': None}
    n_frames = 450                                         # 15 s of video at 30 fps (20x real time)
    steps = np.linspace(1, x.shape[0], n_frames).astype(int)

    def frame(k):
        n = steps[k]
        tn = n / HZ
        for ln, y in lines:
            ln.set_data(t_s[:n], y[:n])
        ls_.set_data(ts[:n - 1], s[:n - 1])
        lw_.set_data(ts[:n - 1], W[:n - 1])
        if nu is not None and n >= nu and marks['nu'] is None:
            marks['nu'] = [a.axvline(nu / HZ, color='#f59e0b', lw=2) for a in axs]
            axs[0].text(nu / HZ - 1, axs[0].get_ylim()[1], 'fault starts ', color='#b45309', fontsize=10, va='bottom', ha='right')
            for a in axs:
                a.axvspan(nu / HZ, t_s[-1], color='#fef3c7', alpha=.5, zorder=0)
        if stop > 0 and n >= stop and marks['alarm'] is None:
            marks['alarm'] = [a.axvline(stop / HZ, color='#dc2626', lw=2) for a in axs]
            axs[4].plot(stop / HZ, W[stop - 1], 'o', color='#dc2626', ms=10)
            axs[0].text(stop / HZ + 1, axs[0].get_ylim()[1], ' ALARM', color='#dc2626', fontsize=11,
                        fontweight='bold', va='bottom')
        if marks['alarm'] is not None:
            if nu is None:
                status.set_text(f'False alarm at {stop / HZ:.1f} s')
                status.set_color('#dc2626')
            else:
                d = (stop - nu) / HZ
                status.set_text(f'ALARM at {stop / HZ:.1f} s  →  detection delay {d:.1f} s after the fault started'
                                if d >= 0 else f'Alarm at {stop / HZ:.1f} s, BEFORE the fault (false alarm)')
                status.set_color('#dc2626' if d < 0 else '#047857')
        elif nu is not None and n >= nu:
            status.set_text(f't = {tn:5.1f} s   fault active, CUSUM rising ({W[n - 2]:.0f} / {H:.0f})')
            status.set_color('#b45309')
        else:
            status.set_text(f't = {tn:5.1f} s   ' + ('normal flight, no alarm' if nu is None else 'no fault yet'))
            status.set_color('#1f2937')
        return []

    for k in range(30):                                    # hold the last frame 1 s
        steps = np.append(steps, steps[-1])
    ani = A.FuncAnimation(fig, frame, frames=len(steps), blit=False)
    ani.save(out, writer=A.FFMpegWriter(fps=30, bitrate=4000))
    frame(len(steps) - 1)
    fig.savefig(out.replace('.mp4', '_final.png'), dpi=100)
    print('ok', out, 'stop', stop, 'nu', nu, 'delay_s', None if stop < 0 or nu is None else (stop - nu) / HZ)


if __name__ == '__main__':
    main()
